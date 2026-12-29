"""InstantGS camera table with genuine RGB targets from the arriving video.

Single CUDA stream, single writer; only consume a completed publication.
This module never opens input files, loads saved models or uses camera priors.
"""
import numpy as np
import torch
import shared_rgb
from memory_guard import block_runs
from . import CameraSink


class TargetSink(CameraSink):
    def __init__(self,width,height,capacity=1024,world_scale=10.0):
        super().__init__(width,height,capacity,world_scale)
        self._bgr = {}
        self._slabs = {}
        self._raw=self._target=self._mapping=None
        self._blocks={}
        self._source=self._stage=None
        self.host_rows=False
        self._size = max(1,min(32,(100<<20)//(3*self.width*self.height)))
        self._versions = {}
        self._rectified_count = 0
        self._recalibrations = 0
        self._last_batch = 0
        # Limit transient stacking memory for calibration rebuilds.
        self._chunk = max(1,min(64,(128<<20)//(3*self.width*self.height)))

    def reserve(self, *, host_rows=False):
        # One address per input for the entire session. Rectify into existing
        # output rows so a recalibration cannot request hundreds of new blocks.
        if self._bgr or self.closed:raise RuntimeError('Reserve before push')
        n,w,h=self.capacity,self.width,self.height
        self.host_rows=host_rows
        if host_rows:
            # The isolated tracker keeps an immutable shared CPU row per
            # mapping image. Only upload a row on publication or recalibration.
            self._size=min(self._size,16,n)
            self._stage=torch.empty((self._size,h,w,3),device=self.device,dtype=torch.uint8)
        else:
            # The in-process extractor writes to these GPU addresses directly.
            self._raw=torch.empty((n,h,w,3),device=self.device,dtype=torch.uint8)
            self._target=torch.empty((n,3,h,w),device=self.device,dtype=torch.uint8)
            self._size=n
            self._slabs[0]=self._raw
        self._mapping=torch.empty((h,w,2),device=self.device,dtype=torch.int32)
        torch.cuda.current_stream(self.device).synchronize()

    def image_storage_bytes(self):
        """Live CUDA image tensors only, excluding optimizer and allocator reserve."""
        tensors=(self._raw,self._target,self._mapping,self._stage,*self._blocks.values())
        return sum(t.numel()*t.element_size() for t in tensors if t is not None)

    def capture(self,frame_id):
        """Reserve a stable CUDA row. The SIFT stream fills it before returning."""
        if self.closed or frame_id in self._bgr or not 0 <= frame_id < self.capacity:
            raise ValueError('Invalid capture slot')
        block,idx=divmod(frame_id,self._size)
        if block not in self._slabs:
            slab=torch.empty((self._size,self.height,self.width,3),device=self.device,dtype=torch.uint8)
            torch.cuda.current_stream(self.device).synchronize()
            self._slabs[block]=slab
        slot=self._slabs[block][idx]
        self._bgr[frame_id]=slot
        return slot

    def ingest(self,frame_id,bgr):
        if self.closed:
            raise RuntimeError('Target sink is closed')
        if not isinstance(frame_id,(int,np.integer)) or frame_id < 0:
            raise ValueError('Expected a non-negative integer frame ID')
        key=int(frame_id)
        if key in self._bgr:
            raise ValueError('Duplicate image submission')
        if len(self._bgr)>=self.capacity:
            raise OverflowError('Target sink capacity exceeded')
        if not isinstance(bgr,np.ndarray) or bgr.dtype!=np.uint8 or bgr.shape!=(self.height,self.width,3):
            raise ValueError('Expected uint8 HWC BGR image with fixed capture dimensions')
        if self._raw is None:
            self._bgr[key]=torch.from_numpy(np.ascontiguousarray(bgr)).to(self.device,non_blocking=True)
        else:
            self.capture(key).copy_(torch.from_numpy(np.ascontiguousarray(bgr)))
        torch.cuda.current_stream(self.device).synchronize()

    def ingest_rows(self,ids,source):
        """Copy immutable shared BGR runs on the publish stream. No per-row fence."""
        if self._mapping is None or self.closed:raise RuntimeError('Reserve storage first')
        if not (isinstance(source,np.ndarray) and source.dtype==np.uint8 and
                source.flags.c_contiguous and source.shape[1:]==(self.height,self.width,3)):
            raise ValueError('Expected contiguous BGR capture rows')
        if self.host_rows:
            if (self._source is not None and
                    (len(source)<len(self._source) or source.ctypes.data!=self._source.ctypes.data)):
                raise ValueError('Capture bank must be append-only')
            self._source=source
            for key in ids:
                if key in self._bgr or not 0<=key<min(len(source),self.capacity):
                    raise ValueError('Invalid shared capture slot')
                self._bgr[key]=None
            return
        i=0
        while i<len(ids):
            first=int(ids[i])
            j=i+1
            while j<len(ids) and ids[j]==first+(j-i):j+=1
            end=first+j-i
            if first<0 or end>len(source) or end>self.capacity:
                raise ValueError('Capture rows out of bounds')
            for key in range(first,end):self.capture(key)
            self._raw[first:end].copy_(torch.from_numpy(source[first:end]),non_blocking=True)
            i=j

    def _host_batches(self,ids,validate):
        # The stage and remap share a CUDA stream. All input rows stay alive
        # through the final publish fence, even if the worker has already exited.
        w,h=self.width,self.height
        stream=torch.cuda.current_stream(self.device)
        for keys,first,block,offset in block_runs(ids,self._slots,self._size):
            n=len(keys)
            raw=self._stage[:n]
            raw.copy_(torch.from_numpy(self._source[first:first+n]),non_blocking=True)
            if validate:
                # Do not modify the published rows during a reference check.
                targets,_=shared_rgb.rectify(raw,self.K,1)
            else:
                if block not in self._blocks:
                    count=min(self._size,self.capacity-block*self._size)
                    self._blocks[block]=torch.empty((count,3,h,w),device=self.device,dtype=torch.uint8)
                targets=self._blocks[block][offset:offset+n]
                rc=shared_rgb._run(raw.data_ptr(),self._mapping.data_ptr(),targets.data_ptr(),
                     n,w,h,w,h,*map(float,self.K),self.focal,stream.cuda_stream)
                if rc:raise RuntimeError(f'Remap error {rc}')
            yield keys,targets

    def _batches(self,ids,size):
        if self.host_rows:
            yield from self._host_batches(ids,validate=size!=self._chunk)
            return
        start=0
        while start<len(ids):
            b,i=divmod(ids[start],self._size)
            if b in self._slabs and size==self._chunk:
                stop=start+1
                while stop<min(start+self._size-i,len(ids)) and ids[stop]==ids[stop-1]+1:
                    stop+=1
                keys=ids[start:stop]
                raw=self._slabs[b][i:i+len(keys)]
            else:
                keys=ids[start:start+size]
                raw=self._bgr[keys[0]].unsqueeze(0) if len(keys)==1 else torch.stack([self._bgr[i] for i in keys])
            start+=len(keys)
            if self._target is not None and size==self._chunk:
                w,h=self.width,self.height
                f=self.focal
                st=torch.cuda.current_stream(self.device)
                targets=self._target[i:i+len(keys)]
                rc=shared_rgb._run(raw.data_ptr(),self._mapping.data_ptr(),targets.data_ptr(),
                         len(keys),w,h,w,h,*map(float,self.K),f,st.cuda_stream)
                if rc:raise RuntimeError(f'Remap error {rc}')
            else:
                targets,f=shared_rgb.rectify(raw,self.K,1)
            if f!=self.focal:
                raise AssertionError('Rectification and FOV do not agree')
            yield keys,targets

    def publish(self,frame_ids,w2c,K):
        missing=set(frame_ids).difference(self._bgr)
        if missing:
            raise ValueError('RGB not ingested for frame '+str(min(missing)))
        old_rev=self.calib_revision
        revision=super().publish(frame_ids,w2c,K)
        if old_rev!=self.calib_revision:
            self._recalibrations+=int(old_rev>0)
            self._versions.clear()
        pending=[i for i in self.frame_ids if self._versions.get(i)!=self.calib_revision]
        self._last_batch=len(pending)
        for keys,targets in self._batches(pending,self._chunk):
            for row,key in enumerate(keys):
                self._cache[key]=self.bind_target(key,targets,row,self.calib_revision)
                self._versions[key]=self.calib_revision
        self._rectified_count+=len(pending)
        torch.cuda.current_stream(self.device).synchronize()
        return revision

    def check(self,frame_ids,w2c,K):
        out=super().check(frame_ids,w2c,K)
        # Rectify independently in reverse registration order. Compare against
        # the targets exposed by the actual native Camera instances rather
        # than only the input stack we handed to their constructors.
        for keys,fresh in self._batches(self.frame_ids[::-1],max(1,self._chunk//2)):
            bound=[]
            for key in keys:
                cam=self._cache[key]
                target=cam.original_image
                if (self._versions.get(key)!=self.calib_revision or
                        target.data_ptr()!=cam.image_stack[cam.image_index].data_ptr() or
                        target.data_ptr()==self._image.data_ptr()):
                    raise AssertionError('Wrong target binding or obsolete calibration')
                bound.append(target)
            if not torch.equal(torch.stack(bound),fresh):
                raise AssertionError('Native target pixels differ from current rectification')
        out.update(ingested_images=len(self._bgr),bound_rgb_targets=len(self.frame_ids),
                   calibration_rebuilds=self._recalibrations,
                   total_rectifications=self._rectified_count,
                   last_rectification_batch=self._last_batch,
                   verified_current_rgb=True,verified_target_calibration=self.calib_revision,
                   target_u8_max_error=0,raw_bytes=len(self._bgr)*3*self.width*self.height)
        return out

    def close(self):
        super().close()
        self._versions.clear()
        self._bgr.clear()
        self._slabs.clear()
        self._blocks.clear()
        self._source=self._stage=None
        self._raw=self._target=self._mapping=None
