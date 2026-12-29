"""Incremental coarse and fine matching on a second CUDA stream.

The online estimates are speculative. Only the final global visual ranking
and its feature budget define the pairs sent to geometric verification.
"""
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from time import perf_counter as clock
import numpy as np
from instantmap.sfm._cuda import frontend_error

def keep_match(lib,pairs,k,ratio):
    pairs=np.ascontiguousarray(pairs,np.int32)
    addr=ct.c_void_p()
    fn=lib.keep_match
    fn.argtypes=[ct.c_void_p,ct.c_int,ct.c_int,ct.c_float,ct.POINTER(ct.c_void_p)]
    rc=fn(pairs.ctypes.data,len(pairs),k,ratio,ct.byref(addr))
    if rc or not addr.value:raise frontend_error(rc,f'GPU match failed {rc}')
    return addr.value


class DeviceRows:
    """Rows in global pair order, backed by scene-local device allocations."""
    def __init__(self,addresses,k):
        self.addresses=np.ascontiguousarray(addresses,np.uintp)
        self.shape=(len(addresses),k)
        if not self.addresses.all():raise RuntimeError('Uninitialized device row')


class Matcher:
    def __init__(self,n,args,match,select):
        self.n=n
        self.args=args
        self.match=match
        self.select=select
        self.chunk=min(args.chunk,max(2,n//3))
        self.pairs=np.ascontiguousarray(np.column_stack(np.triu_indices(n,1)),np.int32)
        self.coarse=np.full(len(self.pairs),-1,np.int32)
        self.available=np.zeros(n,bool)
        self.pending=[]
        self.submitted=0
        self.jobs=[]
        self.worker=ThreadPoolExecutor(1)
        self.parts=[]
        self.cached=np.zeros(len(self.pairs),np.int32)
        self.drained=None
        self.finest=[]

    def push(self,lib,index):
        self.pending.append(index)
        self.submitted+=1
        if self.submitted!=self.n and (len(self.pending)<self.chunk or self.n-self.submitted<5):
            return
        group=len(self.jobs)
        if lib.graph_record(group):raise RuntimeError('Could not record descriptor fence')
        self.jobs.append(self.worker.submit(self._advance,lib,group,self.pending,self.submitted==self.n))
        self.pending=[]

    def join(self):
        self.worker.shutdown(wait=True)

    def _advance(self,lib,group,new,final):
        if lib.graph_wait(group):raise RuntimeError('Matcher fence failed')
        self.available[new]=True
        p=self.pairs
        mask=self.available[p[:,0]] & self.available[p[:,1]] & (self.coarse<0)
        self.coarse[mask]=self.match(lib,p[mask],self.args.coarse,.84,True)
        if final:
            if (self.coarse<0).any():raise RuntimeError('Incomplete coarse scoring')
            wanted=self.select(p,self.coarse,self.n,self.args)
            self.selected=np.flatnonzero(wanted)
            todo=self.selected[self.cached[self.selected]!=self.args.features]
            width=self.args.features
        else:
            # Predict the budget on completed views. Re-score only pairs
            # whose budget turned out to differ from the final choice.
            score=np.full((self.n,self.n),-1,np.int32)
            i,j=p.T
            score[i,j]=score[j,i]=self.coarse
            ready=np.flatnonzero(self.available)
            if len(ready)<6:return
            top=np.partition(score[ready],-5,axis=1)[:,-5]
            low,high=getattr(self.args,'feature_limits',(6144,3072))
            width=(low if np.median(top)<.16*self.args.coarse else high) if self.args.adaptive else self.args.features
            early=(j-i<=self.args.adjacent)
            if self.args.early:
                k=min(len(ready)-1,self.args.early)
                threshold=np.partition(score,-k,axis=1)[:,-k]
                early|=(self.coarse>=np.minimum(threshold[i],threshold[j])) & (self.coarse>=4)
            todo=np.flatnonzero((self.coarse>=0)&early&(self.cached==0))
        if len(todo):
            before=clock()
            raw=keep_match(lib,p[todo],width,self.args.ratio)
            after=clock()
            self.finest.append((before,after,len(todo),self.submitted))
            self.parts.append((width,todo,raw))
            self.cached[todo]=width

    def result(self):
        for task in self.jobs:task.result()
        selected=self.selected
        width=self.args.features
        position=np.full(len(self.pairs),-1,np.int32)
        position[selected]=np.arange(len(selected))
        result=np.zeros(len(selected),np.uintp)
        filled=early_kept=0
        for (size,idx,base),(_,_,_,submitted) in zip(self.parts,self.finest):
            if size!=width:continue
            dest=position[idx]
            keep=dest>=0
            result[dest[keep]]=base+np.flatnonzero(keep)*width*4
            filled+=int(keep.sum())
            if submitted<self.n:early_kept+=int(keep.sum())
        if filled!=len(result):raise RuntimeError('Missing or repeated match rows')
        stats=dict(batches=len(self.jobs),jobs=sum(x[2] for x in self.finest),early_kept=early_kept,
                   retained=filled,submitted_early=sum(x[2] for x in self.finest if x[3]<self.n),
                   finished_early=sum(x[2] for x in self.finest if x[1]<self.drained),
                   fine_wall=round(sum(x[1]-x[0] for x in self.finest),6),
                   before_drain=round(sum(max(0,min(b,self.drained)-a) for a,b,_,_ in self.finest),6))
        return self.pairs[selected],DeviceRows(result,width),stats

    def readback(self,lib,device):
        out=np.empty(device.shape,np.int32)
        lib.read_match.argtypes=[ct.c_void_p,ct.c_size_t,ct.c_void_p]
        for width,idx,base in self.parts:
            if width!=device.shape[1]:continue
            part=np.empty((len(idx),width),np.int32)
            if lib.read_match(base,part.size,part.ctypes.data):raise RuntimeError('Readback failed')
            mask=(device.addresses>=base)&(device.addresses<base+part.nbytes)
            out[mask]=part[(device.addresses[mask]-base)//(width*4)]
        return out
