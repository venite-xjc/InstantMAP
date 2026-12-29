"""Single active offline job. Desktop paths remain inside operator-defined roots."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
import traceback

from runtime.stream import phone_refit
from runtime.stream.memory_guard import cuda_oom

from .pipeline import check_distortion, destination, zipdepth_options
from .capabilities import discover, zipdepth_status
from .storage import Storage, result_cache
from .library import Library
from .geometry import archived
from .worker import Worker
from . import view_quality


class Jobs:
    def __init__(self,args,hub):
        import torch
        self.hub=hub
        self.gpu=args.gpu
        self.device=torch.cuda.get_device_name(0)
        if not args.input_root:
            fallback=Path('examples') if Path('examples').is_dir() else args.state.parent/'inputs'
            fallback.mkdir(mode=0o700,parents=True,exist_ok=True)
            args.input_root=[fallback]
        self.state=Path(os.environ['INSTANTMAP_STATE'])
        self.state.mkdir(mode=0o700,parents=True,exist_ok=True)
        self.storage=Storage(args.input_root,args.output_root,getattr(args,'save_root',None),
                             self.state/'service'/'exports.json')
        self.library=Library(self.storage,self.state,bool(getattr(args,'mobile_url',None)))
        self.scratch=tempfile.TemporaryDirectory(prefix='preview-',dir=self.state)
        self.locations=dict(self.library.locations(),preview=self.scratch.name)
        self.deleting=False
        self.pool=ThreadPoolExecutor(1,thread_name_prefix='offline-view')
        self.viewer=self.view_root=self.current=self.work=self.watch=None
        self.worker=Worker(self.state)
        # Inspect the operator-selected extension once before accepting requests.
        self.pgsr=discover() if self.worker.default_backend in ('instantgs','instantpgsr') else None
        self.refit_path=self.state/'service'/'phone-refit.json'
        self.refit_path.parent.mkdir(exist_ok=True,mode=0o700)
        self.phone_refit=phone_refit.restore(self.refit_path,self.pgsr)
        self.empty=self.state/'service'/'blank'
        self.resetting=False
        self.status=dict(state='idle',blank=self.empty.exists())
        self.serial=0
        self.review_task=self.review_key=None
        self.prime_enabled=os.environ.get('INSTANTMAP_PREWARM','1')!='0'

    def prime(self):
        self.watch=asyncio.create_task(self._lifetime())

    async def _lifetime(self):
        # Avoid competing with phone tracking, the post-capture worker or a
        # live map. Release the extra CUDA context after 10 minutes unused.
        while True:
            if not self.busy and not self.active_capture():
                break
            await asyncio.sleep(.5)
        if self.prime_enabled:
            try:
                await self.worker.prime()
            except Exception:
                traceback.print_exc()
        while True:
            await asyncio.sleep(.5)
            if not self.busy and self.worker.proc and (self.active_capture()
                    or time.monotonic()-self.worker.last>600):
                await self.worker.stop()

    @property
    def busy(self):
        return self.resetting or (self.work is not None and not self.work.done())

    async def thread(self,fn,*args):
        return await asyncio.get_running_loop().run_in_executor(self.pool,fn,*args)

    def clear(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer=self.view_root=None
            import torch
            torch.cuda.empty_cache()

    def render(self,root,params):
        from viewer import Renderer
        if self.view_root!=root:
            self.clear()
            metrics=json.loads((root/'metrics.json').read_text())
            planes=bool(self.pgsr and self.pgsr.installed and
                        (metrics.get('backend')=='instantpgsr' or metrics.get('pgsr')))
            self.viewer=Renderer.from_run(result_cache(root),planes=planes)
            self.view_root=root
        return self.viewer.render(params)

    def load(self,root,*,model_id=None):
        metadata=json.loads((root/'metrics.json').read_text())
        old=self.current
        self.empty.unlink(missing_ok=True)
        saved=root.parent!=Path(self.scratch.name)
        if saved:self.storage.remember(root)
        self.current=root
        self.serial+=1
        self.status=dict(state='ready',fraction=1,stage='done',serial=self.serial,metrics=metadata,
                         model_id=self.serial if model_id is None else model_id,
                         name=root.name if saved else metadata.get('input_name',root.name),
                         path=str(root) if saved else '')
        if old and old!=root and old.parent==Path(self.scratch.name):
            shutil.rmtree(old,ignore_errors=True)

    def summary(self):
        data=dict(self.status)
        if self.busy and hasattr(self,'started'):data['elapsed_s']=round(time.monotonic()-self.started,2)
        return data

    def active_capture(self):
        job=self.hub.current
        if getattr(job,'retry_request',None) is not None:return True
        return bool(job and job.metrics.get('state')!='error' and (
                 getattr(getattr(job,'extra',None),'rerun_options',None) or
                 job.metrics.get('state') in ('live','loading','waiting') or
                 job.metrics.get('resume_state') in ('capturing','training') or
                 job.metrics.get('offline_state') in ('running','loading','waiting')))

    def collect(self):
        task=self.hub.current
        if not task or not task.offline:raise ValueError('No completed capture')
        return task.offline.output

    def backends(self):
        # An explicitly configured plugin remains server-controlled. Never
        # resolve arbitrary Python entry points from a WebSocket request.
        if self.pgsr is None:return []
        return ['instantgs','instantpgsr'] if self.pgsr.installed else ['instantgs']

    async def reset(self,msg):
        if self.deleting:raise ValueError('History is busy')
        if self.resetting or msg.get('serial')!=self.status.get('serial') or msg.get('state')!=self.status['state']:
            raise ValueError('This scene changed. Try again.')
        self.resetting=True
        try:
            if self.work and not self.work.done():
                if self.status['state']=='running':
                    self.status['cancel']=True
                    self.worker.cancel()
                await self.work
            await self.thread(self.clear)
            old,self.current=self.current,None
            self.serial+=1
            self.empty.touch(mode=0o600)
            self.status=dict(state='idle',blank=True,serial=self.serial)
            # Only disposable previews from this instance may be discarded.
            if old and old.parent==Path(self.scratch.name):
                await asyncio.to_thread(shutil.rmtree,old,True)
            return dict(self.status)
        finally:
            self.resetting=False

    async def _score_history(self, root, inputs, serial):
        # Keep a single owner for the renderer. Limit each batch to allow
        # interactive requests to run between batches on the viewer thread.
        def stale():
            return self.serial!=serial or self.busy or self.active_capture()
        it=view_quality.score_archive(root, inputs, stale)
        try:
            while not stale():
                rows=await self.thread(next,it,[])
                if rows is not None:return rows
                await asyncio.sleep(.01)
        except Exception:
            traceback.print_exc()
        finally:
            await self.thread(it.close)
            if stale():
                self.review_key=None  # Revisit after a capture or edit interrupted scoring.
        return []

    async def _review(self, msg, *, exclude):
        serial=msg.get('expected_serial' if exclude else 'serial')
        if (not exclude and type(serial) is int and serial==self.serial and
                self.status.get('state')=='saving'):
            # The same model remains visible while Save As moves the preview.
            # Retry after the copy instead of permanently hiding the controls.
            return dict(serial=serial,pending=True,scores=[],can_exclude=False)
        if (type(serial) is not int or serial!=self.serial or
                self.status.get('state')!='ready' or self.current is None):
            raise ValueError('Reload this result')
        root,metrics=self.current,self.status['metrics']
        report,inputs,registered=await asyncio.to_thread(
            view_quality.review,self.storage,root,metrics,msg.get('input'))
        if self.busy or serial!=self.serial:
            raise ValueError('This preview has changed. Try again.')
        if exclude:
            if not inputs:raise ValueError('Choose the original image directory')
            return inputs.without(msg.get('frames'),registered)
        report['serial']=serial
        if not report['scores'] and inputs and metrics.get('mode')=='gs':
            key=(serial,inputs.folder)
            if self.review_task is not None and not self.review_task.done():
                report['pending']=True
            elif self.review_key==key:
                report['scores']=self.review_task.result()
                report.update(view_quality.coverage(report['scores'],len(registered)))
                if not report['scores']:report['reason']='no_quality'
            elif self.active_capture():
                report['pending']=True
            else:
                self.review_key=key
                self.review_task=asyncio.create_task(self._score_history(root,inputs,serial))
                report['pending']=True
        return report

    async def _delete(self, item):
        # Run on the same queue as the renderer. No open file or deferred
        # scoring operation may outlive a deletion of the displayed result.
        try:
            if item.closes_preview or (item.kind=='result' and self.view_root==Path(item.directory)/item.name):
                await self.thread(self.clear)
            active=self.library.active(self.hub.current)
            removed=await self.thread(self.library.remove,item,active,self.current)
            if item.closes_preview:
                self.current=None
                self.serial+=1
                self.status=dict(state='idle',blank=True,serial=self.serial)
                self.empty.touch(mode=0o600)
            return dict(deleted=True,kind=item.kind,name=item.name,bytes=removed['bytes'],
                        closes_preview=item.closes_preview,job=dict(self.status))
        finally:
            self.deleting=False

    async def _history(self,op,msg):
        kind=msg.get('kind')
        active=self.library.active(self.hub.current)
        if op=='history':
            items=await asyncio.to_thread(self.library.history,kind,active,self.current)
            return dict(items=items)
        if self.busy or self.active_capture():
            raise ValueError('History is busy')
        if op=='preview_delete':
            serial=self.serial
            report=await asyncio.to_thread(self.library.preview,kind,msg.get('name'),
                                           msg.get('directory'),active,self.current)
            if self.serial!=serial or self.busy or self.active_capture():
                raise ValueError('Delete confirmation expired')
            return self.library.issue(report,kind,serial)
        item=self.library.consume(msg.get('ticket'),self.serial)
        self.deleting=True
        self.work=asyncio.create_task(self._delete(item))
        return await asyncio.shield(self.work)

    async def command(self,op,msg):
        if op in ('history','preview_delete','delete_history'):
            return await self._history(op,msg)
        if op=='catalog':
            from ..instantpgsr.trainer import default_distortion
            choices=self.backends()
            depth=zipdepth_status(self.pgsr) if self.pgsr else None
            wide=bool(self.pgsr and self.pgsr.wide_weights)
            try:
                distortion=default_distortion() if wide else None
            except ValueError:
                distortion=.4  # Invalid local override must not block other desktop modes.
            return dict(gpu=self.device,device=self.gpu,output=str(self.storage.output),view_quality=True,
                        backends=choices,pgsr_presets=self.pgsr.presets if self.pgsr else [],
                        render_channels=['rgb','depth','normal'] if 'instantpgsr' in choices else ['rgb'],
                        pgsr_version=self.pgsr.version if self.pgsr else None,
                        pgsr_distortion_default=distortion,zipdepth_weight_max=10 if wide else 1,
                        zipdepth_available=depth=='ready',zipdepth_status=depth,
                        zipdepth_patch=bool(depth=='ready' and self.pgsr.patch),
                        default_backend=self.worker.default_backend if self.worker.default_backend in choices else None,
                        outputs=list(map(str,self.storage.outputs)),locations=self.locations,
                        roots=list(map(str,self.storage.roots)),results=await asyncio.to_thread(self.storage.saved),
                        job=self.summary())
        if op=='browse':return await asyncio.to_thread(self.storage.browse,msg.get('path'))
        if op=='browse_output':return await asyncio.to_thread(self.storage.browse_output,msg.get('path'))
        if op=='mkdir_output':
            return await asyncio.to_thread(self.storage.mkdir_output,msg.get('directory'),msg.get('name'))
        if op=='info':return self.summary()
        if op=='reset':return await self.reset(msg)
        if op=='cancel':
            if self.busy and self.status.get('state')=='running':
                self.status['cancel']=True
                self.worker.cancel()
            return self.summary()
        if op in ('scene','picture'):
            root=self.current
            if not root or msg.get('serial')!=self.serial:raise ValueError('Reload this result')
            if self.busy:raise ValueError('GPU in use')
            if op=='scene':return await self.thread(archived,root)
            data,meta=await self.thread(self.render,root,msg['params'])
            return meta.get('pivot',data)
        if op=='view_quality':return await self._review(msg,exclude=False)
        if self.deleting:raise ValueError('History is busy')
        if self.busy:raise ValueError('A job is already running')
        if op in ('open','run','save') and 'expected_serial' in msg and msg['expected_serial']!=self.serial:
            raise ValueError('This preview has changed. Try again.')
        if op=='open':
            root=self.storage.result(msg.get('directory'),msg.get('name'))
            self.load(root)
            return self.summary()
        if op=='save':
            if self.current is None or self.status['state']!='ready':raise ValueError('No result to save')
            target=self.storage.target(msg.get('directory'),msg.get('name'))
            if target.is_relative_to(self.current):raise ValueError('Inside existing result')
            self.started=time.monotonic()
            original=self.status
            self.status=dict(original,state='saving',fraction=.9,stage='export')
            self.work=asyncio.create_task(self.copy_result(self.current,target,original))
            return self.summary()
        selection=original=None
        if op=='exclude_views':
            selection=await self._review(msg,exclude=True)
            original=self.status
            msg=view_quality.replay_options(original['metrics'])
            if self.pgsr and not self.pgsr.wide_weights and 'pgsr_distortion' in msg:
                from ..instantpgsr.trainer import default_distortion
                if msg['pgsr_distortion']==default_distortion() or self.pgsr.version=='v1':
                    msg.pop('pgsr_distortion')
            op='run'
        if op not in ('run','export_phone'):raise ValueError('Unknown action')
        if self.active_capture():raise ValueError('Wait for the phone reconstruction to finish')
        target=None
        if msg.get('save') or op=='export_phone':
            target=self.storage.target(msg.get('directory'),msg.get('name'))
        from_phone=op=='export_phone' or msg.get('capture',False)
        if selection is not None:
            source=selection.folder
        else:
            source=self.collect() if from_phone else self.storage.source(msg['input'])
        if op=='export_phone' and msg.get('isolate') is True:
            task=self.hub.current
            if (task.stop.is_set() or task.selection!='offline' or task.metrics.get('variant')!='offline'
                    or type(msg.get('run_id')) is not int or msg['run_id']!=task.i
                    or type(msg.get('round')) is not int or msg['round']!=task.offline.round):
                raise ValueError('This capture has changed. Try again.')
            # This is an export of a durable phone model. Never call load(),
            # which would replace and discard the unrelated temporary preview.
            work=self.work=asyncio.create_task(self.thread(self.export_capture,source,target))
            try:
                await asyncio.shield(work)
            finally:
                if self.work is work and work.done():
                    self.work=None
            self.storage.remember(target)
            return dict(state='saved',name=target.name,path=str(target))
        mode=msg.get('mode','gs')
        if mode not in ('sfm','gs'):raise ValueError('Invalid mode')
        if op=='run' and from_phone and mode=='gs' and self.pgsr is not None and 'backend' not in msg:
            msg={**self.phone_refit,**msg}
        backend=msg.get('backend')
        if backend is not None and (op=='export_phone' or mode!='gs' or backend not in self.backends()):
            raise ValueError('Unavailable offline trainer')
        if mode=='gs':
            backend=backend or self.worker.default_backend
            if backend=='instantpgsr' and msg.get('geometry') is True:
                raise ValueError('InstantPGSR uses single-view supervision only')
        if 'pgsr_preset' in msg and (backend!='instantpgsr' or mode!='gs' or op=='export_phone' or
                                     not self.pgsr or msg['pgsr_preset'] not in self.pgsr.presets):
            raise ValueError('Invalid InstantPGSR preset')
        if 'zipdepth_weight' in msg and msg['zipdepth_weight'] is None:
            raise ValueError('Invalid ZipDepth weight')
        if 'zipdepth_patch' in msg and msg['zipdepth_patch'] is None:
            raise ValueError('Invalid ZipDepth patch fraction')
        options=zipdepth_options(mode,backend,msg.get('zipdepth',False),msg.get('zipdepth_weight'),msg.get('zipdepth_patch'))
        if options.get('zipdepth_patch') and not (self.pgsr and self.pgsr.patch):
            raise ValueError('ZipDepth patches are unavailable for this job')
        if options and (op=='export_phone' or not self.pgsr or zipdepth_status(self.pgsr)!='ready'):
            raise ValueError('ZipDepth is unavailable for this job')
        if 'pgsr_distortion' in msg:
            if msg['pgsr_distortion'] is None or op=='export_phone' or not self.pgsr:
                raise ValueError('Invalid distortion weight')
            check_distortion(mode,backend,msg['pgsr_distortion'])
            options['pgsr_distortion']=float(msg['pgsr_distortion'])
        if self.pgsr and backend=='instantpgsr':
            self.pgsr.check_weights(options)
        if 'pgsr_preset' in msg:
            options['pgsr_preset']=msg['pgsr_preset']
        self.started=time.monotonic()
        self.serial+=1
        self.status=dict(state='running',serial=self.serial,stage='decode',fraction=0.,name=source.name)
        self.work=asyncio.create_task(self.execute(source,target,mode,msg,from_phone,op=='export_phone',
                                                   backend,options,selection,original))
        return self.summary()

    async def copy_result(self,source,target,original):
        def copy():
            with destination(target) as dest:
                shutil.copytree(source,dest,dirs_exist_ok=True)
                os.utime(dest,None)  # copytree also copies the source folder's timestamp.
        try:
            await asyncio.to_thread(copy)
            self.load(target,model_id=original['model_id'])
        except Exception as exc:
            self.status=dict(original,save_error=str(exc))

    def capture_input(self,root,folder):
        from lineage import sources
        _,files=sources(root)
        data=json.loads((root/'run.json').read_text())
        excluded=set(data.get('manually_excluded',[]))
        names=[f'{i:08d}.jpg' for i in range(len(files))]
        folder.mkdir()
        for i,file in enumerate(files):
            if i not in excluded:(folder/names[i]).symlink_to(file.resolve())
        return dict(directory=None,names=names,excluded=sorted(excluded),
                    input_name='Phone',source_type='images')

    def export_capture(self,source,out):
        from ..instantgs.gaussian import export_gaussians
        from lineage import sources
        with destination(out) as dest:
            _,files=sources(source)
            raw=dest/'images'
            raw.mkdir()
            for i,f in enumerate(files):shutil.copyfile(f,raw/f'{i:08d}.jpg')
            shutil.copytree(source/'sparse',dest/'sparse')
            cache=dest/'.instantmap'
            cache.mkdir()
            for name in ('run.json','trajectory.npz','map.npz'):
                shutil.copy2(source/name,cache/name)
            if (source/'quality.json').is_file():
                shutil.copy2(source/'quality.json',cache/'quality.json')
            if (source/'planes'/'first.npz').is_file():
                (dest/'planes').mkdir()
                shutil.copy2(source/'planes'/'first.npz',dest/'planes'/'first.npz')
            ply=export_gaussians(source,dest)
            (cache/'gs').mkdir()
            shutil.copy2(source/'gs/onlinegs.json',cache/'gs/onlinegs.json')
            try:os.link(ply,cache/'gs/onlinegs.ply')
            except OSError:shutil.copyfile(ply,cache/'gs/onlinegs.ply')
            data=json.loads((source/'run.json').read_text())
            data.update(input_name='Phone',width=1280,height=720,mode='gs',video=True)
            (dest/'metrics.json').write_text(json.dumps(data,indent=2))

    async def execute(self,source,target,mode,msg,from_phone,export,backend,options,selection=None,original=None):
        try:
            await self.thread(self.clear)
            with tempfile.TemporaryDirectory(dir=self.scratch.name) as temp:
                folder=Path(temp)
                if export:
                    self.status.update(stage='export',fraction=.85)
                    await self.thread(self.export_capture,source,target)
                else:
                    review=dict(directory=None if from_phone else str(source))
                    if selection is not None:
                        source=folder/'images'
                        await asyncio.to_thread(selection.link,source)
                        meta=original['metrics']
                        review=dict(selection.manifest(),input_name=meta.get('input_name',original['name']),
                                    source_type=meta.get('source_type','images'))
                    elif from_phone:
                        files=folder/'images'
                        review=await asyncio.to_thread(self.capture_input,source,files)
                        source=files
                    target=target or Path(self.scratch.name)/f'job-{time.monotonic_ns()}'
                    await self.worker.run(self.status, source=str(source), output=str(target), backend=backend,
                        geometry=(mode=='gs' and backend!='instantpgsr' and (from_phone or msg.get('geometry') is True)),
                        mode=mode, fps=float(msg.get('fps',5)), width=int(msg.get('width',0)),
                        video=bool(msg.get('video')),review=review, **options)
                    if selection is not None and selection.bundled:
                        await asyncio.to_thread(selection.copy_samples,target)
                    elif from_phone:
                        await asyncio.to_thread(shutil.copytree,source,target/'images')
                    if selection is not None and self.status.get('cancel'):
                        raise RuntimeError('Cancelled')
                self.load(target)
        except Exception as exc:
            if original is not None:
                # A failed edit or cancellation must not destroy the preview.
                self.serial+=1
                self.status=dict(original,serial=self.serial,
                                 memory_error=not self.status.get('cancel') and cuda_oom(exc),
                                 exclude_error='' if self.status.get('cancel') else str(exc)[:360])
                if target and target.parent==Path(self.scratch.name) and target!=self.current:
                    await asyncio.to_thread(shutil.rmtree,target,True)
                return
            if self.status.get('cancel'):
                self.status=dict(state='cancelled')
                return
            traceback.print_exc()
            self.status=dict(state='failed',error=str(exc)[:360],memory_error=cuda_oom(exc))

    async def close(self):
        self.resetting=True
        if self.review_task:
            await asyncio.gather(self.review_task,return_exceptions=True)
        if self.watch:
            self.watch.cancel()
            await asyncio.gather(self.watch,return_exceptions=True)
        if self.work:
            self.worker.cancel()
            await asyncio.gather(self.work,return_exceptions=True)
        await self.worker.stop()
        await self.thread(self.clear)
        self.pool.shutdown()
        self.scratch.cleanup()
