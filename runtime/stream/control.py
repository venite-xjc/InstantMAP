"""Isolate the network loop from mutable model state and CUDA ownership."""
from pathlib import Path
from queue import Queue,Empty,Full
from time import perf_counter as clock
from threading import Event,Thread
from concurrent.futures import Future
from instantmap.system.phone_preview import PreviewFrame
from collections import deque
from tempfile import TemporaryDirectory
import gc,logging,io,json,os,csv,secrets
from PIL import Image
import torch
from capture import CLIPS,HERE
from ingest import Phone
from recording import correction_stats,correction_page
from live import Live
import rebuild_dispatch
import recapture
from viewer import Renderer
from memory_guard import gpu_memory, offline_minimum, cuda_oom

MODELS={'office':CLIPS[0],'hallway':CLIPS[1]}
ARCHIVE=HERE/'tests'/os.getenv('STREAM_ARCHIVE','check30')

def models():
    # Never substitute a previous release's checkpoint for an unbuilt v9 one.
    files=('run.json','frames.csv','trajectory.npz','gs/onlinegs.json','gs/onlinegs.ply')
    return [name for name,scene in MODELS.items() if all((ARCHIVE/scene/path).is_file() for path in files)]

def valid(data):
    if not (100<len(data)<=1200000 and data.startswith(b'\xff\xd8')):return False
    try:
        with Image.open(io.BytesIO(data),formats=('JPEG',)) as im:
            return im.size==(1280,720)
    except (ValueError,OSError,Image.DecompressionBombError):return False

class Task:
    def __init__(self,i,source,fps,phone=None):
        self.i,self.source,self.fps,self.phone=i,source,fps,phone
        self.stop=Event()
        self.commands=Queue(5)
        self.rtimes=deque(maxlen=90)
        self.metrics={}
        self.memory={}
        self.next_memory=0.
        self.corrections=[]
        self.entered=False
        self.selection='stream'
        self.extra=self.offline=None
        self.retry_request=None
        self.publish(dict(state='loading',ready=False,message='正在初始化 GPU'))
        self.rms=0.

    def sample_memory(self):
        # GPU calls stay on the owner thread, never in the WebSocket loop.
        now=clock()
        if self.entered and self.phone and now>=self.next_memory:
            self.next_memory=now+1.
            self.memory=gpu_memory()

    def publish(self,info):
        self.sample_memory()
        if self.entered and self.phone and info.get('state')=='live':
            rebuild_dispatch.prepare(self.phone,self.memory.get('gpu_free_bytes',0))
        info.setdefault('variant','stream')
        if self.phone and info['variant']!='pickup':
            info['received']=info.get('offline_active_inputs', info.get('offline_inputs',self.phone.incoming)) if info['variant']!='stream' else self.phone.incoming
            info['dropped']=info.get('dropped',0)+self.phone.dropped
            info['queue']=info.get('queue',0)+self.phone.q.qsize()
            info.setdefault('offline_state','waiting')
            if getattr(self.phone,'replay_capture',None):
                info['replay_capture']=self.phone.replay_capture
        if info['variant']=='stream' and info.get('tracking_review'):
            info['_source_ids']=info['tracking_review'].get('source_ids')
        recapture.publish(info)
        self.metrics=dict(info,source=self.source,run_id=self.i)

    def stats(self):
        times=list(self.rtimes)
        active=[t for t in times if t>clock()-2]
        info=dict(self.metrics)
        info.pop('_source_ids',None)
        info.update(self.memory)
        if self.phone and info.get('offline_state')=='running' and getattr(self.phone,'ended',None):
            info['rebuild_elapsed_s']=round(clock()-self.phone.ended,1)
        elif info.get('resume_state')=='training':
            info['rebuild_elapsed_s']=info.get('resume_elapsed_s',0)
        if self.phone:
            count=info.get('offline_inputs',self.phone.incoming)
            if info.get('resume_state') in ('capturing','training','failed'):
                count=(self.offline.info['offline_inputs'] if self.offline else count)+info.get('resume_count',0)
            info['offline_required_min_bytes']=offline_minimum(info.get('retry_inputs',count))
        info.update(correction_stats(self.corrections))
        if info['state']!='live':info['correction_pending']=False
        if self.phone and self.phone.archive:
            info.update(self.phone.archive.stats())
        return dict(info,type='stats',render_ms=self.rms,
            render_fps=0. if len(active)<2 else (len(active)-1)/max(.001,active[-1]-active[0]))

    def deliver(self,viewer,timeout=0.):
        try:f,params=self.commands.get(timeout=timeout)
        except Empty:return False
        if not f.set_running_or_notify_cancel():return False
        try:
            if isinstance(params,PreviewFrame):
                f.set_result(params.draw(self,viewer))
                return True
            if params.get('sparse'):
                from instantmap.system.geometry import live_packet
                data,meta=live_packet(viewer),dict(total_ms=0.,sparse=True)
            else:data,meta=viewer.render(params)
            meta.update(variant=self.metrics['variant'],run_id=self.i,resume_round=self.metrics.get('resume_round',0),
                        pickup_id=self.metrics.get('pickup_id'))
            self.rms=meta['total_ms']
            self.rtimes.append(clock())
            f.set_result((data,meta))
        except Exception as exc:
            f.set_exception(exc)
        return True

    def hold(self,viewer,live=None):
        info=viewer.info() if viewer else dict(ready=False,cameras=0,gaussians=0)
        info.pop('directions',None)
        if live and info['ready']:
            info.update(live.status,registered=live.t.registered,dropped=live.dropped,received=live.received,
                fps=0,tracking_fps=0,queue=0)
            info.update(live.g.stats(),gs_ms=live.g.events[-1]['train_ms'])
            info.update(gs_training=False,gs_refreshing=False,gs_train_ms=0.,
                        final_s=getattr(live.g,'final_s',None))
        else:
            info.update(registered=info['cameras'],received=info['cameras'],dropped=0)
            if hasattr(self,'archive'):info.update(self.archive)
        stream_ready=info['ready']
        if live:
            info['tracking_review']=live.status.get('tracking_review')
            info['preview_errors']=live.g.gs.replay.loss
        info.update(state='ready' if stream_ready else 'loading',stream_available=stream_ready,
                    message='重建已就绪' if stream_ready else '流式建图未完成，正在尝试离线重建')
        self.publish(dict(info))
        if self.phone and live:
            print('stream result', self.phone.incoming, 'registered',live.t.registered,
                  'cameras',info['cameras'],'gaussians',info['gaussians'],flush=True)
        # No more optimization. Return training storage to the driver before
        # launching another CUDA context on this same physical device.
        retire=live and not live.save and hasattr(live.g,'final_s')
        if retire:
            before=torch.cuda.memory_reserved()
            live.g.retire()
            info['target_bytes']=0
            torch.cuda.empty_cache()
            print('retired_MiB',round(before/2**20),round(torch.cuda.memory_reserved()/2**20),flush=True)
        if not self.phone:
            while not self.stop.is_set():self.deliver(viewer,.05)
            return
        from postcapture import OfflinePass
        from supplement import Continuation
        job=OfflinePass()
        extra=self.extra=Continuation()
        models={'stream':(viewer,info)}
        shown=None
        prior_state=extra.state
        last=None
        def add_model(name,model):
            alt=model.viewer.info()
            alt.pop('directions',None)
            alt.update(state='ready',registered=alt['cameras'],
                       message='离线重建已就绪',gs_training=False,gs_refreshing=False,
                       stream_available=stream_ready,queue=0,tracking_fps=0,fps=0)
            models[name]=(model.viewer,alt)
        try:
            if self.stop.is_set():return
            job.launch(self.phone)
            while not self.stop.is_set():
                self.sample_memory()
                retry=self.retry_request
                if retry is not None:
                    last=None
                    if self.offline:
                        extra.request_rerun(retry,retry=True)
                        self.selection='offline'
                    else:
                        failed,job=job,OfflinePass()
                        job.retry(failed,retry,phone=self.phone)
                if job.viewer is not None and job.quality_update():
                    last=None
                if extra.previous and extra.previous.quality_update():
                    last=None
                loaded=job.poll()
                if not loaded and self.offline:
                    promoted=extra.poll(job)
                    if promoted:
                        models['previous']=models['offline']
                        job=promoted
                        loaded=True
                if loaded:
                    if not self.offline and job.round:
                        extra.previous=job.previous()
                        if extra.previous:add_model('previous',extra.previous)
                    add_model('offline',job)
                    if not self.stop.is_set():job.remember(self.stop)
                    self.offline=job
                    self.selection='offline'
                if self.offline and not extra.pending and not extra.rerun_options:
                    if extra.phone or extra.memory_error:
                        rebuild_dispatch.discard(job.standby)
                        job.standby=None
                    else:
                        options = getattr(self, 'refit_options', None) or getattr(self.phone, 'phone_refit', None)
                        if options:
                            job.prepare_rerun(options)
                preview=extra.preview
                if preview and preview.available and shown!=preview.id:
                    shown=preview.id
                    self.selection='pickup'
                if ((self.selection=='pickup' and (not preview or not preview.available))
                        or (prior_state!=extra.state and extra.state=='failed')):
                    self.selection='offline'
                prior_state=extra.state
                selected=self.selection
                report=extra.previous if selected=='previous' else job
                status=extra.stats(selected,job) if self.offline else {}
                mark=(selected,report.info['offline_state'],tuple(status.items()))
                if last!=mark:
                    last=mark
                    if selected=='pickup':
                        current,metadata=preview.gs.viewer,preview.info()
                        metadata.update(stream_available=stream_ready)
                    else:
                        current,metadata=models[selected]
                    new=dict(metadata,variant=selected,**report.info,**status)
                    if not stream_ready and mark[1] in ('skipped','failed'):
                        new.update(state='error',message=report.info['offline_message'])
                    self.publish(new)
                if retry is not None:
                    self.retry_request=None
                self.deliver(current,(0. if preview and preview.active else .012) if extra.phone else .05)
        finally:
            extra.close()
            job.close()

    def run(self,standby=None):
        if self.source in MODELS:
            name=MODELS[self.source]
            root=ARCHIVE/name
            if not (root/'run.json').is_file():raise FileNotFoundError(f'Missing v9 archive {name}')
            run=json.loads((root/'run.json').read_text())
            if 'times' in run:
                times=run['times']
                with (root/'frames.csv').open() as f:
                    trend=[float(r['latency_ms']) for r in csv.DictReader(f)]
                self.archive=dict(archived=True,received=run['received'],registered=run['registered'],dropped=run['dropped'],psnr=run['psnr'],ssim=run['ssim'],views=run['views'],
                    latency_ms=times['all']['latency_ms']['mean'],p95_ms=times['all']['latency_ms']['p95'],
                    sfm_ms=times['all']['sfm_ms']['mean'],gs_ms=times['mapper']['train_ms']['mean'],
                    final_s=run['final_s'],queue=run['peak_queue'],trend=[round(x,2) for x in trend])
            changes=root/'corrections.json'
            if changes.is_file():
                self.corrections.extend(json.loads(changes.read_text()))
            view=Renderer.from_run(root)
            try:
                view.warmup()
                self.hold(view)
            finally:view.close()
        elif self.phone and getattr(self.phone,'restore_only',False):
            self.hold(None)
        elif self.source=='phone' and self.phone is None:
            self.publish(dict(state='waiting',ready=False,message='请在手机上点击开始采集'))
            self.stop.wait()
        else:
            with TemporaryDirectory(prefix='instantmap-') as temp:
                Live(self.source,self.fps,temp,budget=28,refresh=48,cap=2048 if self.phone else 512,
                     deliver=self.deliver,publish=self.publish,phone=self.phone,
                     save=False,stop=self.stop,hold=self.hold,standby=standby,
                     corrections=self.corrections).run()
            self.publish(dict(state='stopped',ready=False,message='本次采集已结束'))

    def cancel(self):
        self.stop.set()
        if self.phone:
            self.phone.end('cancelled')
            if not self.entered and self.phone.archive:
                self.phone.archive.close('cancelled')
        while True:
            try:f,_=self.commands.get_nowait()
            except Empty:break
            if not f.done():f.set_exception(RuntimeError('Source changed'))

class Controller:
    def __init__(self):
        self.current=None
        self.rev=0
        self.wake=Event()
        self.shutdown=Event()
        self.available=models()

    def start(self, *, refit_options=None):
        replay=os.environ.pop('STREAM_REPLAY_CAPTURE','')
        restore=os.environ.pop('STREAM_RESTORE_MODEL',None)
        if restore is None and not replay:
            from postcapture import last_model
            restore=last_model()
        if replay or restore:
            from postcapture import ArchivePhone, saved_capture
            cid=Path(restore).resolve().parent.parent.name if restore else replay
            if replay and replay!=cid:raise ValueError('Mismatched archive')
            _,count=saved_capture(cid)
            phone=ArchivePhone(cid)
            if refit_options is not None:
                phone.phone_refit=refit_options
            if restore:
                phone.restore=restore
                phone.restore_only=not replay
                if not replay:phone.incoming=count
        self.worker=Thread(target=self.work,name='gs-owner',daemon=True)
        self.worker.start()
        if replay or restore:self.change('phone',15,phone)
        else:self.change(self.available[0] if self.available else None)

    def change(self,source,fps=5,phone=None):
        if source not in (*CLIPS,*MODELS,'phone',None) or fps not in (5,15,30):
            raise ValueError('Bad source or fps')
        if source in MODELS and source not in models():
            raise ValueError('No exported model for that source')
        if self.current:self.current.cancel()
        self.rev+=1
        self.current=Task(self.rev,source,fps,phone) if source else None
        self.wake.set()

    def work(self):
        standby=None
        if os.getenv('STREAM_TRACK_GPU'):
            from isolate import Standby
            standby=Standby(os.environ['STREAM_TRACK_GPU'],2048)
        try:self.serve(standby)
        finally:
            if standby:standby.close()

    def serve(self,standby):
        while not self.shutdown.is_set():
            waiting=self.current
            if waiting and waiting.metrics.get('offline_memory_error'):
                waiting.sample_memory()
                if not self.wake.wait(1.):continue
            elif standby and not standby.idle and not (waiting and getattr(waiting.phone,'restore_only',False)):
                try:standby.prime()
                except Exception:logging.exception('Standby unavailable')
            self.wake.wait()
            self.wake.clear()
            job=self.current
            if job is None or job.stop.is_set():continue
            memory_error=False
            try:
                if standby and not getattr(job.phone,'restore_only',False):standby.prime()
                job.entered=True
                job.run(standby)
            except Exception as exc:
                logging.exception('Reconstruction failed')
                if cuda_oom(exc):
                    memory_error=True
                else:
                    job.publish(dict(ready=False,state='error',message='重建未完成，请检查输入画面或重新启动'))
            finally:
                job.cancel()
                rebuild_dispatch.discard(job.phone)
                if job.phone and job.phone.archive:
                    job.phone.archive.close('interrupted')
                    job.phone.archive.wait()
                gc.collect()
                torch.cuda.empty_cache()
            if memory_error:
                if standby:standby.close()
                job.memory.clear()
                job.next_memory=0.
                archive=getattr(job.phone,'archive',None)
                saved=bool(archive and archive.state=='saved' and archive.saved==job.phone.incoming)
                count=archive.saved-len(job.phone.excluded) if saved else 0
                message=('实时建图显存不足。原图已保存，请释放显存后重试。' if count>=3
                         else '实时建图显存不足，请检查已保存的原图。')
                job.publish(dict(ready=False,state='error',offline_state='failed',offline_memory_error=True,
                                 can_retry_offline=3<=count<=4096, retry_inputs=count, retry_id=secrets.token_hex(12),
                                 offline_message=message,message=message))

    def retry_offline(self, msg, settings):
        """Retry exactly the failed attempt, once, on the GPU owner thread."""
        task=self.current
        if (not task or not task.phone or task.retry_request is not None
                or type(msg.get('run_id')) is not int or msg['run_id']!=task.i
                or type(msg.get('round')) is not int or msg['round']!=task.metrics.get('resume_round',0)
                or not task.metrics.get('can_retry_offline') or not msg.get('retry_id')
                or msg['retry_id']!=task.metrics.get('retry_id')):
            raise ValueError('Retry no longer available')
        if task.stop.is_set():
            # Live tracking failed before hold(). Reuse only the finished archive.
            from postcapture import ArchivePhone
            phone=ArchivePhone(task.phone.archive.id)
            phone.incoming=task.phone.incoming
            phone.excluded=task.phone.excluded
            phone.phone_refit=settings
            phone.restore_only=True
            self.change('phone',15,phone)
        else:
            task.retry_request=settings
        return self.current.i

    def close(self):
        self.shutdown.set()
        self.change(None)
        self.worker.join(timeout=8)

    def corrections(self,index,uid,run_id):
        job=self.current
        if not job or (run_id is not None and run_id!=job.i):
            return correction_page([],-1,uid,self.rev)
        return correction_page(job.corrections.copy(),index,uid,job.i)

    def render(self,params):
        job=self.current
        if not job or not job.metrics.get('ready') or job.stop.is_set():raise RuntimeError('Model unavailable')
        f=Future()
        job.commands.put_nowait((f,params))
        return f

    def select_variant(self,run_id,variant):
        job=self.current
        if (not job or job.stop.is_set() or type(run_id) is not int or run_id!=job.i
                or (variant=='previous' and not job.metrics.get('previous_available'))
                or (variant=='pickup' and not job.metrics.get('pickup_available'))
                or variant not in ('stream','offline','previous','pickup') or job.metrics.get('offline_state')!='ready'
                or (variant=='stream' and not job.metrics.get('stream_available'))):
            raise ValueError('Model unavailable')
        job.selection=variant

    def stats(self):
        data=self.current.stats() if self.current else dict(type='stats',state='stopped',
            ready=False,run_id=self.rev,message='点击「手机采集」连接手机，或点击「切换场景」回放视频。')
        return dict(data,models=self.available)

