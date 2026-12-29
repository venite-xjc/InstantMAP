"""An authenticated phone pickup is independent of the live reconstruction."""
import base64
import logging
from threading import Thread
from time import perf_counter as clock
import cv2
from queue import Queue
from pickup_live import Preview, process

from ingest import Phone
from lineage import EXTRA, sources
from postcapture import OfflinePass
import rebuild_dispatch
from memory_guard import gpu_memory, cuda_oom
from recording import Recording, CaptureError, write, dump


def reference(model, frame):
    _, images = sources(model)
    gray = cv2.imread(str(images[frame]), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if gray is None or gray.shape != (720,1280,3):
        raise ValueError('Invalid reference image')
    small = cv2.resize(gray,(320,180),interpolation=cv2.INTER_AREA)
    url = 'data:image/jpeg;base64,' + base64.b64encode(cv2.imencode('.jpg',small)[1]).decode()
    mono = cv2.cvtColor(cv2.resize(gray,(640,360),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
    return mono, url, 4096-len(images)


class Pickup(Phone):
    def __init__(self, frame, ref, limit, parent):
        super().__init__()
        self.reference_frame = frame
        self.inliers = 0
        self.limit = limit
        self.base = 4096-limit
        self.located = Queue(maxsize=15)
        self.tracking = 'init'
        self.sfm_ms = 0.
        self.archive = Recording(root=EXTRA, supplement=True)
        self.parent = parent
        self.worker = Thread(target=self.guide,args=(ref,),name='pickup-guidance',daemon=True)
        self.worker.start()

    def push(self, *args):
        if self.incoming >= self.limit:
            raise CaptureError('当前场景已达 4096 张上限，请结束补拍')
        super().push(*args)

    def guide(self, ref):
        try:
            process(self,ref)
        except Exception:
            logging.exception('Reference overlap unavailable')
            self.tracking='failed'
            self.armed.set()
            self.finish.wait(90)
        finally:
            self.end('idle_timeout')
            self.archive.close(self.reason)
            if self.archive.wait() and not self.archive.error:
                write(self.archive.path/'parent.json', dump(dict(parent=self.parent.parent.name,
                      capture=self.parent.parent.parent.name, reference_frame=self.reference_frame)).encode())


class Continuation:
    """The GPU owner promotes only fully loaded and verified children."""
    def __init__(self):
        self.phone = self.pending = self.previous = self.preview = None
        self.rerun_options = None
        self.failed_pass = None
        self.state = 'ready'
        self.message = ''
        self.memory_error = False
        self.sfm_failed = False
        self.count = 0
        self.timer = self.elapsed = 0.

    def begin(self, frame, ref, limit, parent):
        if self.phone or self.pending or self.rerun_options or self.failed_pass or limit < 3:
            raise ValueError('Not available')
        self.phone = Pickup(frame, ref, limit, parent)
        self.sfm_failed = False
        self.memory_error = False
        self.state, self.message = 'capturing','请先与参考画面重叠，再横向缓慢补拍'
        self.elapsed = 0.
        return self.phone

    def request_rerun(self, settings, *, excluded=None, retry=False):
        """Queue one solve for the owner thread. Publish the options last."""
        if self.phone or self.pending or self.rerun_options or self.state=='training':
            raise ValueError('Already rebuilding')
        if retry != (self.failed_pass is not None):
            raise ValueError('Rebuild request changed')
        self.memory_error = self.sfm_failed = False
        self.timer, self.elapsed = clock(), 0.
        if not retry:self.count = 0
        self.rerun_excluded = excluded
        self.state, self.message = 'training', '正在用当前场景的全部原图重新优化'
        self.rerun_options = dict(settings)

    def fail(self, message):
        rebuild_dispatch.discard(self.phone)
        if self.pending:
            self.pending.close()
            if self.memory_error:
                self.failed_pass = self.pending
            self.pending = None
        self.phone = None
        self.rerun_options = None
        self.state,self.message = 'failed',message

    def poll(self, current):
        try:
            if self.rerun_options and self.pending is None:
                self.pending = OfflinePass()
                if self.failed_pass:
                    failed, self.failed_pass = self.failed_pass, None
                    self.pending.retry(failed,self.rerun_options,parent=current)
                else:
                    self.pending.extend(current,rerun=self.rerun_options,excluded=self.rerun_excluded)
            if self.phone:
                incoming = self.phone
                rebuild_dispatch.prepare(incoming,lambda:gpu_memory().get('gpu_free_bytes',0))
                if not self.preview or self.preview.id!=incoming.archive.id:
                    if self.preview:self.preview.close()
                    self.preview=Preview(incoming)
                self.preview.update(incoming)
                self.count = incoming.incoming
                if not incoming.finish.is_set() or incoming.worker.is_alive():
                    return
                if self.preview.gs and not incoming.located.empty():return
                self.preview.finish(incoming)
                if incoming.reason not in ('phone_stop','desktop_stop'):
                    return self.fail('补拍中断，已保留原模型，请重新配对')
                if incoming.archive.error or incoming.archive.saved != incoming.incoming:
                    return self.fail('补拍原图保存不完整，已保留原模型')
                if incoming.incoming < 3:
                    self.sfm_failed=True
                    return self.fail('至少需要 3 张补拍图，请从原视角开始缓慢移动')
                self.pending = OfflinePass()
                self.pending.extend(current,incoming)
                rebuild_dispatch.discard(incoming)
                self.phone = None
                self.timer = clock()
                self.state,self.message = 'training','正在用全部原图重跑离线 SfM 和高斯训练'
            if self.pending:
                self.elapsed = clock()-self.timer
                if self.pending.poll():
                    if self.previous:
                        self.previous.close()
                    promoted,self.pending = self.pending,None
                    self.previous = current
                    self.rerun_options = None
                    self.state = 'ready'
                    self.message = promoted.info.get('quality_warning') or '全量离线重建完成，可切换上版离线对比'
                    return promoted
                if self.pending.info['offline_state']=='failed':
                    self.memory_error = self.pending.info.get('offline_memory_error',False)
                    self.sfm_failed = self.pending.info.get('offline_sfm_failed',False)
                    self.fail(self.pending.info['offline_message'])
        except Exception as exc:
            logging.exception('Failed to continue scene')
            if cuda_oom(exc) and self.pending and 'offline_inputs' in self.pending.info:
                self.pending.memory_failure()
                self.memory_error = True
                return self.fail(self.pending.info['offline_message'])
            self.fail('重跑失败，已保留当前模型，请检查服务日志' if self.rerun_options else
                      '离线重建失败，原模型保留。请检查服务日志')

    def stats(self, selected, current):
        p = self.phone
        live=self.preview.stats() if self.preview else dict(pickup_available=False,pickup_id=None)
        failed = self.failed_pass
        if failed and self.memory_error:
            live.update(can_retry_offline=True, retry_id=failed.info['retry_id'],
                        retry_inputs=failed.info['retry_inputs'], retry_reload=failed.reload)
        return dict(**live,resume_state=self.state, resume_message=self.message or current.info.get('quality_warning',''),
                    resume_memory_error=self.memory_error, resume_sfm_failed=self.sfm_failed,
                    resume_count=p.incoming if p else self.count, resume_round=current.round,
                    resume_inliers=p.inliers if p else 0, resume_elapsed_s=round(self.elapsed,1),
                    previous_available=self.previous is not None,
                    rerunning=bool(self.rerun_options),
                    can_rerun=not (p or self.pending or self.rerun_options or failed or self.state=='training'),
                    can_resume=(selected=='offline' and not p and not self.pending and not self.rerun_options and not failed and
                                current.info['offline_inputs'] <= 4093))

    def close(self):
        if self.phone:
            rebuild_dispatch.discard(self.phone)
            self.phone.end('cancelled')
            self.phone.worker.join(timeout=2.)
        if self.preview:self.preview.close()
        for job in (self.pending,self.previous):
            if job:job.close()
