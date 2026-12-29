"""Single-GPU post-capture job with isolated training and optional plane rendering."""
import json
import logging
from math import isfinite
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile
from time import perf_counter as clock
from threading import Lock
from types import SimpleNamespace

from ingest import Phone
from memory_guard import gpu_memory, offline_minimum, memory_shortfall, cuda_oom, worker_oom
import recording
import rebuild_dispatch
import handoff
import recapture
import view_quality

HERE = Path(__file__).resolve().parent
STATE = recording.ROOT.parent
RECENT = STATE/'service'/'last_offline.json'
_selection_lock = Lock()


def forget_selection():
    # Drop only the auto-restore pointer. Original photos and model files remain.
    with _selection_lock:
        RECENT.unlink(missing_ok=True)


def last_model():
    """Resolve only server-owned offline results, never a path from the browser."""
    try:
        if not RECENT.exists() or RECENT.is_symlink():
            return ''
        p = (STATE / json.loads(RECENT.read_text())['model']).resolve(strict=True)
        cid, _, leaf = p.relative_to(STATE/'offline_runs').parts
        if leaf == 'model' and (p/'gs'/'onlinegs.ply').is_file():
            saved_capture(cid)
            return str(p)
    except (KeyError,TypeError,ValueError,OSError):
        logging.exception('Ignoring unavailable last model')
    return ''


def saved_capture(cid):
    with recording._directory(recording.ROOT) as directory:
        header, _ = recording._archive(directory, cid, False)
    path = recording.ROOT / cid
    if (path / 'images').is_symlink() or not (path / 'images').is_dir():
        raise ValueError('Invalid capture directory')
    return path, header['received']


class ArchivePhone(Phone):
    """Replay original arrival intervals once. No new archive and no saved poses."""
    def __init__(self, cid):
        super().__init__(record=False)
        self.replay_capture = cid

    def packets(self, stop):
        from phone_replay import timeline, read
        root, count = saved_capture(self.replay_capture)
        entries = timeline(root, all_inputs=True)
        if len(entries) != count:
            raise ValueError('Capture is incomplete')
        self.armed.set()
        base = clock()
        for r in entries:
            due = base + (r['elapsed_ns'] - entries[0]['elapsed_ns']) * 1.e-9
            a = clock()
            data = read(root, r)
            read_ms = (clock()-a)*1000
            if stop.wait(max(0., due-clock())):
                return
            self.incoming += 1
            yield r,due,data,read_ms
        self.end('replay_complete')

    def __call__(self, send, stop):
        from capture import Input, jpg
        for r,due,data,read_ms in self.packets(stop):
            t = clock()
            img = jpg(data)
            if img is None or img.shape != (720,1280,3):
                raise ValueError('Invalid archived JPEG')
            if not send(Input(r['source_frame'],r['name'],img,due,read_ms,(clock()-t)*1000)):
                return


class OfflinePass:
    planes_enabled = False

    def __init__(self):
        self.proc = self.viewer = self.preparing = None
        self.standby = None
        self.resident = False
        self.cached = False
        self.next_review = 0.
        self.quality = view_quality.Report()
        self.awaiting_comparison = False
        self.excluded = frozenset()
        self.supplement = None
        self.reload = False
        self.stop_time = None
        self.started = self.output = None
        self.info = dict(offline_state='waiting', offline_message='等待拍摄结束')

    def update(self, state, message, **kw):
        if state=='failed':self.drop_preload()
        self.info = dict(self.info, offline_state=state, offline_message=message, **kw)
        print('offline', state, message, kw, flush=True)

    def memory_failure(self, message='离线重建时显存不足。已保留原图，请释放显存后重试。', *, reload=False):
        self.reload = reload
        self.close()
        count = self.info['offline_inputs'] - len(self.excluded)
        self.update('failed', message, offline_memory_error=True, offline_sfm_failed=False,
                    can_retry_offline=True, retry_id=secrets.token_hex(12), retry_inputs=count,
                    retry_reload=reload)

    def retry(self, failed, settings, *, phone=None, parent=None):
        # The server owns all paths and exclusions. No images or live GPU objects
        # are held by a retry ticket, and no failed output directory is reused.
        self.excluded = failed.excluded
        self.supplement = failed.supplement
        if failed.reload:
            self.restore(failed.output, failed.output.parent.parent.name)
        elif phone is not None:
            phone.phone_refit = settings
            phone.ended = clock()
            self.launch(phone)
        elif self.supplement:
            cid, count = self.supplement
            attempt = SimpleNamespace(archive=SimpleNamespace(id=cid), incoming=count,
                                      excluded=self.excluded, phone_refit=settings)
            self.extend(parent, attempt)
        else:
            self.extend(parent, rerun=settings, excluded=self.excluded)

    def fits(self, count):
        """Block an impossible full pass only after original JPEGs are safe."""
        import torch
        torch.cuda.empty_cache()
        free = gpu_memory().get('gpu_free_bytes')
        self.info['offline_required_min_bytes']=offline_minimum(count)
        msg = memory_shortfall(count, free)
        if msg:
            self.memory_failure(msg)
            return False
        return True

    def drop_preload(self):
        if self.preparing:
            self.preparing.close()
            self.preparing=None

    def submit(self, phone, run, cmd, env):
        self.proc=rebuild_dispatch.submit(phone,run,cmd,env)
        self.preload(getattr(phone,'phone_refit',{}))

    def preload(self, settings):
        # Overlap Python and shared-library loading with the solve. The child
        # must wait for published.json before opening the PLY or creating CUDA state.
        if (self.planes_enabled and not handoff.pending(self.proc) and os.getenv('INSTANTMAP_PREWARM','1')!='0'
                and settings.get('backend')=='instantpgsr'):
            try:
                from instantmap.instantpgsr.view_worker import ArchiveRenderer
                self.preparing=ArchiveRenderer(self.output,0)
                self.preparing.prime()
            except Exception:
                self.drop_preload()
                logging.exception('Will load the plane viewer on demand')

    def launch(self, phone):
        try:
            if getattr(phone, 'restore', None):
                self.restore(phone.restore, phone.replay_capture)
                return
            if phone.archive and not phone.archive.wait():
                raise RuntimeError('Archive writer still running')
            cid = phone.archive.id if phone.archive else phone.replay_capture
            root, n = saved_capture(cid)
            if n != phone.incoming:
                raise ValueError('Unexpected capture length')
            if not 3 <= n <= 4096:
                self.update('skipped', '离线重建需要 3 到 4096 张输入图像', offline_sfm_failed=n<3)
                return
            self.info['offline_inputs']=n
            self.excluded=excluded=getattr(phone,'excluded',frozenset())
            if not self.fits(n-len(excluded)):return
            parent = STATE / 'offline_runs' / cid
            parent.mkdir(parents=True, mode=0o700, exist_ok=True)
            run = Path(tempfile.mkdtemp(prefix='v10-', dir=parent))
            self.output = run / 'model'
            self.started = clock()
            # Inherit the server's one visible GPU and isolate native v10 state.
            env = dict(os.environ)
            env.pop('STREAM_TRACK_GPU', None)
            env.pop('STREAM_REPLAY_CAPTURE', None)
            cmd = [sys.executable, '-Bu', str(HERE/'offline_worker.py'),
                   '--capture',str(root),'--out',str(self.output)]
            cmd += view_quality.filter_args(excluded)
            self.stop_time=getattr(phone,'ended',None)
            self.submit(phone,run,cmd,env)
            print('offline worker', self.proc.pid, run, flush=True)
            self.update('running', '正在从原图重新估计相机并训练高斯', offline_inputs=n)
        except Exception as exc:
            logging.exception('Could not start offline pass')
            if cuda_oom(exc) and 'offline_inputs' in self.info:
                return self.memory_failure()
            self.update('failed', '无法开始离线重建，请检查拍摄存档')
        finally:
            rebuild_dispatch.discard(phone)

    def restore(self, output, cid):
        from lineage import sources
        self.output = Path(output).resolve(strict=True)
        chain, images = sources(self.output)
        if chain[0] != cid or (self.output/'rejected.json').exists():
            raise ValueError('Inconsistent restore model')
        self.started = clock()
        self.cached = True
        self.update('loading','正在恢复离线模型',offline_inputs=len(images))

    def extend(self, parent, phone=None, *, rerun=None, excluded=None):
        if (phone is None)==(rerun is None):
            raise ValueError('Expected a pickup or an existing capture set')
        count=parent.info['offline_inputs']+(phone.incoming if phone else 0)
        self.info['offline_inputs']=count
        if phone:
            self.supplement=(phone.archive.id, phone.incoming)
        self.excluded=excluded=getattr(parent,'excluded',frozenset()) | (getattr(phone,'excluded',None) or excluded or frozenset())
        if not self.fits(count-len(excluded)):return
        run = Path(tempfile.mkdtemp(prefix='resume-', dir=parent.output.parent.parent))
        self.output = run / 'model'
        self.started = clock()
        env = dict(os.environ)
        env.pop('STREAM_TRACK_GPU', None)
        env.pop('STREAM_REPLAY_CAPTURE', None)
        cmd = [sys.executable,'-Bu',str(HERE/'resume_worker.py'),'--parent',str(parent.output),
               '--out',str(self.output)]
        cmd += view_quality.filter_args(excluded)
        if rerun is not None:
            ticket=parent.standby or SimpleNamespace()
            ticket.phone_refit=rerun
            self.submit(ticket,run,[*cmd,'--rerun'],env)
            parent.standby=None
        else:
            self.stop_time=getattr(phone,'ended',None)
            self.submit(phone,run,[*cmd,'--supplement',phone.archive.id],env)
        print('continuation', self.proc.pid, run, flush=True)
        self.update('running','正在从全部原图重新离线建图并训练',offline_inputs=count)

    def remember(self, stop=None):
        try:
            timing=self.output/'wall_time.json'
            if not timing.exists():
                recording.write(timing,recording.dump(dict(seconds=self.info['offline_s'],to_view=self.info.get('stop_to_view_s'),load=self.info.get('offline_load_s'),
                    handoff=self.info.get('offline_handoff'),to_worker=self.info.get('stop_to_worker_s'),
                    startup=self.info.get('offline_startup_s'))).encode())
            with _selection_lock:
                if stop is None or not stop.is_set():
                    recording.write(RECENT, recording.dump(dict(model=str(self.output.relative_to(STATE)))).encode())
        except (OSError,ValueError):
            logging.exception('Failed to persist model selection')

    def previous(self):
        if not self.round:return
        prev=OfflinePass()
        try:
            parent=json.loads((self.output/'lineage.json').read_text())['parent']
            folder=self.output.parent.parent
            if parent!=Path(parent).name or not parent.startswith(('v10-','resume-')):
                raise ValueError('Bad parent name')
            prev.restore(folder/parent/'model',folder.name)
            if prev.poll() and prev.round+1==self.round:
                return prev
        except Exception:
            logging.exception('Could not restore previous version')
        prev.close()

    def publish_quality(self, report):
        # Never clear pending while the rows are still being read. WebSocket
        # clients stop polling on the first completed report.
        self.quality = report
        self.info.update(quality_pending=report.pending, quality_failed=report.failed)

    def read_comparison(self, run, running):
        self.awaiting_comparison = bool(running and run.get('new_views') and not run.get('comparison'))
        self.info.update(comparison=run.get('comparison'), quality_warning=run.get('quality_warning',''))

    def read_quality(self,run, *, running=False, cached=False):
        self.excluded=view_quality.checked_ids(run.get('manually_excluded',[]),run['received'])
        if self.excluded.intersection(self.frame_ids):
            raise ValueError('Excluded cameras in published model')
        self.info['offline_active_inputs']=run['received']-len(self.excluded)
        path=self.output/'quality.json'
        q={}
        available=path.is_file()
        if available:
            try:
                q=json.loads(path.read_text())
                if not isinstance(q,dict):
                    raise ValueError('Invalid quality report')
            except (ValueError,OSError):
                logging.warning('Ignoring unreadable quality report')
                q={}
        rows=view_quality.scores(q.get('per_view'), self.frame_ids)
        def mean(name):
            value=q.get('mean_'+name)
            if type(value) in (int,float) and isfinite(value):
                return value
            if rows:
                return round(sum(row[name] for row in rows)/len(rows), 5)
        # Optional patch hints and geometry diagnostics are independent of the
        # whole-image scores. An old or malformed hint cannot blank the chart.
        targets=q.get('targets',[])
        try:
            guide=recapture.offline(run,dict(per_view=rows, targets=targets),self.frame_ids,self.covered)
        except (ValueError,KeyError,TypeError,IndexError,AttributeError,OverflowError):
            logging.exception('Ignoring invalid capture hints')
            targets=[]
            try:
                guide=recapture.offline(run,dict(per_view=rows),self.frame_ids,self.covered)
            except (ValueError,KeyError,TypeError,IndexError,AttributeError,OverflowError):
                logging.exception('Ignoring invalid geometry diagnostics')
                guide=None
        self.info.update(offline_guidance=guide, weak_views=targets, quality_psnr=mean('psnr'),
                         quality_source=q.get('source'),
                         quality_ssim=mean('ssim'), offline_rebuild=run.get('rebuild'))
        self.read_comparison(run, running)
        pending=running and not available
        self.publish_quality(view_quality.Report(tuple(rows), pending, not pending and not cached and not rows))

    def quality_update(self):
        if self.proc is None:return False
        code=self.proc.poll()
        if code is not None:self.proc=None
        if not self.quality.pending and not self.awaiting_comparison:return False
        done=code is not None
        if code is None:
            if clock()<self.next_review:return False
            # The worker commits quality.json atomically. Do not wait for
            # Python/CUDA teardown on a shared filesystem to show the hints.
            self.next_review=clock()+.25
            done=self.resident and (self.output/'quality.done').is_file()
            if not done and not (self.quality.pending and (self.output/'quality.json').is_file()):return False
        try:
            run=json.loads((self.output/'run.json').read_text())
            if self.quality.pending:
                self.read_quality(run, running=not done)
            else:
                self.read_comparison(run, running=False)
        except (ValueError,OSError,KeyError,TypeError,AttributeError):
            logging.exception('Unable to read background metrics')
            self.awaiting_comparison=False
            if self.quality.pending:
                self.publish_quality(view_quality.Report(failed=True))
        print('quality finished',code,self.info.get('quality_psnr'),round(clock()-self.started,3),flush=True)
        return True

    def poll(self):
        if self.viewer is not None or self.info.get('offline_state')=='failed':return False
        cached = self.cached
        self.cached = False
        if self.proc is None and not cached:
            return False
        code = 0 if cached else self.proc.poll()
        # Publish only when PLY, trajectory, sparse model and (for a pickup)
        # lineage have all been closed and atomically announced. Scoring does
        # not determine registration or eligibility to keep the new model.
        published=not cached and (self.output/'published.json').is_file()
        if code is None and not published:return False
        if code is not None:
            handoff.detach(self.proc)
            self.proc=None
        try:
            load_start=clock()
            if code and not published:
                if worker_oom(self.output.parent/'worker.log'):
                    self.memory_failure()
                    return False
                if (self.output/'rejected.json').is_file():
                    rejection=json.loads((self.output/'rejected.json').read_text())
                    if rejection.get('code')=='CUDA_OOM':
                        self.memory_failure()
                        return False
                    self.update('failed',rejection['reason'],offline_sfm_failed=rejection.get('code')=='SFM_FAILED')
                    return False
                raise RuntimeError(f'Offline pass exited with {code}, see {self.output.parent}/worker.log')
            self.update('loading','正在载入离线模型')
            from viewer import Renderer
            run = json.loads((self.output/'run.json').read_text())
            backend = run.get('backend','instantgs')
            self.info.update(offline_backend=backend,pgsr=run.get('pgsr'),zipdepth=run.get('zipdepth'))
            planes=backend=='instantpgsr' and self.planes_enabled
            if planes and handoff.pending(self.proc):
                from instantmap.instantpgsr.view_worker import ArchiveRenderer
                self.viewer=ArchiveRenderer.adopt(self.output, 0, self.proc)
                try:
                    self.viewer.warmup()
                    meta=self.viewer.info()
                    self.resident=True
                except Exception:
                    logging.exception('Resident preview failed. Reopening published archive')
                    self.viewer.close()
                    self.viewer=None
            else:
                handoff.detach(self.proc)
            if not self.resident:
                if planes and self.preparing:
                    self.viewer,self.preparing=self.preparing,None
                else:
                    self.drop_preload()
                    self.viewer=Renderer.from_run(self.output, planes=planes)
                self.viewer.warmup()
                meta=self.viewer.info()
            self.info.update(offline_handoff='resident' if self.resident else 'archive',
                             offline_prep_s=run.get('prep_s'))
            if (not meta['ready'] or meta['cameras'] != run['registered']
                    or run['received'] != self.info['offline_inputs']):
                raise ValueError('Incomplete offline model')
            self.frame_ids=meta['frame_ids']
            self.covered=recapture.covered_intervals(self.frame_ids,meta.get('centers'),meta.get('directions'))
            self.read_quality(run, running=code is None, cached=cached)
            self.info.update(offline_load_s=round(clock()-load_start,4),
                             offline_export_s=run.get('export_s'),
                             geometry_constraints=run.get('geometry_constraints',[]))
            if self.stop_time:
                self.info['stop_to_view_s']=round(clock()-self.stop_time,4)
                self.info['stop_to_worker_s']=round(self.started-self.stop_time,4)
            self.round = run.get('resume_round',0)
            if self.round and not (self.output/'lineage.json').is_file():
                raise ValueError('Uncommitted continuation')
            seconds = run.get('checked_s',run['total_s']) if cached else clock()-self.started
            if cached and (self.output/'wall_time.json').is_file():
                timing=json.loads((self.output/'wall_time.json').read_text())
                seconds=timing['seconds']
                if timing.get('to_view'):
                    self.info.update(stop_to_view_s=timing['to_view'], stop_to_worker_s=timing.get('to_worker'),
                                     offline_load_s=timing.get('load'), offline_startup_s=timing.get('startup'),
                                     offline_handoff=timing.get('handoff','archive'))
            if not cached:
                self.info['offline_startup_s']=round(max(0.,seconds-run['total_s']-
                    (run.get('export_s') or 0.)-self.info['offline_load_s']),4)
            print('offline handoff',self.info.get('stop_to_worker_s'),self.info.get('stop_to_view_s'),self.info.get('offline_load_s'),flush=True)
            self.update('ready', '离线重建已完成', offline_cameras=meta['cameras'],
                        offline_s=seconds, offline_sfm_s=run.get('sfm_s'),
                        offline_gs_s=run.get('gs_s'),offline_points=run.get('points'),
                        offline_stages=run.get('sfm_stages_s'),offline_reproj=run.get('reproj_px'))
            return True
        except Exception as exc:
            logging.exception('Could not load offline pass')
            if self.viewer is not None:
                self.viewer.close()
                self.viewer = None
            if cuda_oom(exc):
                self.memory_failure('加载离线模型时显存不足。原图和模型已保留，请释放显存后重试。', reload=True)
            else:
                self.update('failed', '离线重建失败，请检查服务日志')
            return False

    def prepare_rerun(self, options):
        if self.standby and self.standby.phone_refit['backend'] != options['backend']:
            rebuild_dispatch.discard(self.standby)
            self.standby = None
        if self.standby is None:
            self.standby=rebuild_dispatch.standby(self.output.parent, options)
        elif getattr(self.standby,'offline_process',None) is not None:
            proc=self.standby.offline_process
            if proc.poll() is not None:
                rebuild_dispatch.discard(self.standby)

    def close(self):
        rebuild_dispatch.discard(self.standby)
        self.drop_preload()
        if self.proc is not None:
            handoff.detach(self.proc)
            if not self.resident and self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait()
            self.proc = None
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
