"""Private loopback service. Mac relay handles TLS and forwards WebSockets."""
import asyncio, contextlib, json, base64, secrets, logging, os, ipaddress, subprocess
from urllib.parse import urlsplit
from time import monotonic,perf_counter_ns,time_ns
from queue import Full
import cv2,numpy as np
from fastapi import FastAPI,WebSocket,WebSocketDisconnect,Request,HTTPException
from fastapi.responses import FileResponse,HTMLResponse
from instantmap.system.frontend import asset as frontend_asset
from .bridge import PhoneListener
from .phone_preview import PhonePreview, request as preview_request
from .jobs import Jobs
import uvicorn
from control import Controller,Phone,valid,HERE
from recording import CaptureError
from runtime.stream import phone_refit
import view_quality

hub=Controller()
listener=None
mobile_request=mobile_check=0
mobile_ack=asyncio.Event()
qr_ticket=None
qr_language='zh'

async def watch_local():
    global mobile
    while True:
        await asyncio.sleep(2)
        try:
            mobile=await listener.refresh()
        except (OSError,ValueError,RuntimeError,subprocess.SubprocessError):
            continue  # Keep the old listener during a network transition.

@contextlib.asynccontextmanager
async def life(app):
    global listener,mobile
    watcher=None
    if not options.no_phone and not options.mobile_url:
        listener=PhoneListener(options)
        mobile=await listener.refresh()
        if not options.phone_ip:watcher=asyncio.create_task(watch_local())
    hub.start(refit_options=jobs.phone_refit)
    jobs.prime()
    print(f"InstantMAP  {desktop}/  •  GPU {jobs.gpu}",flush=True)
    if options.open:
        import webbrowser
        asyncio.get_running_loop().call_later(.5,webbrowser.open,desktop+'/')
    try:yield
    finally:
        if watcher:
            watcher.cancel()
            await asyncio.gather(watcher,return_exceptions=True)
        if listener:listener.server.close()
        await jobs.close()
        hub.close()
app=FastAPI(lifespan=life,docs_url=None,redoc_url=None,openapi_url=None)
phone_token=None
expires=0
bound=None
pickup=None
active=None
# Only the device authenticated for this scene may see its references. A new
# QR invalidates the old device, even if its socket is still closing.
paired_run=None
session_reuse=False
new_offer=None

def paired():
    return session_reuse and phone_token is not None and monotonic()<expires

def linked():
    return active is not None and paired()

def finish_capture(reason):
    """Stop acquisition only. The pairing can span many capture / solve rounds."""
    global bound,pickup
    if not bound:return
    saved=bound.archive.saved if bound.archive else 0
    bound.end(reason)
    bound=pickup=None
    if active:
        active.finish_notice=dict(type='stopped',saved_images=saved,reason=reason)
        active.last_offer=None


def revoke():
    global phone_token,bound,expires,pickup,paired_run,active,session_reuse,new_offer
    global qr_ticket
    qr_ticket=None
    new_offer=None
    if bound:bound.end('revoked')
    phone_token=bound=active=paired_run=None
    session_reuse=False
    pickup=None
    expires=0

def reset_live(msg):
    """Clear the live selection, preserving saved captures and the authenticated phone."""
    global paired_run,pickup,new_offer
    from postcapture import forget_selection
    if msg.get('run_id')!=hub.rev:raise ValueError('Scene changed')
    if bound:finish_capture('reset')
    hub.change(None)
    forget_selection()
    if paired():
        paired_run=pickup=None
        new_offer=secrets.token_urlsafe(12)
        if active:
            active.last_offer=None
            active.finish_notice=dict(type='offer',mode='new',offer_id=new_offer)
    else:revoke()
    return dict(type='reset',run_id=hub.rev,paired=paired())


def verify_target(task, rid, generation):
    if (not task or task is not hub.current or task.i!=rid or task.stop.is_set()
            or task.offline is None or task.offline.round!=generation or task.selection!='offline'
            or not task.metrics.get('can_resume') or task.extra.phone or task.extra.pending or task.extra.rerun_options):
        raise ValueError('Current model changed')

async def target_for(rid,generation,frame=None):
    from supplement import reference
    task=hub.current
    verify_target(task,rid,generation)
    ids=task.metrics['frame_ids']
    if frame is None:frame=max(ids)
    if type(frame) is not int or frame not in ids:raise ValueError('Missing reference')
    mono,thumb,limit=await asyncio.to_thread(reference,task.offline.output,frame)
    verify_target(task,rid,generation)
    if jobs.busy or jobs.active_capture() or bound:raise ValueError('GPU in use')
    return dict(rid=rid,generation=generation,frame=frame,mono=mono,thumb=thumb,
                limit=limit,used=False,offer_id=secrets.token_urlsafe(12))

async def pair(msg):
    global pickup,paired_run,qr_ticket,qr_language
    if not mobile or jobs.busy or jobs.active_capture() or bound:raise ValueError('Phone unavailable')
    target=None
    task=hub.current
    if task and task.extra and (task.extra.phone or task.extra.pending):
        raise ValueError('Continuation in progress')
    owner=phone_token
    if msg.get('mode')=='resume':
        target=await target_for(msg.get('run_id'),msg.get('round'),msg.get('frame'))
        if owner!=phone_token:raise ValueError('Device changed')
        if msg.get('reuse') is True:
            if not paired() or paired_run!=target['rid']:raise ValueError('No paired device')
            pickup=target
            return dict(type='pair',mode='resume',reused=True,reference_frame=target['frame'])
    revoke()
    pickup=target
    if target:paired_run=target['rid']
    qr_ticket=secrets.token_urlsafe(16)
    qr_language='en' if msg.get('lang')=='en' else 'zh'
    return refresh_qr(qr_ticket)

def refresh_qr(ticket):
    global phone_token,expires
    if not qr_ticket or qr_ticket!=ticket or active or bound or not mobile:
        raise ValueError('No pending pairing')
    phone_token=secrets.token_urlsafe(24)
    expires=monotonic()+300
    url=mobile+'/phone.html#token='+phone_token+'&lang='+qr_language
    if pickup:url+='&mode=resume'
    mat=cv2.QRCodeEncoder_create().encode(url)
    mat=np.pad(mat,4,constant_values=255)
    image=cv2.resize(mat,None,fx=7,fy=7,interpolation=cv2.INTER_NEAREST)
    qr='data:image/png;base64,'+base64.b64encode(cv2.imencode('.png',image)[1]).decode()
    return dict(type='pair',url=url,qr=qr,ticket=qr_ticket,expires_in=300,mode='resume' if pickup else 'new')

def pickup_info(preview=False):
    if not pickup:return dict(mode="new",offer_id=new_offer) if preview and new_offer else {}
    info=dict(mode='resume',reference_frame=pickup['frame'],resume_count=bound.incoming if bound else 0,
              resume_inliers=bound.inliers if bound else 0)
    if preview:info.update(reference_jpeg=pickup['thumb'],offer_id=pickup['offer_id'],
                           round=pickup['generation'])
    if bound and hub.current:
        info.update(pickup_tracking=bound.tracking)
        for key in ('pickup_registered','pickup_steps'):
            if hub.current.metrics.get('pickup_id')==bound.archive.id:
                info[key]=hub.current.metrics.get(key,0)
    return info

def suggestions(task):
    """Share only references the current paired phone can actually request."""
    guide=task.metrics.get('guidance') or {}
    if task.selection!='offline' or guide.get('state')!='weak':
        return []
    return [{k:t[k] for k in ('frame','reason','direction') if k in t}
            for t in guide['items'] if t.get('frame') in task.metrics.get('frame_ids',())]

async def choose_suggestion(ws,obj):
    global pickup
    old=pickup
    task=hub.current
    if not (ws.reusable and ws is active and not bound and old and not old['used']
            and old['offer_id']==obj.get('offer_id') and task and paired_run==task.i):
        return
    frame=obj.get('frame')
    if type(frame) is not int or not any(s['frame']==frame for s in suggestions(task)):
        return
    try:
        proposed=await target_for(old['rid'],old['generation'],frame)
    except (OSError,ValueError,RuntimeError,KeyError):
        return
    # A desktop selection, reset or new capture supersedes an in-flight read.
    if ws is active and old is pickup and linked() and not bound:
        pickup=proposed

async def offer_next(ws):
    """Called by the socket owner, so references cannot interleave with frame ACKs."""
    global pickup
    if not ws.reusable or paired_run is None or bound:return
    task=hub.current
    if not task or task.i!=paired_run:
        revoke()
        return
    info=task.metrics
    state='processing'
    if info.get('offline_memory_error') or info.get('resume_memory_error'):
        state='memory_error'
    elif info.get('offline_sfm_failed'):
        state='sfm_failed'
    elif info.get('state')=='error' or info.get('offline_state') in ('failed','skipped'):
        state='failed'
    elif jobs.busy:
        state='busy'
    elif info.get('offline_state')=='ready' and not jobs.active_capture():
        if task.selection!='offline':state='latest'
        elif not info.get('can_resume'):state='limit'
        elif task.offline and info.get('resume_round')==task.offline.round:
            if not pickup or pickup['generation']!=task.offline.round:
                old=pickup
                try:
                    proposed=await target_for(paired_run,task.offline.round)
                except (OSError,ValueError,RuntimeError,KeyError):
                    state='reference_error'
                else:
                    if ws is not active or old is not pickup or not linked() or bound:return
                    pickup=proposed
            if pickup and pickup['generation']==task.offline.round and not pickup['used']:
                if ws.last_offer!=pickup['offer_id']:
                    ws.last_offer=pickup['offer_id']
                    await ws.send_json(dict(type='offer',**pickup_info(True)))
                # A background scan can finish after the initial offer. Never
                # replace the reference or reset the camera merely to update it.
                targets=suggestions(task)
                key=(pickup['offer_id'],targets,info.get('resume_sfm_failed',False))
                if key!=ws.last_suggestions:
                    ws.last_suggestions=key
                    await ws.send_json(dict(type='suggestions',offer_id=key[0],items=targets,
                                            sfm_failed=key[2]))
                return
    if ws.last_offer!=state:
        ws.last_offer=state
        ws.last_suggestions=None
        await ws.send_json(dict(type='waiting',status=state))


async def login(ws,view):
    global active,expires,phone_token,session_reuse,qr_ticket
    origin=desktop if view else mobile
    if not origin or ws.headers.get('origin')!=origin or ws.headers.get('host')!=desktop[7:]:
        await ws.close(code=1008)
        return None
    await ws.accept()
    try:
        raw=await asyncio.wait_for(ws.receive_text(),6)
        if len(raw)>512:raise ValueError()
        data=json.loads(raw)
        token=data.get('token')
        key=viewer_key if view else phone_token
        if data.get('type')!='auth' or not key or not token or not secrets.compare_digest(token,key):
            raise ValueError()
        if not view:
            if origin!=mobile or monotonic()>=expires:raise ValueError()
            if paired_run is not None and (not hub.current or hub.current.i!=paired_run):
                raise ValueError()
            if bound and inactive():finish_capture('disconnected')
            expires=monotonic()+8*3600
            active=ws
            qr_ticket=None
            session_reuse=ws.reusable=data.get('sessionReuse') is True
            ws.finish_notice=None
            ws.last_suggestions=None
            ws.last_offer=pickup['offer_id'] if pickup else None
            phone_token=token=secrets.token_urlsafe(32)
            await ws.send_json(dict(type='ready',resume=token,sessionReuse=ws.reusable,
                                    waiting=paired_run is not None and not pickup and not bound,
                                    **pickup_info(True)))
        else:
            ws.path_delta=data.get('pathDelta') is True
            await ws.send_json(dict(type='ready'))
        return token
    except (KeyError,ValueError,TypeError,AttributeError,asyncio.TimeoutError):
        await ws.send_json(dict(type='error',message='身份凭据已失效，请重新配对'))
        await ws.close(code=4401)
        return None

def pack_path(data,previous):
    # WebSockets are ordered. Publish a complete keyframe after reconnect
    # or scene change and only the changed suffix on local BA updates.
    # Raw trajectory files, corrections and render cameras remain float64.
    if data.get('state')!='live' or 'centers' not in data:return None
    centers,ids=data['centers'],data['frame_ids']
    keep=0
    if previous and previous[0]==data['run_id']:
        _,old,keys=previous
        for a,b,x,y in zip(old,centers,keys,ids):
            if x!=y or a!=b:break
            keep+=1
    if keep:
        data['path_keep']=keep
        data['frame_ids']=ids[keep:]
        data['centers']=centers[keep:]
    if len(data['centers'])>=96:
        pts=np.asarray(data.pop('centers'),dtype='<f4')
        data['path_f32']=base64.b64encode(pts.tobytes()).decode('ascii')
    return (data['run_id'],centers,ids)

async def updates(ws,lock):
    last=previous=None
    while True:
        data=hub.stats()
        data['view_quality']=True
        data['can_exclude']=view_quality.can_edit(hub.current,data,bound)
        data['phone_refit']=jobs.phone_refit
        final=data.get('variant') in ('previous','offline')
        data['backend']=data.get('offline_backend','instantgs') if final else 'instantgs'
        if data['backend']!='instantpgsr':
            data.pop('pgsr',None)
            data.pop('zipdepth',None)
        data.update(mobile=mobile,mobile_managed=bool(mobile),mobile_check=mobile_check,
                    phone_connected=bool(linked()),phone_paired=bool(paired()),
                    phone_reusable=bool(paired() and paired_run==data['run_id']),
                    phone_reference=pickup['frame'] if linked() and pickup else None)
        key=(data['run_id'],data.get('revision'),data.get('variant'),data.get('resume_round'),data.get('pickup_id'))
        if last and (key[0]!=last[0] or key[2:]!=last[2:]):previous=None
        if key==last:
            data.pop('centers',None)
            data.pop('frame_ids',None)
            data.pop('trend',None)
        elif getattr(ws,'path_delta',False):
            previous=pack_path(data,previous)
        last=key
        async with lock:await ws.send_json(data)
        # Send state transitions promptly without repeating an unchanged
        # archived camera table. Live tracking stays at five updates/second.
        if data.get('state')=='live':
            await asyncio.sleep(.20 if data.get('ready') else .08)
        else:await asyncio.sleep(.1 if data.get('state')=='loading' or data.get('offline_state') in ('ready','loading','running') else .5)

@app.websocket('/ws/view')
async def view(ws:WebSocket):
    global paired_run,pickup
    status=None
    lock=asyncio.Lock()
    try:
        if not await login(ws,True):return
        status=asyncio.create_task(updates(ws,lock))
        while True:
            raw=await ws.receive_text()
            if len(raw)>65536:break
            uid=None
            try:
                msg=json.loads(raw)
                if not isinstance(msg,dict):raise ValueError()
                op=msg.pop('type','')
                uid=msg.pop('id',None)
                if op=='render':
                    # The first view of an archived PGSR model can cold-start CUDA.
                    data,meta=await asyncio.wait_for(asyncio.wrap_future(hub.render(msg)),55.)
                    async with lock:
                        if 'pivot' in meta:
                            await ws.send_json(dict(type='focus',id=uid,value=meta['pivot']))
                        else:
                            await ws.send_json(dict(type='meta',id=uid,**meta))
                            await ws.send_bytes(data)
                elif op in ('view_quality','exclude_views'):
                    remove=op=='exclude_views'
                    settings=None
                    if remove and msg.get('variant')=='offline':
                        if bound or jobs.busy or jobs.active_capture():raise ValueError('GPU in use')
                        settings=phone_refit.validate(jobs.phone_refit,jobs.pgsr)
                    result=view_quality.request(hub.current,msg,bound,remove=remove,settings=settings)
                    async with lock:await ws.send_json(dict(type=op,id=uid,**result))
                elif op=='phone_refit':
                    from recording import write
                    settings=phone_refit.validate(msg,jobs.pgsr)
                    write(jobs.refit_path,json.dumps(settings).encode())
                    jobs.phone_refit=settings
                    task=hub.current
                    if task:
                        task.refit_options=settings
                    if bound and not bound.finish.is_set():
                        bound.phone_refit=settings
                    async with lock:
                        await ws.send_json(dict(type=op,id=uid,phone_refit=settings))
                elif op=='retry_offline':
                    if jobs.busy or jobs.active_capture():
                        raise ValueError('GPU in use')
                    if bound and bound.finish.is_set():
                        finish_capture('ended')
                    if bound:raise ValueError('Camera is busy')
                    settings=phone_refit.validate(msg,jobs.pgsr)
                    rid=hub.retry_offline(msg,settings)
                    if paired_run==msg['run_id']:
                        paired_run=rid
                        pickup=None
                    async with lock:
                        await ws.send_json(dict(type=op,id=uid,run_id=rid,round=msg['round']))
                elif op=='rerun':
                    task=hub.current
                    if (bound or jobs.busy or jobs.active_capture() or not task or task.stop.is_set()
                            or not task.offline or not task.extra or not task.metrics.get('can_rerun')
                            or type(msg.get('run_id')) is not int or msg['run_id']!=task.i
                            or type(msg.get('round')) is not int or msg['round']!=task.offline.round
                            or task.metrics.get('resume_round')!=task.offline.round):
                        raise ValueError('Capture or version changed')
                    settings=phone_refit.validate(msg,jobs.pgsr)
                    task.extra.request_rerun(settings)
                    async with lock:
                        await ws.send_json(dict(type=op,id=uid,run_id=task.i,round=msg['round']))
                elif op=='reset':
                    reply=reset_live(msg)
                    async with lock:await ws.send_json(dict(reply,id=uid))
                elif op=='variant':
                    hub.select_variant(msg['run_id'],msg['variant'])
                elif op=='finish':
                    if paired():finish_capture('desktop_stop')
                    else:
                        if bound:bound.end('desktop_stop')
                        revoke()
                elif op=='unpair':
                    if not bound:revoke()
                elif op=='pair':
                    result=await pair(msg)
                    async with lock:await ws.send_json(dict(result,id=uid))
                elif op=='refresh_qr':
                    result=refresh_qr(msg.get('ticket'))
                    async with lock:await ws.send_json(dict(result,id=uid))
                elif op=='refresh_mobile':
                    result=await refresh_mobile()
                    async with lock:await ws.send_json(dict(result,id=uid))
                else:raise ValueError()
            except view_quality.TooFewViews as exc:
                message=('原场景至少保留 3 个已注册视角，补拍照片至少保留 3 张。'
                         if exc.code=='keep_three_each' else '请至少保留 3 个视角。')
                async with lock:
                    await ws.send_json(dict(type='error',id=uid,code=exc.code,message=message))
            except (RuntimeError,ValueError,TypeError,KeyError,Full,OSError,OverflowError,asyncio.TimeoutError,subprocess.SubprocessError):
                async with lock:
                    await ws.send_json(dict(type='error',id=uid,message='当前请求不可用，请稍后重试'))
    except (WebSocketDisconnect,RuntimeError,OSError):pass
    finally:
        if status:
            status.cancel()
            await asyncio.gather(status,return_exceptions=True)

def inactive():
    if pickup:
        return (not bound or bound.finish.is_set() or not hub.current or hub.current.stop.is_set()
                or not hub.current.extra or hub.current.extra.phone is not bound)
    return (bound is None or bound.finish.is_set() or hub.current is None or
            hub.current.phone is not bound or hub.current.stop.is_set() or
            hub.current.metrics['state']=='ready')


async def end_if_disconnected(incoming,deadline):
    # The phone allows 40 s to reconnect with its camera still open.
    await asyncio.sleep(45)
    if (active is None and bound is incoming and not incoming.finish.is_set() and
            incoming.disconnect_deadline==deadline):
        finish_capture('disconnected')


@app.websocket('/ws/phone')
async def phone(ws:WebSocket):
    global bound,active,paired_run
    def authorized(capture):
        return (ws is active and token==phone_token and monotonic()<expires
                and capture is bound and not inactive())

    preview=PhonePreview(hub,ws,authorized)
    try:
        metadata=requested=None
        token=await login(ws,False)
        if not token:return
        while True:
            if ws!=active or token!=phone_token or monotonic()>expires:
                await ws.send_json(dict(type='stop',message='本次配对已结束'))
                await ws.close(code=4403)
                return
            if bound and inactive():finish_capture(bound.reason or 'ended')
            if ws.finish_notice:
                notice,ws.finish_notice=ws.finish_notice,None
                metadata=requested=None
                await ws.send_json(notice)
            await offer_next(ws)
            if ws is not active:continue
            try:msg=await asyncio.wait_for(ws.receive(),.5 if ws.reusable and not bound else 2.)
            except asyncio.TimeoutError:continue
            if msg.get('type')=='websocket.disconnect':break
            if ws!=active or token!=phone_token or monotonic()>expires:
                await ws.send_json(dict(type='stop',message='本次配对已结束'))
                await ws.close(code=4403)
                return
            if bound is not None and bound.archive and bound.archive.error:
                raise CaptureError(bound.archive.error)
            if not msg:continue
            if msg.get('text'):
                if len(msg['text'])>512:raise ValueError()
                obj=json.loads(msg['text'])
                command=obj.get('type')
                if command=='suggestion':
                    await choose_suggestion(ws,obj)
                    continue
                if command=='frame_meta':
                    requested=preview_request(obj)
                    # Never serialize arbitrary phone messages or tokens.
                    metadata={k:v for k in ('capture_ms','media_s') if
                              type(v:=obj.get(k)) in (int,float) and 0<=v<=1.e16}
                    continue
                if command=='begin':
                    if inactive():
                        if ws.reusable and paired_run is None and new_offer!=obj.get('offer_id'):
                            await ws.send_json(dict(type='offer',mode='new',offer_id=new_offer))
                            continue
                        # A delayed begin from an earlier round cannot start a new run.
                        if ws.reusable and paired_run is not None and (
                            not pickup or pickup['used'] or obj.get('offer_id')!=pickup['offer_id']
                            or jobs.busy or jobs.active_capture() or not hub.current
                            or hub.current.selection!='offline' or not hub.current.metrics.get('can_resume')):
                            ws.last_offer=None
                            await ws.send_json(dict(type='waiting',status='processing'))
                            continue
                        if jobs.busy or jobs.active_capture():raise ValueError('GPU in use')
                        if pickup:
                            if pickup['used']:raise ValueError('Expired pairing')
                            task=hub.current
                            verify_target(task,pickup['rid'],pickup['generation'])
                            bound=task.extra.begin(pickup['frame'],pickup['mono'],pickup['limit'],task.offline.output)
                            bound.excluded=task.offline.excluded
                            bound.phone_refit=jobs.phone_refit
                            pickup['used']=True
                        else:
                            bound=Phone(record=True)
                            bound.phone_refit=jobs.phone_refit
                            hub.change('phone',15,bound)
                            paired_run=hub.current.i
                    incoming=bound
                    deadline=monotonic()+45
                    while not incoming.armed.is_set():
                        if bound is not incoming or active is not ws:break
                        if hub.current.stop.is_set() or monotonic()>=deadline:
                            await ws.send_json(dict(type='error',message='初始化未完成，请重新配对'))
                            return
                        await asyncio.sleep(.05)
                    if bound is not incoming or active is not ws:continue
                    if incoming.archive.error:raise CaptureError(incoming.archive.error)
                    await ws.send_json(dict(type='armed',preview='IMV1'))
                if command=='stop':
                    metadata=requested=None
                    if ws.reusable:
                        finish_capture('phone_stop')
                        continue
                    saved=bound.archive.saved if bound and bound.archive else 0
                    if bound:bound.end('phone_stop')
                    bound=None
                    if pickup:revoke()
                    await ws.send_json(dict(type='stopped',saved_images=saved,message='已结束本次采集'))
                    if not phone_token:
                        await ws.close(code=4403)
                        return
                continue
            observed_ns,utc_ns=perf_counter_ns(),time_ns()
            payload=msg.get('bytes',b'')
            if not valid(payload):
                await ws.send_json(dict(type='error',message='仅支持 1280 × 720 的横向 JPEG'))
                return
            if inactive():
                # The desktop may have stopped while this JPEG was in flight.
                if ws.reusable:
                    metadata=requested=None
                    continue
                raise ValueError('Send begin before frames')
            incoming=bound
            incoming.push(payload,observed_ns,utc_ns,metadata)
            metadata=None
            metrics=hub.current.metrics
            ack=dict(type='ack',received=bound.incoming,saved_images=bound.archive.saved,
                     dropped=metrics.get('dropped',0),tracking=metrics.get('tracking','init'),
                     registered=metrics.get('registered',0),**pickup_info())
            if (not pickup or metrics.get('pickup_id')==bound.archive.id):
                ack['hint']=(metrics.get('guidance') or {}).get('hint')
            if bound.incoming>=getattr(bound,'limit',4096):
                # A pickup commits only on an intentional stop. Stop after the
                # final admissible frame instead of rejecting the next JPEG.
                finish_capture('phone_stop')
                if ws.finish_notice:ws.finish_notice['reason']='frame_limit'
            await ws.send_json(ack)
            preview.update(incoming,requested)
            requested=None
    except CaptureError as exc:
        if bound:bound.end('storage_error')
        with contextlib.suppress(WebSocketDisconnect,RuntimeError,OSError):
            await ws.send_json(dict(type='error',message=str(exc)))
            await ws.close(code=1011)
    except (WebSocketDisconnect,RuntimeError,OSError,ValueError,TypeError,AttributeError):pass
    finally:
        if active is ws:
            active=None
            if bound is not None and not bound.finish.is_set():
                bound.disconnect_deadline=monotonic()+45
                asyncio.create_task(end_if_disconnected(bound,bound.disconnect_deadline))
        await preview.close()

@app.websocket('/ws/jobs')
async def offline(ws:WebSocket):
    try:
        if not await login(ws,True):return
        while True:
            raw=await ws.receive_text()
            if len(raw)>65536:break
            msg=json.loads(raw)
            if not isinstance(msg,dict):break
            uid=msg.get('id')
            try:
                value=await jobs.command(msg.get('type'),msg)
                if isinstance(value,bytes):
                    await ws.send_json(dict(type='binary',id=uid))
                    await ws.send_bytes(value)
                else:await ws.send_json(dict(type='job',id=uid,value=value))
            except Exception as exc:
                await ws.send_json(dict(type='error',id=uid,message=str(exc)[:360]))
    except (WebSocketDisconnect,RuntimeError,OSError,ValueError,TypeError):pass


async def refresh_mobile():
    global mobile,mobile_request,mobile_check
    if not mobile:raise ValueError('No phone listener')
    if listener:
        mobile=await listener.refresh()
        mobile_request=mobile_check=mobile_check+1
    else:
        # The Mac reads the request counter through the desktop SSH tunnel.
        # Simultaneous refreshes share one address check.
        mobile_request=mobile_check+1
        mobile_ack.clear()
        await asyncio.wait_for(mobile_ack.wait(),8)
    return dict(type='refresh_mobile',mobile=mobile,mobile_check=mobile_check)


@app.post('/relay')
async def relay_address(request:Request):
    global mobile,mobile_check
    h=request.headers
    if (not options.mobile_url or not mobile or not request.client or request.client.host!='127.0.0.1'
            or h.get('host')!=desktop[7:] or 'origin' in h or 'sec-fetch-site' in h
            or not secrets.compare_digest(h.get('x-instantmap-key','').encode(),viewer_key.encode())):
        raise HTTPException(403)
    try:
        # Accept a single IP. The operator controls the scheme, port and paths.
        ip=ipaddress.IPv4Address(h.get('x-instantmap-ip',''))
        port=urlsplit(options.mobile_url).port or 443
        check=int(h.get('x-instantmap-check',''))
        if (ip.is_unspecified or ip.is_multicast or ip.is_reserved or not mobile_check<=check<=mobile_request
                or int(h.get('x-instantmap-port',port))!=port):
            raise ValueError()
    except ValueError:
        raise HTTPException(400) from None
    mobile=f'https://{ip}'+(f':{port}' if port!=443 else '')
    mobile_check=check
    if check==mobile_request:mobile_ack.set()
    return dict(mobile=mobile,mobile_check=mobile_check)


@app.get('/health')
def health():
    return dict(status='ok',product='InstantMAP',mobile=mobile,relay=bool(options.mobile_url and mobile),
                mobile_request=mobile_request,mobile_check=mobile_check)


@app.get('/')
@app.get('/{asset}')
def file(request:Request,asset:str='index.html'):
    if request.headers.get('host')!=desktop[7:]:raise HTTPException(403)
    headers={'Cache-Control':'no-store','Referrer-Policy':'no-referrer',
             'X-Content-Type-Options':'nosniff','Cross-Origin-Resource-Policy':'same-origin',
             'Content-Security-Policy':"default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; "
             f"connect-src 'self' ws://{desktop[7:]}; frame-ancestors 'none'; base-uri 'none'; object-src 'none'"}
    path=frontend_asset(asset)
    if path is None:raise HTTPException(404)
    if asset=='index.html':
        return HTMLResponse(path.read_text(encoding='utf-8').replace('__KEY__',viewer_key),headers=headers)
    return FileResponse(path,headers=headers)


def serve(a):
    global desktop,mobile,viewer_key,jobs,options
    options=a
    desktop=f'http://127.0.0.1:{a.port}'
    mobile='' if a.no_phone else (a.mobile_url or '').rstrip('/')
    viewer_key=secrets.token_hex(32)
    jobs=Jobs(a,hub)
    from postcapture import OfflinePass
    OfflinePass.planes_enabled=bool(jobs.pgsr and jobs.pgsr.installed)
    uvicorn.run(app,host='127.0.0.1',port=a.port,access_log=False,ws_max_size=1250000,ws_max_queue=8,
        ws_per_message_deflate=False,ws_ping_timeout=45,log_level='warning')
