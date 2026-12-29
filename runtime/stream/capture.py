"""Ordered sources. Timestamps remain in the source clock until admission."""
from instantmap.sfm.online import Frame as Input
from pathlib import Path
from time import perf_counter as clock, sleep
import json
import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
CLIPS=('sample-a','sample-b')

def jpg(data):
    return cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)

def replay(scene,fps,send,stop,pace=True,limit=0):
    if scene not in CLIPS:raise ValueError('unknown sample')
    root=HERE.parent/'runs'/scene
    cap=None
    if fps==5:
        info=json.loads((root/'frames.json').read_text())
        order=[int(x[0]) for x in info['frames']]
        rate=float(info['fps'])
    else:
        if fps not in (15,30):raise ValueError('unsupported video rate')
        cap=cv2.VideoCapture(str(HERE/'samples'/(scene+'.mp4')),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,3])
        if not cap.isOpened():raise ValueError('MP4 unavailable')
        order=range(0,int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),30//fps)
        rate=cap.get(cv2.CAP_PROP_FPS)
    try:
        start=clock()
        prev=-1
        for i,n in enumerate(order):
            if limit and i>=limit:break
            due=start+(n-order[0])/rate if pace else clock()
            if stop.wait(max(0.,due-clock())):break
            name=f'{n:06}.jpg'
            a=clock()
            if cap is None:
                data=(root/'images'/name).read_bytes()
                b=clock()
                image=jpg(data)
            else:
                b=a
                for _ in range(n-prev):
                    if not cap.grab():raise RuntimeError(f'No source frame {n}')
                ok,image=cap.retrieve()
                if not ok:raise RuntimeError(f'Video decode failed {n}')
                if image.shape[:2]!=(720,1280):
                    image=cv2.resize(image,(1280,720),interpolation=cv2.INTER_AREA)
            if image is None:raise ValueError(name)
            if not send(Input(n,name,image,due,(b-a)*1000,(clock()-b)*1000)):break
            prev=n
    finally:
        if cap:cap.release()

