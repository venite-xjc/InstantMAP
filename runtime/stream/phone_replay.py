"""Replay a saved phone capture with the installed InstantMAP tracker."""
from argparse import ArgumentParser
import csv
import gc
import json
import os
from pathlib import Path
from time import perf_counter as clock, sleep
import numpy as np


def timeline(root, all_inputs=False):
    """Default to the same queue admission as the live tracker."""
    with (root/'input.jsonl').open() as fp:
        entries=[json.loads(line) for line in fp if line.strip()]
    elapsed=-1
    for i,r in enumerate(entries):
        if (r.get('source_frame')!=i or r.get('name')!=f'{i:08}.jpg' or
                type(r.get('elapsed_ns')) is not int or r['elapsed_ns']<elapsed):
            raise ValueError(f'Invalid frame order or name at input {i}')
        elapsed=r['elapsed_ns']
    if not entries:raise ValueError('No JPEG inputs were saved')
    if (root/'failure.json').is_file() and not all_inputs:
        raise ValueError('Incomplete capture. Pass --all to replay the saved image prefix')
    if not all_inputs:
        with (root/'inputs.csv').open(newline='') as fp:
            admission=list(csv.DictReader(fp))
        if len(entries)!=len(admission) or any(r['name']!=a['name'] for r,a in zip(entries,admission)):
            raise ValueError('Incomplete CSV join. Use --all to replay the raw JPEG log')
        entries=[r for r,a in zip(entries,admission) if a['dropped']=='0']
    return entries


def read(root,record):
    p=root/'images'/record['name']
    if p.is_symlink():raise ValueError('Unexpected JPEG symlink')
    data=p.read_bytes()
    if len(data)!=record['size'] or not data.startswith(b'\xff\xd8'):
        raise ValueError('Incorrect JPEG '+p.name)
    return data


def run(args,entries):
    from instantmap import __version__
    from instantmap.sfm.online import Tracker
    from capture import Input, jpg
    import cv2

    os.environ.setdefault('INSTANTMAP_STATE', str(args.capture.resolve().parent.parent))
    from recording import clean, dump, poses, write_table
    out=args.out
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    cv2.setNumThreads(2)
    cv2.setRNGSeed(1)
    # Only frames admitted for mapping consume a permanent GPU slot.
    cap=0
    last=None
    for r in entries:
        stamp=r['elapsed_ns']
        if last is None or stamp-last>=175000000:
            cap+=1
            last=stamp
    cap=min(2048,max(16,cap+4))
    raw=np.empty((cap,720,1280,3),np.uint8)
    t=Tracker(1280,720,15,raw,lambda snapshot:None,cap,borrow_snapshot=True)
    try:
        t.warm()
        gc.collect()
        gc.set_threshold(8000,50,1000)
        start=clock()
        first=entries[0]['elapsed_ns']
        decode_errors=[]
        for row in entries:
            target=start+(row['elapsed_ns']-first)/1.e9
            if not args.fast:sleep(max(0.,target-clock()))
            a=clock()
            payload=read(args.capture,row)
            b=clock()
            image=jpg(payload)
            c=clock()
            if image is None or image.shape!=(720,1280,3):
                decode_errors.append(row['source_frame'])
                continue
            f=Input(row['source_frame'],row['name'],image,target,1000*(b-a),1000*(c-b))
            r=t.push(f,phone=True)
            if args.fast:
                # Synthetic timing is used only to preserve timestamp-based
                # admission. Never report an artificial latency or queue delay.
                for k in ('latency_ms','queue_ms','first_pose_ms'):r.pop(k,None)
                if t.s.bg and t.s.bg.pending:t.s.bg._task.result()
            if len(t.maps)>=cap:break
        final=clock()
        t.finish()
        finish_ms=(clock()-final)*1000
        if args.fast:
            for r in t.rows:
                for k in ('latency_ms','queue_ms','first_pose_ms'):r.pop(k,None)
        for key,arrays in poses(t).items():
            np.savez_compressed(out/(key+'.npz'),**arrays)
        write_table(out/'frames.csv',t.rows)
        changes=getattr(t.s,'corrections',[])
        (out/'corrections.json').write_text(dump(changes))
        (out/'background.json').write_text(dump(t.s.bg.events if t.s.bg else []))
        lat=[r['sfm_ms'] for r in t.rows]
        stats=dict(version=__version__,source=args.capture.name,selected=len(entries),
                   processed=len(t.rows),decode_errors=decode_errors,registered=t.registered,
                   mapping=len(t.maps),mapped=len(t.s.reg),all_inputs=args.all,
                   fast=args.fast,sfm_mean_ms=float(np.mean(lat)) if lat else None,
                   sfm_p95_ms=float(np.percentile(lat,95)) if lat else None,
                   finish_ms=finish_ms,corrections=len(changes))
        (out/'run.json').write_text(json.dumps(clean(stats),indent=2))
        print(dump(stats))
        if len(t.rows)+len(decode_errors)!=len(entries):
            raise SystemExit('Replay reached the 2048-camera live session bound')
    finally:t.s.close()


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('capture',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--check',action='store_true',help='check all JPEG names, timestamps and lengths without a GPU')
    p.add_argument('--fast',action='store_true',help='skip input sleeps, wait for background BA after each push')
    p.add_argument('--all',action='store_true',help='include JPEGs dropped before tracking')
    p.add_argument('--limit',type=int,default=0)
    args=p.parse_args()
    if args.limit<0:p.error('limit must be non-negative')
    os.umask(0o077)
    entries=timeline(args.capture,args.all or args.check)
    if args.limit:entries=entries[:args.limit]
    if args.check:
        print('JPEGs',len(entries),'bytes',sum(len(read(args.capture,r)) for r in entries))
        return
    if args.out is None:p.error('--out must be a new directory')
    if not entries:p.error('No admitted JPEG inputs. Try --all')
    run(args,entries)


if __name__=='__main__':
    main()
