"""Bounded error replay for a growing stream. Only training UIDs are admitted."""
import numpy as np

class Replay:
    def __init__(self, rng):
        self.rng=rng
        self.order=[]
        self.cursor=0
        self.loss={}
        self.best={}
        self.hard=()
        self.probed=0
        self.replayed=0
        self.next_probe=96
        self.offset=0
        self.pending=[]
        self.finishing=False

    def observe(self, keys, errors):
        self.probed+=len(keys)
        for key,err in zip(keys,errors):
            e=float(err)
            if not np.isfinite(e):continue
            self.loss[key]=e
            self.best[key]=min(self.best.get(key,e),e)
        # Absolute difficulty and regression relative to the camera's best fit.
        score=lambda i: self.loss[i] + 1.6*(self.loss[i]-self.best[i])
        self.hard=tuple(sorted(self.loss,key=score,reverse=True)[:max(3,len(self.loss)//5)])

    def probes(self, train, count):
        # Walk all historical training IDs, including cameras awaiting a first score.
        keys=[train[(self.offset+j)%len(train)] for j in range(min(count,len(train)))]
        self.offset=(self.offset+len(keys))%len(train)
        return keys

    def batches(self, train, count, iteration, idle):
        # One guaranteed cycling slot. Index the cycle by steps actually submitted,
        # including when a deadline shortens the planned chunk.
        n=len(train)
        if not self.order or self.cursor>=len(self.order):
            self.order=self.rng.permutation(train).tolist()
            self.cursor=0
        m=len(self.order)
        near=self.rng.integers(min(8,n),size=count)
        random=self.rng.integers(n,size=count)
        picks=self.rng.integers(max(1,len(self.hard)),size=count)
        pairs=[]
        self.pending=[]
        for k in range(count):
            step=iteration+k
            b=self.order[(self.cursor+k)%m]
            hard=False
            if not (idle or self.finishing) and k==0:
                a=train[-1]
            elif self.hard and step%(10 if self.finishing else 4)==2:
                a=self.hard[picks[k]]
                hard=a!=b
            elif not self.finishing and (step%4==1 or step%4==3):
                a=train[-1-near[k]]
            else:
                a=train[random[k]]
            if a==b:b=self.order[(self.cursor+k+1)%m]
            self.pending.append(hard)
            pairs.append((a,b))
        return pairs

    def submitted(self,k):
        self.cursor+=1
        self.replayed+=int(self.pending[k])

