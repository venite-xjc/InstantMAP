"""Cooperative GS scheduling. Unit-testable without torch or CUDA."""
from collections import deque
from time import perf_counter

class Cadence:
    def __init__(self,holdout,now=perf_counter):
        self.now=now
        self.holdout=holdout
        self.last_new=self.last_insert=self.last_step=None
        self.since=self.last_start=None
        self.next_idle=0.
        self.cut=0
        self.new_seeds=0
        self.count=0
        self.shared_until=0.
        self.idle_steps=0
        self.busy=deque()
        self.refresh_ema=0.
        self.total_ms=0.

    def ids(self,reg):
        return [i for i in reg if i%8] if self.holdout else list(reg)

    def should_insert(self,n,views):
        # A batch of four is the minimum for the existing KNN initializer.
        # When overlap is extremely high wait a few views for useful seeds.
        return n>=32 or (views>=1 and n>=8) or (views>=2 and n>=4)

    def publish(self,n,added):
        t=self.now()
        if self.since is None:self.since=t
        if n>self.count:
            self.last_new=t
            self.count=n
        if added:
            self.last_insert=t
            self.new_seeds+=added

    @property
    def congested(self):
        return self.now()<self.shared_until

    def observe_slice(self,ms):
        if ms>21:self.shared_until=self.now()+1.2

    def idle_ready(self):
        return self.last_new is not None and self.now()>=self.next_idle

    def trained(self,ms,steps,idle):
        if steps<=0:return
        t=self.now()
        self.last_step=t
        self.observe_slice(ms)
        self.busy.append((t,ms))
        self.total_ms+=ms
        self.expire(t)
        if idle:
            self.idle_steps+=steps
            # Do not burn a full GPU on a frozen camera or dead uplink.
            age=t-self.last_new
            self.next_idle=t+(.001 if age<.80 else .015 if age<2 else .10 if age<8 else .30)

    def expire(self,t):
        while self.busy and self.busy[0][0]<t-1:self.busy.popleft()

    def status(self,refreshes,pending):
        t=self.now()
        self.expire(t)
        age=lambda stamp:None if stamp is None else max(0.,t-stamp)
        return dict(gs_heldout=self.holdout,gs_idle_steps=self.idle_steps,
                    gs_map_age_s=age(self.last_new),gs_insert_age_s=age(self.last_insert),
                    gs_refresh_count=len(refreshes),gs_refreshing=pending,
                    gs_refresh_ms=refreshes[-1]['wall_s']*1000 if refreshes else None,
                    gs_training=self.last_step is not None and t-self.last_step<.5,
                    gs_train_ms=sum(v for _,v in self.busy))
