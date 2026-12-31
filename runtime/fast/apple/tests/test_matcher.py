"""Small independent reference implementation of matcher.cu, including ties."""
import unittest
import numpy as np
from runtime.fast.apple import Matcher, select
from runtime.fast.apple.build.selection import config, select_pairs


def root_reference(data):
    v=data.astype(np.float32)
    return np.sqrt(v*(1/np.maximum(1,v.sum(-1,keepdims=True)))).astype('f2')


def reference(x,y,ratio):
    """Direct FP32 dot and FP16 score round-trip. No Metal or packed top-2 code."""
    n=len(x)
    sim=(x.astype('f') @ y.astype('f').T).astype('f2').astype('f')
    columns=sorted(range(n),key=lambda i:(int(f'{i%32:05b}'[::-1],2),i))
    order=np.asarray(columns)
    idx=order[sim[:,order].argmax(axis=1)]
    rr=np.arange(n)
    first=sim[rr,idx].copy()
    sim[rr,idx]=-1
    second=sim.max(1)
    ok=(first>np.float32(.70)) & (1-first < np.float32(ratio)**np.float32(2)*(1-second))
    out=np.zeros(n,dtype=np.int32)
    packed=(first.astype('f2').view('u2').astype('i4')<<16)|rr.astype('i4')
    np.maximum.at(out,idx[ok],packed[ok])
    return out


class CheckMatcher(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m=Matcher()

    @classmethod
    def tearDownClass(cls):
        cls.m.close()

    def test_identical_duplicate_zero_collision(self):
        # The two identical sources compete, the higher source index wins.
        d=np.zeros((2,256,128),'u1')
        d[0,5,10]=d[0,100,10]=d[1,76,10]=255
        d[0,25,20]=d[1,26,20]=d[1,27,20]=80
        self.m.upload(d)
        a=self.m.match([[0,1]],256,.82)
        self.assertEqual(np.count_nonzero(a),1)
        self.assertEqual(a[0,76],(0x3c00<<16)|100)

    def test_oracle(self):
        rng=np.random.default_rng(26)
        d=rng.integers(0,256,(4,512,128),dtype='u1')
        d[2]=d[0,::-1]
        d[3]=d[0]//2+d[1]//2
        d[3,4:16]=d[0,37:49]
        d[:,19]=0
        self.m.upload(d)
        roots=root_reference(d)
        np.testing.assert_array_equal(self.m.roots(),roots)
        pairs=[(0,1),(0,2),(0,3),(3,0)]
        for k in (32,224,256,512):
            expected=np.stack([reference(roots[i,:k],roots[j,:k],.84) for i,j in pairs])
            raw=self.m.match(pairs,k,.84)
            np.testing.assert_array_equal(raw,expected)
            np.testing.assert_array_equal(self.m.match(pairs,k,.84,True),np.count_nonzero(raw,axis=1))

    def test_zero_tail_and_slot_replacement(self):
        # A blank tile inside the row must not truncate later descriptors.
        # Exercise a full bank, shrinking and growing slots, and an empty slot
        # after a match has already populated the reusable scratch buffer.
        d=np.zeros((4,256,128),'u1')
        d[0,0,0]=d[0,33,1]=d[0,130,2]=d[0,255,3]=255
        d[1,0,0]=d[1,32,1]=d[1,134,2]=d[1,231,3]=255
        d[2,32,1]=d[2,64,1]=d[2,127,0]=255
        pairs=[(0,1),(1,0),(0,2),(2,0),(0,3),(3,0)]
        def check():
            roots=root_reference(d)
            for width in (256,32,64,128,224):
                ref=np.stack([reference(roots[i,:width],roots[j,:width],.82) for i,j in pairs])
                np.testing.assert_array_equal(self.m.match(pairs,width,.82),ref)
                np.testing.assert_array_equal(self.m.match(pairs,width,.82,True),np.count_nonzero(ref,axis=1))
        self.m.upload(d)
        check()
        for end in (33,0,32,129,256):
            d[1]=0
            if end:
                d[1,end-1,3]=255
            self.m.update_slot(1,d[1])
            check()

    def test_padded_batches(self):
        # At 6144, seven pairs fit in one batch. Check subsequent pair offsets
        # and both extremes of the original index range.
        bank=np.zeros((3,6144,128),'u1')
        bank[0,0,5]=bank[1,6143,5]=255
        self.m.upload(bank)
        pairs=[(0,2),(2,1),(2,2),(1,0),(0,1)]*7
        ref=np.zeros((len(pairs),6144),'i4')
        ref[3::5,0]=(0x3c00<<16)|6143
        ref[4::5,6143]=0x3c00<<16
        np.testing.assert_array_equal(self.m.match(pairs,6144,.82),ref)
        np.testing.assert_array_equal(self.m.match(pairs,6144,.82,True),np.count_nonzero(ref,axis=1))
        # The first batch writes into the shared workspace. The next batches
        # include a blank endpoint and must not read stale winners.
        mixed=[(0,1)]*7+[(0,2)]*7+[(2,1)]*7+[(0,1)]*8
        target=ref[[4]*7+[0]*14+[4]*8]
        np.testing.assert_array_equal(self.m.match(mixed,6144,.82),target)
        np.testing.assert_array_equal(self.m.match(mixed,6144,.82,True),np.count_nonzero(target,axis=1))

    def test_selection(self):
        rng=np.random.default_rng(29)
        d=rng.integers(0,256,(1,224,128),dtype='u1').repeat(14,axis=0)
        self.m.upload(d)
        a=config()
        p,c,report=select(self.m,a,select_pairs)
        self.assertEqual(a.features,3072)
        np.testing.assert_array_equal(c,224)
        self.assertTrue(len(p)==report['backbone']+report['extra_pairs'])
        self.m.upload(np.zeros_like(d))
        a=config()
        p,c,report=select(self.m,a,select_pairs)
        self.assertEqual(a.features,6144)
        np.testing.assert_array_equal(c,0)

    def test_guards(self):
        with Matcher() as m:
            with self.assertRaises(RuntimeError):m.match([(0,1)],32,.82)
            with self.assertRaises(ValueError):m.upload(np.zeros((2,32,128),'f'))
            m.upload(np.zeros((2,32,128),'u1'))
            for pairs in ([[-1,1]],[[0,2]],[[0,2**32+1]],[[1,0.1]],[]):
                with self.assertRaises(ValueError):m.match(pairs,32,.84)
            for width in (63,0,64):
                with self.assertRaises(ValueError):m.match([(0,1)],width,.84)
        with self.assertRaises(RuntimeError):m.match([(0,1)],32,.82)

if __name__=='__main__':
    unittest.main()
