"""The isolated post-capture worker may reuse raw arrays, never camera decisions."""
from pathlib import Path
import numpy as np
import unittest
from unittest.mock import patch

from runtime.fast.apple import phone_cache as cache
from runtime.fast.apple.matcher import Matcher


class TestPhoneCache(unittest.TestCase):
    def setUp(self):
        self.record = cache.Recording()
        self.addCleanup(self.record.close)
        rng = np.random.default_rng(1)
        self.im = rng.integers(0,256,(96,128,3),dtype='u1')
        self.xy = np.array([[10.5,22.125],[127.875,95.5]])
        self.desc = np.zeros((128,128),'u1')
        self.desc[:2] = rng.integers(0,256,(2,128),dtype='u1')

    def seal(self):
        f=self.record.finish()
        self.addCleanup(f.close)
        return f.name

    def test_pixels_parameters_and_cleanup(self):
        self.record.feature(0,self.im,1.6,self.xy,self.desc)
        with self.record.finish() as f:
            with cache.reading(f.name) as reuse:
                xy,d,color=reuse.feature(self.im,128,1.6)
                np.testing.assert_array_equal(xy,self.xy)
                np.testing.assert_array_equal(d,self.desc)
                np.testing.assert_array_equal(color,self.im[[22,95],[10,127]])
                self.assertIsNone(reuse.feature(self.im,128,1.7))
                self.assertIsNone(reuse.feature(self.im,256,1.6))
                self.assertIsNone(reuse.feature(self.im.reshape(128,96,3),128,1.6))
                self.im[0,0,1]^=1
                self.assertIsNone(reuse.feature(self.im,128,1.6))
        self.assertFalse(Path(f.name).exists())
        with cache.reading(f.name) as r:self.assertIsNone(r)

    def test_corruption_and_bounds(self):
        self.record.feature(0,self.im,1.6,self.xy,self.desc)
        filename=self.seal()
        with open(filename,'r+b')as f:
            f.seek(-1,2)
            f.write(b'\1')
        with cache.reading(filename)as r:
            self.assertIsNone(r.feature(self.im,128,1.6))
        with open(filename,'r+b')as f:f.truncate(7)
        with cache.reading(filename)as r:self.assertIsNone(r)
        with patch.object(cache,'_LIMIT',10):
            rec=cache.Recording()
            rec.feature(0,self.im,1.6,self.xy,self.desc)
            self.assertEqual(rec.size,0)
            with rec.finish() as empty:
                with cache.reading(empty.name)as r:self.assertIsNone(r)
        with patch.object(cache,'NamedTemporaryFile',side_effect=OSError):
            rec=cache.Recording()
            rec.feature(0,self.im,1.6,self.xy,self.desc)
            self.assertIsNone(rec.finish())

    def test_narrow_match_only_for_two_proven_zero_tails(self):
        bank=np.zeros((3,6144,128),'u1')
        bank[:,:2]=self.desc[:2]
        bank[1,3]=self.desc[1]
        bank[2,6143]=self.desc[0]
        pairs=np.array([[0,1],[0,2],[2,0]],'i4')
        for i in range(3):
            self.record.feature(i,self.im+i,1.6,np.zeros((6144,2)),bank[i])
        with Matcher()as m:
            m.upload(bank)
            self.record.matches(pairs,3072,.82,False,m.match(pairs,3072,.82))
            with cache.reading(self.seal()) as r:
                r.bind(m,bank)
                np.testing.assert_array_equal(r.match(pairs,6144,.82),m.match(pairs,6144,.82))
                self.assertEqual(r.stats['matches'][0]['padded'],1)
                self.assertEqual(r.stats['matches'][0]['hits'],1)

    def test_widen_before_ratio_and_collisions(self):
        # New columns can suppress a previous winner. New rows can win an
        # old target. Keep a zero bank, duplicate columns and a partial tile.
        bank=np.zeros((5,6144,128),'u1')
        rng=np.random.default_rng(94)
        bank[0,:3101]=rng.integers(0,256,(3101,128),dtype='u1')
        bank[1,:3072]=bank[0,:3072]
        bank[1,4095:4095+80]=bank[0,:80]
        bank[1,6143]=bank[0,3100]
        bank[2,:3072]=bank[0,:3072]
        bank[2,6143]=bank[0,0]
        bank[3,6143]=bank[0,68]
        pairs=np.array([[1,2],[0,1],[1,0],[0,2],[2,1],[3,1],[1,3],[3,4],[4,3]]*4,'i4')
        top=np.full((len(pairs),3072,2),0xffffffff,'u4')
        with Matcher()as m:
            m.upload(bank)
            raw=m.match(pairs,3072,.82,winners=top)
            np.testing.assert_array_equal(raw,m.match(pairs,3072,.82))
            direct=m.match(pairs,6144,.82)
            self.assertFalse(np.array_equal(direct[:,:3072],raw))
            np.testing.assert_array_equal(m.match(pairs,6144,.82,winners=top),direct)
            for bad in (top[:-1],top[:,:,0],top.astype('i4'),top[::-1]):
                with self.assertRaises(ValueError):m.match(pairs,6144,.82,winners=bad)
            for i,x in enumerate(bank):
                self.record.feature(i,self.im+i,1.6,np.zeros((6144,2)),x)
            self.record.prefix(pairs[:3],top[:3])
            with cache.reading(self.seal()) as r:
                r.bind(m,bank)
                np.testing.assert_array_equal(r.match(pairs,6144,.82),direct)
                self.assertEqual(r.stats['matches'][0]['extended'],12)

    def test_audit_before_handoff(self):
        from runtime.fast.apple.tracking import Front
        rng = np.random.default_rng(42)
        bank = rng.integers(0, 256, (3, 6144, 128), dtype='u1')
        bank[1, :3072] = bank[0, :3072]
        bank[1, 5000:5040] = bank[0, :40]
        pairs = np.array([[0, 1], [1, 2]], 'i4')
        with Front(320, 256, capacity=4) as front:
            front.recording = self.record
            front.bank.upload(bank)
            front._physical[:3] = np.arange(3)
            front.slot_counts[:3] = 6144
            front._tokens[:3] = [object() for _ in bank]
            for i, row in enumerate(bank):
                self.record.feature(i, self.im+i, 1.6, np.zeros((6144, 2)), row)
            front.audit(pairs, 3072, .82)
            expected = front.bank.match(pairs, 6144, .87)
            with patch.object(front.bank, 'match', wraps=front.bank.match) as match:
                np.testing.assert_array_equal(front.audit(pairs, 6144, .87), expected)
                self.assertIsNotNone(match.call_args.kwargs['winners'])
                self.assertIsNone(self.record.prior(pairs[:, ::-1]))
                with patch.object(cache.os, 'pread', return_value=bytes(3072*8)):
                    np.testing.assert_array_equal(front.audit(pairs, 6144, .87), expected)
                    self.assertIsNone(match.call_args.kwargs['winners'])
                with patch.object(cache.os, 'pread', side_effect=OSError):
                    self.assertIsNone(self.record.prior(pairs))
                self.record.feature(1, self.im+5, 1.6, np.zeros((6144, 2)), bank[2])
                self.assertIsNone(self.record.prior(pairs))
            with cache.reading(self.seal()) as r:
                r.bind(front.bank, bank)
                np.testing.assert_array_equal(r.match(pairs, 6144, .87), expected)
                self.assertEqual(r.stats['matches'][-1]['hits'], 2)
            self.assertIsNone(self.record.prior(pairs))

    def test_wide_audit_after_short_bank(self):
        from runtime.fast.apple.tracking import Front
        rng = np.random.default_rng(26)
        bank = np.zeros((3, 6144, 128), 'u1')
        sizes = [3099, 4241, 1729]
        for d, n in zip(bank, sizes):
            d[:n] = rng.integers(0, 256, (n, 128), dtype='u1')
        bank[1, :3072] = bank[0, :3072]
        bank[1, 4000:4064] = bank[0, :64]
        bank[1, 4100:4127] = bank[0, 3072:3099]
        bank[2, :64] = bank[1, 3091:3155]
        pairs = np.array([[0, 1], [1, 2]], 'i4')
        with Front(320, 256, capacity=4) as front:
            front.recording = self.record
            front.bank.upload(bank)
            front._physical[:3] = np.arange(3)
            front.slot_counts[:3] = sizes
            front._tokens[:3] = [object() for _ in bank]
            for i, d in enumerate(bank):
                self.record.feature(i, self.im+i, 1.6, np.zeros((sizes[i], 2)), d)
            narrow = front.audit(pairs, 3072, .82)
            expected = front.bank.match(pairs, 6144, .87)
            self.assertFalse(np.array_equal(expected[:, :3072], narrow))
            self.assertGreater(np.count_nonzero(expected[:, 3072:]), 0)
            with patch.object(front.bank, 'match', wraps=front.bank.match) as match:
                np.testing.assert_array_equal(front.audit(pairs, 6144, .87), expected)
                self.assertEqual(match.call_args.args[1], 6144)
                self.assertIsNotNone(match.call_args.kwargs['winners'])
                with patch.object(cache.os, 'pread', return_value=b''):
                    np.testing.assert_array_equal(front.audit(pairs, 6144, .87), expected)
                    self.assertEqual(match.call_args.args[1], 4256)
                    self.assertIsNone(match.call_args.kwargs['winners'])

    def test_slot_replacement_subsets_order_and_ratio(self):
        d=self.desc
        bank=np.stack([d,np.roll(d,1,axis=1),np.roll(d,2,axis=1)])
        bank[1,0]=d[0]
        for i in range(3):
            self.record.feature(i,self.im+i,1.6,self.xy,bank[i])
        pairs=np.array([[0,1],[1,2],[0,2]],'i4')
        with Matcher()as m:
            m.upload(bank)
            for coarse in (False,True):
                a=m.match(pairs,128,.82,coarse)
                self.record.matches(pairs,128,.82,coarse,a)
            self.record.feature(1,self.im+3,1.6,self.xy,bank[2])
            self.record.matches([[1,0]],128,.82,False,m.match([[2,0]],128,.82))
            with cache.reading(self.seal()) as r:
                # Reshuffled frame indices, missing rows and repeated pairs.
                reindexed=bank[[2,0,1]]
                q=np.array([[1,2],[2,1],[1,0],[1,2],[0,1]],'i4')
                m.upload(reindexed)
                r.bind(m,reindexed)
                for w,t,c,hits in [(128,.82,False,4),(128,.82,True,3),
                                   (128,.88,False,0),(64,.82,False,0)]:
                    np.testing.assert_array_equal(r.match(q,w,t,c),m.match(q,w,t,c))
                    self.assertEqual(r.stats['matches'][-1]['hits'],hits)
                reindexed[2,0,0]^=1
                m.upload(reindexed)
                r.bind(m,reindexed)
                with patch.object(m,'match',wraps=m.match) as f:
                    r.match(q,128,.82)
                    np.testing.assert_array_equal(f.call_args.args[0],q[[0,1,3]])
