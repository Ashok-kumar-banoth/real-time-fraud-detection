import json, tempfile, threading, unittest, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from http.server import ThreadingHTTPServer
from fraud import *
from serve import Replay,handler

class Core(unittest.TestCase):
    def test_prior_only_and_ties(self):
        s=Rolling();self.assertEqual(s.update(0,10),[0,0,0,0])
        self.assertEqual(s.update(0,30),[0,0,0,0])
        self.assertEqual(s.update(60,50),[2,20,2,20])
        self.assertEqual(s.update(61,5),[1,50,3,30])
    def test_expiration(self):
        s=Rolling();s.update(0,15);self.assertEqual(s.update(3601,20),[0,0,0,0])
    def test_out_of_order(self):
        s=Rolling();s.update(5,1)
        with self.assertRaises(ValueError):s.update(4,1)
    def test_bad_event(self):
        for t,a in [(0,-1),(np.nan,1),(-1,1)]:
            with self.assertRaises(ValueError): Rolling().update(t,a)
    def test_state_batch_parity(self):
        d=fixture(500);s=Rolling()
        np.testing.assert_allclose(features(d),np.vstack([features(d.iloc[:53],s),features(d.iloc[53:],s)]))
    def test_no_target_feature(self):
        d=fixture(500);e=d.copy();e.Class=1-e.Class
        np.testing.assert_array_equal(features(d),features(e))
    def test_split(self):
        d=fixture();parts=split(d)
        self.assertEqual(sum(map(len,parts)),len(d))
        for a,b in zip(parts,parts[1:]): self.assertLess(d.Time.iloc[a[-1]],d.Time.iloc[b[0]])
    def test_duplicates(self):
        d=fixture();e,r=audit(pd.concat([d,d.iloc[:10]]))
        self.assertEqual(r['exact_duplicates'],10);self.assertEqual(len(e),len(d))
    def test_conflicting_label(self):
        d=fixture();a=d.iloc[:1].copy();a.Class=1-a.Class
        with self.assertRaises(ValueError): audit(pd.concat([d,a]))
    def test_missing(self):
        d=fixture();d.loc[0,'V1']=np.nan
        with self.assertRaises(ValueError): audit(d)
    def test_bad_schema(self):
        with self.assertRaises(ValueError): audit(fixture().drop(columns='Time'))
    def test_threshold_exhaustive(self):
        y=np.array([0,1,0,1,0]);p=np.array([.9,.4,.4,.1,.01])
        t=choose_threshold(y,p); goal=metrics(y,p,t)['cost']
        self.assertEqual(goal,min(metrics(y,p,z)['cost'] for z in [2,*p]))
    def test_threshold_no_alert(self):
        # 26 negatives tied with single positive; no alerts cheaper.
        y=np.r_[1,np.zeros(26,dtype=int)];p=np.full(27,.2)
        self.assertGreater(choose_threshold(y,p),.2)
    def test_metric_math(self):
        r=metrics(np.array([1,1,0,0]),np.array([.8,.1,.7,.01]),.5)
        self.assertEqual((r['tp'],r['fp'],r['fn'],r['tn'],r['cost']),(1,1,1,1,26))
        self.assertEqual(r['f1'],.5)
    def test_calibration_bounds(self):
        p=probability(fit_calibrator([-3,-1,1,3],[0,0,1,1]),[-9,0,9])
        self.assertTrue(np.all((p>=0)&(p<=1)));self.assertLess(p[0],p[-1])
    def test_sampling(self):
        y=np.r_[np.zeros(100,dtype=int),1,1];x=np.arange(len(y))[:,None]
        a,b=undersample(x,y);self.assertEqual(int(b.sum()),2);self.assertEqual(len(a),42)
        np.testing.assert_array_equal(a,undersample(x,y)[0])
    def test_drift_identical(self):
        x=np.random.default_rng(2).normal(size=(1000,33))
        self.assertEqual(drift(x,x)['alerts'],[])
        self.assertEqual(max(drift(x,x)['psi'].values()),0)
    def test_drift_shift(self):
        x=np.random.default_rng(2).normal(size=(1000,33));self.assertEqual(len(drift(x,x+5)['alerts']),33)

class Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory(); cls.root=Path(cls.temp.name);cls.d=fixture()
        with threadpool_limits(1):cls.r=run(cls.d,cls.root/'r.json',cls.root,'synthetic-seed-42',True)
        cls.art=cls.root/cls.r['manifest']['version']
    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()
    def test_report(self):
        self.assertEqual(len(self.r['candidates']),9)
        self.assertLess(self.r['benchmark']['max_probability_delta'],1e-8)
        self.assertEqual(self.r['test']['tp']+self.r['test']['fn'],self.r['partitions']['test']['frauds'])
    def test_registry_corruption(self):
        p=self.art/'model.joblib';old=p.read_bytes()
        try:
            p.write_bytes(old+b'bad')
            with self.assertRaises(ValueError):load_model(self.art)
        finally:p.write_bytes(old)
    def test_replay_reset(self):
        r=Replay(self.d,self.art,self.r);a=r.step(10);r.reset();b=r.step(10)
        self.assertEqual(a['events'],b['events']);self.assertEqual(a['processed'],10)
    def test_invalid_batch(self):
        r=Replay(self.d,self.art,self.r)
        for n in [0,1025,True,'1']:
            with self.assertRaises(ValueError):r.step(n)
    def test_http(self):
        replay=Replay(self.d,self.art,self.r);server=ThreadingHTTPServer(('127.0.0.1',0),handler(replay))
        worker=threading.Thread(target=server.serve_forever,daemon=True);worker.start()
        url='http://127.0.0.1:'+str(server.server_port)
        try:
            with urllib.request.urlopen(url+'/report') as r:self.assertEqual(json.load(r)['selected'],self.r['selected'])
            with urllib.request.urlopen(url) as r:self.assertIn(b'Fraud detection laboratory',r.read())
            with urllib.request.urlopen(urllib.request.Request(url+'/step',data=b'{"n":4}',headers={'Content-Type':'application/json'})) as r:self.assertEqual(json.load(r)['processed'],4)
            with self.assertRaises(urllib.error.HTTPError):urllib.request.urlopen(urllib.request.Request(url+'/step',data=b'{"n":0}'))
        finally:server.shutdown();server.server_close();worker.join()
if __name__=='__main__':unittest.main()
