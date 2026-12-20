"""Loopback-only HTTP streaming replay and interactive evaluation dashboard."""
import argparse, json, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from fraud import audit, fixture, fetch, features, split, Rolling, scores, probability, drift, load_model, digest

class Replay:
    def __init__(self,d,artifact,report):
        self.d,_=audit(d); self.model,self.cal,self.name,self.threshold=load_model(artifact)
        self.report=report
        manifest=json.loads((Path(artifact)/'manifest.json').read_text())
        if manifest != report['manifest']: raise ValueError('model/report version mismatch')
        train,*_,test=split(self.d)
        self.first=int(test[0]); self.reference=features(self.d.iloc[train])
        self.lock=threading.Lock(); self.reset()
    def reset(self):
        with self.lock:
            self.state=Rolling(); features(self.d.iloc[:self.first],self.state)
            self.index=self.first; self.alerts=0; self.latency=0.; self.recent=[]
    def step(self,n):
        if type(n)!=int or not 1<=n<=1024: raise ValueError('batch size must be 1–1024')
        with self.lock:
            batch=self.d.iloc[self.index:self.index+n]
            if batch.empty: return {'done':True,'processed':self.index-self.first,'alerts':self.alerts,'events':[]}
            start=time.perf_counter()
            x=features(batch,self.state)
            with threadpool_limits(limits=1): p=probability(self.cal,scores(self.name,self.model,x))
            self.latency+=(time.perf_counter()-start)*1000
            flagged=p>=self.threshold; self.alerts+=int(flagged.sum()); self.index+=len(batch)
            self.recent.append(x)
            while sum(len(a) for a in self.recent)>4096 and len(self.recent)>1: self.recent.pop(0)
            current=np.concatenate(self.recent)
            monitor=drift(self.reference,current) if len(current)>=1024 else {'alerts':[],'psi':{}}
            return {'done':self.index==len(self.d),'processed':self.index-self.first,'alerts':self.alerts,
                'mean_ms_per_event':self.latency/(self.index-self.first),'monitor_ready':len(current)>=1024,
                'drift':monitor,'events':[{'time':float(t),'amount':float(a),'risk':float(q),'alert':bool(f)}
                    for t,a,q,f in zip(batch.Time,batch.Amount,p,flagged)]}

def handler(replay):
    class Handler(BaseHTTPRequestHandler):
        def send(self,code,data,kind='application/json'):
            b=(json.dumps(data,allow_nan=False).encode() if kind=='application/json' else data)
            self.send_response(code); self.send_header('Content-Type',kind); self.send_header('Content-Length',str(len(b))); self.end_headers(); self.wfile.write(b)
        def do_GET(self):
            if self.path=='/': self.send(200,Path(__file__).with_name('dashboard.html').read_bytes(),'text/html; charset=utf-8')
            elif self.path=='/report': self.send(200,replay.report)
            else: self.send(404,{'error':'not found'})
        def do_POST(self):
            try:
                if self.path=='/reset': replay.reset(); self.send(200,{'ok':True})
                elif self.path=='/step':
                    n=int(self.headers.get('Content-Length','0'))
                    if not 0<n<=1024: raise ValueError('invalid request size')
                    obj=json.loads(self.rfile.read(n))
                    self.send(200,replay.step(obj['n']))
                else: self.send(404,{'error':'not found'})
            except (ValueError,KeyError,TypeError): self.send(400,{'error':'invalid request'})
    return Handler

def main():
    p=argparse.ArgumentParser();p.add_argument('--report',default='results/real.json');p.add_argument('--registry',default='artifacts');p.add_argument('--data',default='data/creditcard.csv');p.add_argument('--port',type=int,default=8000);p.add_argument('--fixture',action='store_true');a=p.parse_args()
    r=json.loads(Path(a.report).read_text())
    if a.fixture:
        d=fixture(); dh='synthetic-seed-42'
    else:
        path=fetch(a.data); d=pd.read_csv(path);dh=digest(path)
    if dh!=r['data_sha256']: raise ValueError('dataset/report mismatch')
    rp=Replay(d,Path(a.registry)/r['manifest']['version'],r)
    server=ThreadingHTTPServer(('127.0.0.1',a.port),handler(rp))
    print(f'Replay dashboard: http://127.0.0.1:{a.port}',flush=True)
    server.serve_forever()
if __name__=='__main__': main()
