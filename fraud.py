"""Temporal rare-event classification and causal transaction replay."""
from __future__ import annotations
import argparse, hashlib, json, platform, time, sys, urllib.request, subprocess
from collections import deque
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score, confusion_matrix, brier_score_loss, log_loss, precision_recall_curve
from sklearn.inspection import permutation_importance
from threadpoolctl import threadpool_limits
import joblib

SEED=42
URL='https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv'
SHA='76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89'
RAW=['Time']+[f'V{i}' for i in range(1,29)]+['Amount']
FEATURES=RAW[1:]+['count_60','mean_60','count_3600','mean_3600']
COST_FN=25
COST_FP=1

def digest(path):
    with open(path,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def fetch(path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        tmp=path.with_suffix('.part')
        try:
            subprocess.run(['curl','-fL','--retry','2','--max-time','300',URL,'-o',str(tmp)],check=True)
            if digest(tmp)!=SHA: raise ValueError('download checksum mismatch')
            tmp.replace(path)
        finally: tmp.unlink(missing_ok=True)
    if digest(path)!=SHA: raise ValueError('dataset checksum mismatch')
    return path

def fixture(n=6000):
    """Synthetic CI data only: identifiable signal and repeated timestamps."""
    g=np.random.default_rng(SEED)
    a=g.normal(size=(n,28)); y=(a[:,0]+.7*a[:,1]+g.normal(size=n)>.0+2.5).astype(int)
    d=pd.DataFrame(a,columns=RAW[1:-1]); d.insert(0,'Time',np.arange(n)//3)
    d['Amount']=g.lognormal(3,1,n); d['Class']=y
    return d

def audit(d):
    missing=d.isna().sum().to_dict()
    if list(d.columns)!=RAW+['Class'] or any(missing.values()) or not np.isfinite(d.to_numpy()).all():
        raise ValueError('invalid schema, missing/nonfinite value')
    if not set(d.Class.unique())=={0,1} or (d.Amount<0).any() or (d.Time<0).any():
        raise ValueError('invalid labels, amount or time')
    out={'rows':len(d),'frauds':int(d.Class.sum()),'prevalence':float(d.Class.mean()),
         'missing':missing,'exact_duplicates':int(d.duplicated().sum()),'duplicate_inputs':int(d.duplicated(RAW).sum()),
         'source_time_monotonic':bool(d.Time.is_monotonic_increasing),
         'distribution':{c:{'min':float(d[c].min()),'median':float(d[c].median()),'max':float(d[c].max()),
                             'q01':float(d[c].quantile(.01)),'q99':float(d[c].quantile(.99))} for c in RAW},
         'amount_by_class':{str(k):{str(q):float(v) for q,v in a.quantile([.1,.5,.9]).items()} for k,a in d.groupby('Class').Amount}}
    # Keep first exact duplicate, never use target to decide which conflicting input survives.
    if d.drop_duplicates().duplicated(RAW).any(): raise ValueError('conflicting labels for identical inputs')
    return d.drop_duplicates().sort_values('Time',kind='stable').reset_index(drop=True),out

class Rolling:
    """Strict prior-time windows [t-w,t), same-second peers never see each other."""
    def __init__(self):
        self.windows=(60,3600); self.q=[deque(),deque()]; self.s=[0.,0.]
        self.pending=[]; self.last=None
    def update(self,t,amount):
        if not np.isfinite([t,amount]).all() or t<0 or amount<0: raise ValueError('invalid event')
        if self.last is not None and t<self.last: raise ValueError('out-of-order event')
        if t!=self.last:
            for i,w in enumerate(self.windows):
                for a in self.pending:
                    self.q[i].append((self.last,a)); self.s[i]+=a
                while self.q[i] and self.q[i][0][0]<t-w:
                    self.s[i]-=self.q[i].popleft()[1]
            self.pending=[]; self.last=t
        out=[]
        for i in range(2):
            n=len(self.q[i]); out.extend([n,self.s[i]/n if n else 0.])
        self.pending.append(amount)
        return out

def features(d,state=None):
    state=Rolling() if state is None else state
    base=d[RAW[1:]].to_numpy(dtype=float)
    rolling=np.array([state.update(t,a) for t,a in zip(d.Time,d.Amount)])
    return np.column_stack((base,rolling))

def split(d):
    # Five independent chronological partitions: fit, select, calibrate, policy, test.
    t=d.Time.to_numpy()
    cuts=[int(np.searchsorted(t,t[int(len(t)*f)],side='left')) for f in [.50,.65,.75,.85]]
    ix=np.split(np.arange(len(t)),cuts)
    if any(len(i)==0 or len(np.unique(d.Class.iloc[i]))!=2 for i in ix): raise ValueError('partition lacks both classes')
    return ix

def undersample(x,y):
    pos=np.flatnonzero(y==1); neg=np.flatnonzero(y==0)
    chosen=np.sort(np.r_[pos,np.random.default_rng(SEED).choice(neg,min(len(neg),20*len(pos)),replace=False)])
    return x[chosen],y[chosen]

def candidates(quick=False):
    return {
      'prior':DummyClassifier(strategy='prior'),
      'logistic':make_pipeline(StandardScaler(),LogisticRegression(max_iter=500,random_state=SEED)),
      'logistic_weighted':make_pipeline(StandardScaler(),LogisticRegression(max_iter=500,class_weight='balanced',random_state=SEED)),
      'logistic_undersampled':make_pipeline(StandardScaler(),LogisticRegression(max_iter=500,random_state=SEED)),
      'forest_weighted':RandomForestClassifier(n_estimators=25 if quick else 60,max_depth=12,min_samples_leaf=3,max_samples=.35,class_weight='balanced_subsample',n_jobs=1,random_state=SEED),
      'hist_boost':HistGradientBoostingClassifier(max_iter=60 if quick else 100,max_leaf_nodes=15,l2_regularization=2,random_state=SEED,early_stopping=False),
      'hist_boost_weighted':HistGradientBoostingClassifier(max_iter=60 if quick else 100,max_leaf_nodes=15,l2_regularization=2,class_weight='balanced',random_state=SEED,early_stopping=False),
      'isolation_forest':IsolationForest(n_estimators=50,max_samples=256,n_jobs=1,random_state=SEED),
      'hist_boost_static':HistGradientBoostingClassifier(max_iter=60 if quick else 100,max_leaf_nodes=15,l2_regularization=2,random_state=SEED,early_stopping=False)
    }

def inputs(name,x): return x[:,:29] if name.endswith('_static') else x

def scores(name,model,x):
    x=inputs(name,x)
    if name=='isolation_forest': return -model.score_samples(x)
    p=np.clip(model.predict_proba(x)[:,1],1e-7,1-1e-7)
    return np.log(p/(1-p))

def fit_calibrator(s,y):
    return LogisticRegression(C=1000,random_state=SEED).fit(np.asarray(s).reshape(-1,1),y)

def probability(cal,s): return cal.predict_proba(np.asarray(s).reshape(-1,1))[:,1]

def metrics(y,p,t):
    pred=p>=t; tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    div=lambda a,b: float(a/b) if b else 0.
    return dict(ap=float(average_precision_score(y,p)),roc_auc=float(roc_auc_score(y,p)),
                precision=div(tp,tp+fp),recall=div(tp,tp+fn),f1=div(2*tp,2*tp+fp+fn),
                fpr=div(fp,fp+tn),alerts=int(tp+fp),tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp),
                cost=int(COST_FP*fp+COST_FN*fn),brier=float(brier_score_loss(y,p)),log_loss=float(log_loss(y,p,labels=[0,1])))

def choose_threshold(y,p):
    # Sort descending, group tied scores; include no-alert policy.
    order=np.argsort(-p,kind='stable'); pp=p[order]; yy=y[order]
    end=np.r_[np.flatnonzero(pp[:-1]!=pp[1:]),len(pp)-1]
    tp=np.cumsum(yy)[end]; fp=end+1-tp
    cost=COST_FP*fp+COST_FN*(y.sum()-tp)
    all_cost=np.r_[COST_FN*y.sum(),cost]
    j=int(np.argmin(all_cost))
    return float(np.nextafter(pp[0],np.inf) if j==0 else pp[end[j-1]])

def reliability(y,p):
    out=[]
    for lo,hi in zip([0,.001,.005,.01,.05,.1,.25,.5],[.001,.005,.01,.05,.1,.25,.5,1.000001]):
        m=(p>=lo)&(p<hi)
        if m.any(): out.append({'lower':lo,'upper':min(hi,1),'n':int(m.sum()),'mean_p':float(p[m].mean()),'observed':float(y[m].mean())})
    return out

def drift(reference,current):
    out={}
    for name,a,b in zip(FEATURES,reference.T,current.T):
        cuts=np.unique(np.quantile(a,[.1,.2,.3,.4,.5,.6,.7,.8,.9]))
        h=lambda arr: (np.histogram(arr,bins=np.r_[-np.inf,cuts,np.inf])[0]+.5)
        p,q=h(a),h(b); p=p/p.sum(); q=q/q.sum()
        psi=float(np.sum((q-p)*np.log(q/p))); out[name]=psi
    return {'psi':out,'alerts':[k for k,v in out.items() if v>.25]}

def save_model(root,model,cal,name,threshold,data_hash,source_hash):
    version=hashlib.sha256(f'{data_hash}|{source_hash}|{name}|{threshold}|{sklearn.__version__}'.encode()).hexdigest()[:16]
    folder=Path(root)/version; folder.mkdir(parents=True,exist_ok=True)
    path=folder/'model.joblib'; joblib.dump((model,cal,name,threshold),path)
    manifest={'version':version,'sha256':digest(path),'dataset_sha256':data_hash,'source_sha256':source_hash,'sklearn':sklearn.__version__,'features':FEATURES,'model':name,'threshold':threshold}
    (folder/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    return manifest

def load_model(folder):
    folder=Path(folder); m=json.loads((folder/'manifest.json').read_text())
    path=folder/'model.joblib'
    if m['features']!=FEATURES or m['sklearn']!=sklearn.__version__ or m['sha256']!=digest(path): raise ValueError('incompatible or corrupt artifact')
    # Only load locally generated trusted artifacts; joblib is executable serialization.
    return joblib.load(path)

def run(d,output,root,data_hash,quick=False):
    d,audit_report=audit(d); t=time.perf_counter(); x=features(d); feature_sec=time.perf_counter()-t
    y=d.Class.to_numpy(dtype=int); train,sel,cal,policy,test=split(d)
    reports={}; models={}
    for name,model in candidates(quick).items():
        xt,yt=inputs(name,x[train]),y[train]
        if 'undersampled' in name: xt,yt=undersample(xt,yt)
        start=time.perf_counter()
        if name=='isolation_forest': model.fit(xt[yt==0])
        else: model.fit(xt,yt)
        sec=time.perf_counter()-start
        s=scores(name,model,x[sel])
        reports[name]={'validation_ap':float(average_precision_score(y[sel],s)),'validation_roc_auc':float(roc_auc_score(y[sel],s)),'fit_seconds':sec,'fit_rows':int(len(xt) if name!='isolation_forest' else sum(yt==0))}
        models[name]=model
        print(name,reports[name],flush=True)
    name=max(reports,key=lambda k:reports[k]['validation_ap']); model=models[name]
    calibrator=fit_calibrator(scores(name,model,x[cal]),y[cal])
    ppolicy=probability(calibrator,scores(name,model,x[policy])); threshold=choose_threshold(y[policy],ppolicy)
    # Freeze all model/policy choices before touching test labels.
    st=scores(name,model,x[test]); p=probability(calibrator,st)
    raw=1/(1+np.exp(-st))
    evaluation=metrics(y[test],p,threshold)
    # Permutation AP on selection data (not on test); sample negatives only if not needed: full selection.
    def ap_scorer(est,xx,yy): return average_precision_score(yy,scores(name,est,xx))
    # Scores function expects untrimmed x; permutation works across full x.
    importance=permutation_importance(model,x[sel],y[sel],scoring=ap_scorer,n_repeats=3,random_state=SEED,n_jobs=1)
    attribution=sorted([{'feature':f,'mean_ap_drop':float(v),'std':float(s)} for f,v,s in zip(FEATURES,importance.importances_mean,importance.importances_std)],key=lambda r:-r['mean_ap_drop'])
    manifest=save_model(root,model,calibrator,name,threshold,data_hash,digest(Path(__file__)))
    # Identical incremental state reused across partitions, test events replay in chunks.
    state=Rolling(); features(d.iloc[:test[0]],state)
    begin=time.perf_counter(); replay=[]; batch_ms=[]
    for ids in np.array_split(test,max(1,int(np.ceil(len(test)/256)))):
        start=time.perf_counter(); z=features(d.iloc[ids],state)
        replay.extend(probability(calibrator,scores(name,model,z)))
        batch_ms.append((time.perf_counter()-start)*1000)
    elapsed=time.perf_counter()-begin
    if not np.allclose(replay,p,atol=1e-10,rtol=1e-8): raise AssertionError('offline/replay disagreement')
    latency=[]
    for j in test[:min(500,len(test))]:
        start=time.perf_counter(); probability(calibrator,scores(name,model,x[j:j+1])); latency.append((time.perf_counter()-start)*1000)
    window_monitor=[{'start_time':float(d.Time.iloc[i[0]]),'rows':len(i), 'alert_rate':float(np.mean(p[np.searchsorted(test,i)]>=threshold)),**drift(x[train],x[i])} for i in np.array_split(test,4)]
    report={'data_sha256':data_hash,'audit':audit_report,'deduplicated_rows':len(d),'partitions':{k:{'rows':len(i),'frauds':int(y[i].sum()),'start':float(d.Time.iloc[i[0]]),'end':float(d.Time.iloc[i[-1]])} for k,i in zip(['train','selection','calibration','policy','test'],[train,sel,cal,policy,test])},
      'candidates':reports,'selected':name,'threshold':threshold,'cost_assumption':{'fn':COST_FN,'fp':COST_FP},
      'policy':metrics(y[policy],ppolicy,threshold),'test':evaluation,'test_at_0_5':metrics(y[test],p,.5),'test_at_theoretical_cost':metrics(y[test],p,COST_FP/(COST_FP+COST_FN)),
      'test_no_alert_cost':int(y[test].sum()*COST_FN),'calibration':{'raw_brier':float(brier_score_loss(y[test],raw)) if name!='isolation_forest' else None,'calibrated_brier':evaluation['brier'],'bins':reliability(y[test],p)},
      'permutation_selection':attribution,'drift_windows':window_monitor,'benchmark':{'feature_seconds':feature_sec,'replay_seconds':elapsed,'events_per_second':len(test)/elapsed,'batch_p95_ms':float(np.percentile(batch_ms,95)),'single_model_p50_ms':float(np.median(latency)),'single_model_p95_ms':float(np.percentile(latency,95)),'max_probability_delta':float(np.max(np.abs(p-replay)))},
      'manifest':manifest,'environment':{'platform':platform.platform(),'cpu':platform.processor(),'python':platform.python_version(),'sklearn':sklearn.__version__,'numpy':np.__version__,'pandas':pd.__version__,'threads':1}}
    output=Path(output); output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')
    print('SELECTED',name,'TEST',evaluation,flush=True)
    return report

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',default='data/creditcard.csv'); p.add_argument('--fixture',action='store_true'); p.add_argument('--output',default='results/real.json'); p.add_argument('--registry',default='artifacts')
    args=p.parse_args()
    if args.fixture: d=fixture(); dh='synthetic-seed-42'
    else: path=fetch(args.data); d=pd.read_csv(path); dh=digest(path)
    with threadpool_limits(limits=1): run(d,args.output,args.registry,dh,args.fixture)
if __name__=='__main__': main()
