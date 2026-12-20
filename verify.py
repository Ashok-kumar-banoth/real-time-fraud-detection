"""Compare deterministic quality, not machine-specific timing."""
import json, math, sys
from pathlib import Path
a,b=(json.loads(Path(p).read_text()) for p in sys.argv[1:])
def equal(x,y,path=''):
    if isinstance(x,dict):
        for k,v in x.items():
            if k in {'fit_seconds','benchmark','environment','manifest'}:continue
            equal(v,y[k],path+'/'+k)
    elif isinstance(x,list):
        assert len(x)==len(y),path
        for j,(i,k) in enumerate(zip(x,y)):equal(i,k,path+'/'+str(j))
    elif isinstance(x,float):assert math.isclose(x,y,rel_tol=1e-6,abs_tol=1e-8),(path,x,y)
    else:assert x==y,(path,x,y)
equal(a,b)
print('Reference metrics and audit reproduced')
