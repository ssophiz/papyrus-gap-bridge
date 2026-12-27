"""Offline paired trials for the one-mark estimator. Only aggregate scores leave the study.
Original source: EduceLab-Scrolls, PHerc. Paris. 4. Consult SOURCES.md first.
"""
from pathlib import Path
import json,sys,hashlib,os,time
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[var]='1'
import numpy as np
import section,fetch
from pin import prepare,fix
from evaluate import samples,score
D=Path(__file__).resolve().parent

def exists(x):return hashlib.sha256(x.read_bytes()).hexdigest()
def freeze():
    src=['pin.py','trial.py','bridge.py','refine.py','evaluate.py','section.py','fetch.py']
    return {k:exists(D/k) for k in src}
def choose(index):
    a=list(fetch.DEV+fetch.TEST)
    opts={k[:17] for k in index}
    for k in sorted(opts,key=lambda k:hashlib.sha256(('anchor-check-v1/'+k).encode()).digest()):
        if all(max(abs(x-y) for x,y in zip(map(int,k.split('_')),map(int,m.split('_'))))>=256 for m in a):
            a.append(k)
    if len(a)<32:raise ValueError('insufficient non-overlapping cubes')
    return a[20:32]
def fresh():
    import concurrent.futures as cf
    index=fetch.catalog()
    keys=choose(index)
    budget=sum(min(fetch.START,max(index[k+'_'+c+'.nrrd'][0]+index[k+'_'+c+'.nrrd'][1] for c in ('mask','volume'))+512)
               -min(index[k+'_'+c+'.nrrd'][0] for c in ('mask','volume')) for k in keys)
    assert budget<260_000_000 and len(keys)==12
    assert keys==json.loads((D/'protocol.json').read_bytes())['new_cubes']
    fetch.index=index;fetch.ROOT=D/'trial-input';fetch.ROOT.mkdir(exist_ok=True)
    out={}
    with cf.ThreadPoolExecutor(3) as pool:
        for part in pool.map(fetch.readpair,keys):
            out.update(part)
            print('verified files',len(out),flush=True)
    assert len(out)==24
    meta=dict(keys=keys,files=out,payload_bytes=budget)
    (D/'trial-hashes.json').write_text(json.dumps(meta,indent=1,sort_keys=True)+'\n',encoding='utf8')

def one(key,maskhash,folder):
    section.ROOT=Path(folder)
    f=section.get(key,'volume',maskhash)
    m=section.get(key,'mask',maskhash)
    rows=[]
    for meta,target,mask in samples(m,key):
        img=f[meta['z']].T if meta['trans'] else f[meta['z']]
        x=meta['x'];n=meta['span']
        win=img[:,x:x+len(target)].astype(float)
        e,p,j=prepare(win,target[:12],target[-12:])
        if j is None:j=n//2
        mid=n//2
        # One marked point taken from the reference, only after both locations are fixed.
        plans={'auto':(None,0),'middle':(mid,0),'suggested':(j,0),'up1':(j,-1),'down1':(j,1)}
        which=np.arange(n)
        keep=(abs(which-j)>2)&(abs(which-mid)>2)
        assert keep.sum()>=n-10
        scores={}
        truth=mask[:,12:-12]
        for name,(at,bias) in plans.items():
            y=p.y;bad=False
            if at is not None:
                try:
                    row=float(target[12+at])+bias
                    y=fix(e,at,row)
                    assert y[at]==row
                except ValueError:bad=True
            measured=score(y,truth,meta['label'])
            rest=score(y[keep],truth[:,keep],meta['label'])
            scores[name]=dict(full_mae=measured['mae'],full_on=measured['on'],jump=int(measured['any_other']),
                              rest_mae=rest['mae'],rest_on=rest['on'],rejected=int(bad))
        rows.append(dict(n=n,methods=scores))
    return rows
def summary(rows,names):
    out={}
    for n in (0,28,56):
        cubes=[[q['methods'] for q in r if n in (0,q['n'])] for r in rows]
        cubes=[c for c in cubes if c]
        methods={}
        for mode in ('auto','middle','suggested','up1','down1'):
            def means(k,m):
                return np.array([np.mean([v[m][k] for v in c]) for c in cubes])
            def count(k):
                return int(sum(v[mode][k] for c in cubes for v in c))
            mae=means('rest_mae',mode)
            vals={k:float(np.mean(means(k,mode))) for k in ('rest_mae','rest_on','full_mae','full_on')}
            vals.update(jumps=count('jump'),rejected=count('rejected'),
                        rescued=sum(1 for c in cubes for v in c if v['auto']['jump'] and not v[mode]['jump']),
                        introduced=sum(1 for c in cubes for v in c if v[mode]['jump'] and not v['auto']['jump']),
                        better_cubes=int((mae<means('rest_mae','auto')-1e-9).sum()),
                        worse_cubes=int((mae>means('rest_mae','auto')+1e-9).sum()))
            methods[mode]=vals
        out[str(n) if n else 'all']=dict(cubes=len(cubes),paths=sum(map(len,cubes)),methods=methods)
    return out
def run(group,oldpath=None):
    if group=='fresh':
        src=json.loads((D/'trial-hashes.json').read_bytes())
        keys=src['keys'];approved=src['files'];folder=D/'trial-input'
        assert keys==json.loads((D/'protocol.json').read_bytes())['new_cubes']
    else:
        keys=fetch.DEV if group=='dev' else fetch.TEST
        root=Path(oldpath) if oldpath else D
        approved=json.loads((root/(group+'-hash.json')).read_bytes());folder=root/'data'
    rows=[]
    for i,k in enumerate(keys):
        rows.append(one(k,approved,folder))
        print(group,i+1,len(rows[-1]),flush=True)
    assert freeze()==json.loads((D/'protocol.json').read_bytes())['sha256']
    result=summary(rows,keys)
    print(group,result['all']['paths'],[(k,round(v['rest_mae'],4),v['jumps'],v['rejected']) for k,v in result['all']['methods'].items()],flush=True)
    dest=D/('scores-'+group+'.json')
    if dest.exists():
        previous=json.loads(dest.read_bytes())
        for k in result:
            assert previous[k]['paths']==result[k]['paths']
            for mode,values in result[k]['methods'].items():
                for stat,v in values.items():assert abs(v-previous[k]['methods'][mode][stat])<1e-8
        print('agrees with recorded aggregates')
    else:dest.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    op=sys.argv[1]
    if op=='lock':
        assert not (D/'protocol.json').exists()
        plan=dict(sha256=freeze(),new_cubes=choose(fetch.catalog()),created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
            scope='12 new disjoint cubes from the same scroll. Selection uses only archived member names and geometric non-overlap.',
            primary='Equal weight per cube, mean absolute row error, omitting both potential pin columns and two neighbors on either side for all methods.',
            secondary='Any contact with another label across the FULL gap. Compare exact midpoint, suggested, and suggested with plus/minus one row. Rejected marks keep original.',
            note='Simulated annotation, not user time or full-scroll legibility. Previous development and holdout results are retrospective.')
        (D/'protocol.json').write_text(json.dumps(plan,indent=2)+'\n',encoding='utf8')
    else:
        assert freeze()==json.loads((D/'protocol.json').read_bytes())['sha256']
        if op=='fetch':fresh()
        elif op in ('fresh','dev','holdout'):run(op,sys.argv[2] if len(sys.argv)>2 else None)
        else:raise SystemExit('choose lock, fetch, fresh, dev, holdout')
