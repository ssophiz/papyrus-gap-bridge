"""Masked trace completion, one fully specified sampling protocol.
CT alone + known flanks reach a predictor. The annotations select scorable windows
and compute scores but no mask is a predictor input.
"""
import sys,json,hashlib,os
from pathlib import Path
import numpy as np
import scipy
from scipy.ndimage import gaussian_filter
from section import cube
from fetch import D,DEV,TEST
from bridge import connect,anchors,_trace
from refine import energy,refine,solve
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def order(key):
    return hashlib.sha256(key.encode()).hexdigest()
def samples(mask,name):
    # Select visible complete single runs. One bend can leave the column model.
    # No filter on effects, CT intensity, predicted result or gap error.
    for z in [24,76,128,180,232]:
        for span in [28,56]:
            options=[]
            for trans in [False,True]:
                layer=mask[z].T if trans else mask[z]
                for mid in [48,128,208]:
                    x=mid-span//2-12
                    cut=layer[:,x:x+span+24]
                    ids=np.unique(cut[:,0])
                    for label in ids[ids!=0]:
                        sel=cut==label
                        lengths=sel.sum(axis=0)
                        if lengths.min()<1:continue
                        top=sel.argmax(axis=0)
                        bottom=255-sel[::-1].argmax(axis=0)
                        if not np.all(bottom-top+1==lengths):continue
                        target=(top+bottom)*.5
                        y0,y1=target[11],target[-12]
                        if abs(y0-y1)>2*(span+1):continue
                        if min(top[:12].min(),top[-12:].min())<5 or max(bottom[:12].max(),bottom[-12:].max())>250:continue
                        key=f'{name}_{z}_{int(trans)}_{mid}_{span}_{label}'
                        options.append((key,trans,x,label,target,cut))
            # Reproducible, bounded work per slice, both axes compete together.
            for key,trans,x,label,y,cut in sorted(options,key=lambda item:order(item[0]))[:5]:
                yield dict(key=key,name=name,z=z,trans=trans,x=x,span=span,label=int(label)),y,cut

def baselines(f,a,b):
    f,a,b,n,s,linear,cubic,d0,d1=anchors(f,a,b)
    lo=int(max(0,np.floor(min(cubic.min(),a[-1],b[0])-n*.35-6)))
    hi=int(min(len(f)-1,np.ceil(max(cubic.max(),a[-1],b[0])+n*.35+6)))
    rows=np.arange(lo*2,hi*2+1)*.5
    yz=np.rint((np.array([a[-1],b[0]])-lo)*2).astype(int)
    j=np.arange(len(a),len(a)+n)
    sm=gaussian_filter(f,(1.5,1.0))
    ramp=np.r_[np.arange(len(a)),np.arange(f.shape[1]-len(b),f.shape[1])]
    high=np.median(sm[np.rint(np.r_[a,b]).astype(int),ramp])>=np.median(sm)
    image=.5*(sm[np.floor(rows).astype(int)[:,None],j]+sm[np.ceil(rows).astype(int)[:,None],j])
    unary=(1 if not high else -1)*(image-np.mean(f))/max(1.,np.std(f))*.55
    unary=unary.T+.0018*(rows[None,:]-cubic[:,None])**2
    ix,_=_trace(unary,*yz,d0,d1)
    return dict(line=linear,hermite=cubic,brightness=rows[ix])

def score(y,mask,label):
    if y.shape!=(mask.shape[1],) or not np.isfinite(y).all() or not ((y>=0)&(y<=255)).all():
        raise ValueError('invalid proposal')
    truth=mask==label
    center=(truth.argmax(axis=0)+255-truth[::-1].argmax(axis=0))*.5
    seen=mask[np.rint(y).astype(int),np.arange(len(y))]
    hit=seen==label
    jump=(seen>0)&~hit
    return dict(mae=float(np.mean(abs(center-y))),on=float(hit.mean()),other=float(jump.mean()),
                any_other=bool(jump.any()),clean=bool(hit.all()))
def predict(window,left,right):
    proposals=baselines(window,left,right)
    proposals['profile']=connect(window,left,right).y
    state=energy(window,left,right)
    proposals['ridge']=solve(state,(0.,.6,0.,.002))[0]
    p=refine(state)
    proposals['restore']=p.y
    return proposals,p

def one(name,group):
    f,m=cube(name,group)
    out=[]
    for meta,target,mask in samples(m,name):
        x=meta['x']
        img=f[meta['z']].T if meta['trans'] else f[meta['z']]
        window=img[:,x:x+len(target)].astype(float)
        left=target[:12].copy()
        right=target[-12:].copy()
        proposals,p=predict(window,left,right)
        result={k:score(y,mask[:,12:-12],meta['label']) for k,y in proposals.items()}
        meta.update(results=result,review=float(p.review.mean()),review_any=bool(p.review.any()),
                    paths={k:v.tolist() for k,v in proposals.items()})
        out.append(meta)
    return out
def summary(rows):
    methods=rows[0]['results'].keys()
    return {m:{k:float(np.mean([r['results'][m][k] for r in rows])) for k in rows[0]['results'][m]} for m in methods}
def run(group):
    if group not in ('dev','holdout'):raise ValueError('group')
    names=DEV if group=='dev' else TEST
    if group=='holdout':
        lock=json.loads((D/'frozen.json').read_bytes())
        if not all(digest(D/p)==v for p,v in lock['sha'].items()) or lock['holdout']!=names:
            raise ValueError('frozen protocol changed')
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=4) as pool:
        batches=list(pool.map(one,names,[group]*len(names)))
    rows=sum(batches,[])
    print('group',group,len(rows),[len(b) for b in batches])
    stats=summary(rows)
    for m,t in stats.items(): print(m,*[round(x,4) for x in t.values()])
    print('review',round(np.mean([r['review'] for r in rows]),4))
    out={'group':group,'numpy':np.__version__,'scipy':scipy.__version__,'summary':stats,'rows':rows}
    path=D/(group+'-metrics.json')
    if group=='holdout' and path.exists():
        if json.loads(path.read_bytes())!=out:raise ValueError('repeat disagrees')
    else:path.write_text(json.dumps(out,indent=1),encoding='utf8',newline='\n')
if __name__=='__main__':run(sys.argv[1])
