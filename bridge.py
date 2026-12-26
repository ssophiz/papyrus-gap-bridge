"""Connect two short annotations of one papyrus layer on a single CT section.
No training. All y values inside the gap are unknown. Paths are suggestions only.
"""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

@dataclass
class Bridge:
    y: np.ndarray
    linear: np.ndarray
    cubic: np.ndarray
    affinity: np.ndarray
    alternatives: np.ndarray
    review: np.ndarray
    state: str

def anchors(image,left,right):
    f=np.asarray(image,dtype=np.float64)
    a,b=(np.asarray(z,dtype=np.float64) for z in [left,right])
    if f.ndim!=2 or not np.isfinite(f).all() or f.shape[0]<24: raise ValueError('finite 2D input required')
    if a.ndim!=1 or b.ndim!=1 or min(len(a),len(b))<5:raise ValueError('five or more anchors on both flanks')
    H,W=f.shape
    n=W-len(a)-len(b)
    if n<2 or n>256:raise ValueError('gap must span 2..256 columns')
    ends=np.r_[a,b]
    if not np.isfinite(ends).all() or ends.min()<0 or ends.max()>H-1: raise ValueError('flank outside section')
    s=np.arange(1,n+1)/(n+1.)
    d0=np.polyfit(np.arange(5),a[-5:],1)[0]
    d1=np.polyfit(np.arange(5),b[:5],1)[0]
    linear=(1-s)*a[-1]+s*b[0]
    cubic=a[-1]+s*s*(3-2*s)*(b[0]-a[-1])+(n+1)*s*(1-s)*((1-s)*d0-s*d1)
    return f,a,b,n,s,linear,np.clip(cubic,0,H-1),d0,d1

def _unit(x):
    x=x-x.mean(axis=-1,keepdims=True)
    return x/np.maximum(1.e-9,np.linalg.norm(x,axis=-1,keepdims=True))

def _profiles(f,a,b,rows,s):
    # Sample a cross-sheet intensity signature. The template changes along the gap.
    weights=np.array([.25,.55,.85,1.,1.,1.,1.,.85,.55,.25])
    def probe(x,y):
        y,x=np.broadcast_arrays(y,x)
        yp=y[...,None]+np.arange(-4.5,5.,1.)
        xp=np.broadcast_to(x[...,None],yp.shape)
        u=map_coordinates(f,[yp,xp],order=1,mode='nearest')
        return _unit((u-u.mean(axis=-1,keepdims=True))*weights)
    L=probe(np.arange(len(a)),a)[-9:]
    R=probe(f.shape[1]-len(b)+np.arange(len(b)),b)[:9]
    lt=L.mean(axis=0);rt=R.mean(axis=0)
    quality=min(np.linalg.norm(lt),np.linalg.norm(rt))
    target=_unit((1-s[:,None])*lt+s[:,None]*rt)
    bank=probe(len(a)+np.arange(len(s))[:,None],rows[None,:])
    return np.einsum('ijk,ik->ij',bank,target),float(quality)

def _walk(unary,v):
    # State (row, slope). Penalty depends on slope change, including endpoints.
    N,H=unary.shape
    ix=np.arange(H)[:,None]-v[None,:]
    ok=(ix>=0)&(ix<H)
    ix=np.clip(ix,0,H-1)
    bend=.34*((v[:,None]-v[None,:])*.5)**2
    drag=.035*(v*.5)**2
    def step(cost,i):
        change=cost[:,None,:]+bend
        k=np.argmin(change,axis=2)
        best=np.take_along_axis(change,k[...,None],axis=2)[...,0]
        link=best[ix,np.arange(len(v))]
        return np.where(ok,link+unary[i,:,None]+drag,np.inf),k
    return step,ix

def _trace(cost,y0,y1,d0,d1):
    v=np.arange(-4,5)
    H=cost.shape[1]
    F=np.full((H,len(v)),np.inf)
    F[y0]=.34*(.5*v-np.clip(d0,-2.,2.))**2
    end=np.full((1,H),np.inf)
    end[0,y1]=0.
    frame=np.vstack([cost,end])
    step,ix=_walk(frame,v)
    back=[]
    for i in range(len(frame)):
        F,k=step(F,i)
        back.append(k)
    final=F[y1]+.34*(.5*v-np.clip(d1,-2.,2.))**2
    if not np.isfinite(final).any():raise ValueError('anchor separation exceeds allowed slope')
    j=int(np.argmin(final))
    y=y1
    path=[]
    for k in reversed(back):
        y=int(ix[y,j])
        j=int(k[y,j])
        path.append(y)
    if path[-1]!=y0:raise ValueError('invalid traceback')
    return np.array(path[-2::-1]),float(final.min())

def connect(image,left,right):
    f,a,b,n,s,linear,cubic,d0,d1=anchors(image,left,right)
    H=f.shape[0]
    if np.ptp(f)<1.e-9:
        return Bridge(cubic.copy(),linear,cubic,np.zeros(n),np.zeros(n),np.ones(n,bool),'no contrast')
    f=gaussian_filter((f-np.mean(f))/max(1.e-9,float(np.std(f))),(.58,.67))
    lo=int(max(0,np.floor(min(cubic.min(),a[-1],b[0])-n*.35-6)))
    hi=int(min(H-1,np.ceil(max(cubic.max(),a[-1],b[0])+n*.35+6)))
    rows=np.arange(lo*2,hi*2+1)*.5
    yz=np.rint((np.array([a[-1],b[0]])-lo)*2).astype(int)
    sim,q=_profiles(f,a,b,rows,s)
    # Weak prior. The intensity signature should still move the curve on large bends.
    delta=rows[None,:]-cubic[:,None]
    energy=(1-sim)*np.clip((q-.1)/.6,.1,1.)+.0018*delta**2
    ix,opt=_trace(energy,*yz,d0,d1)
    est=rows[ix]
    fit=sim[np.arange(n),ix]
    # A second path discouraged from using the first one tests for nearby sheets.
    alt,_=_trace(energy+.42*(np.abs(rows[None,:]-est[:,None])<3.),*yz,d0,d1)
    drift=np.abs(rows[alt]-est)
    review=(fit<.22)|(q<.35)|((drift>=3.)&(sim[np.arange(n),alt]>fit-.15))
    return Bridge(est,linear,cubic,fit,drift,review,'review' if review.any() else 'proposal')
