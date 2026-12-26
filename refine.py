"""Sheet-centered corridor trace. Works in voxel coordinates on 2D blocks."""
import numpy as np
from scipy.ndimage import gaussian_filter
from bridge import _trace,_profiles,anchors,Bridge

def energy(image,left,right):
    f,a,b,n,s,linear,cubic,d0,d1=anchors(image,left,right)
    H=len(f)
    lo=max(0,int(np.floor(min(cubic.min(),a[-1],b[0])-n*.35-6)))
    hi=min(H-1,int(np.ceil(max(cubic.max(),a[-1],b[0])+n*.35+6)))
    rows=np.arange(lo*2,hi*2+1)*.5
    yz=np.rint((np.array([a[-1],b[0]])-lo)*2).astype(int)
    idx=np.arange(len(a),len(a)+n)
    # Infer foreground contrast from the labeled flanks, including scan polarity.
    ramp=np.r_[np.arange(len(a)),np.arange(f.shape[1]-len(b),f.shape[1])]
    yy=np.rint(np.r_[a,b]).astype(int)
    std=float(np.std(f))
    scaled=(f-np.mean(f))/max(1.e-9,std)
    light=gaussian_filter(scaled,(1.5,1.0))
    high=np.median(light[yy,ramp])>=np.median(light)
    def bank(im):
        return (.5*(im[np.floor(rows).astype(int)[:,None],idx]+im[np.ceil(rows).astype(int)[:,None],idx])).T
    polarity=1 if high else -1
    bright=polarity*bank(light)
    sim,q=_profiles(gaussian_filter(scaled,(.88,.85)),a,b,rows,s)
    broad=gaussian_filter(scaled,(2.4,1.3))
    # Saturate evidence on bright inclusions. Subtract drifting local background.
    response=polarity*bank(broad-.62*gaussian_filter(scaled,(7.,1.8)))
    ridge=np.tanh(1.45*response)
    prior=rows[None,:]-(.55*cubic+.45*linear)[:,None]
    return dict(n=n,std=std,yz=yz,d0=d0,d1=d1,rows=rows,linear=linear,
                cubic=cubic,prior=prior,bright=bright,ridge=ridge,sim=sim,q=q)

def solve(e,coeff):
    w0,w1,w2,w3=coeff
    cost=(-w0*np.clip(e['bright'],-1.,1.)-w1*e['ridge']-w2*e['sim']*min(1.,e['q']/.6)
        +w3*e['prior']**2)
    ix,_=_trace(cost,*e['yz'],e['d0'],e['d1'])
    return e['rows'][ix],ix,cost

def refine(e):
    n=e['n']
    if e['std']<1.e-9:
        return Bridge(e['cubic'].copy(),e['linear'],e['cubic'],np.zeros(n),np.zeros(n),np.ones(n,bool),'no contrast')
    y,ix,cost=solve(e,(.03,.60,.06,.002))
    other,_,_=solve(e,(.5,0.,0.,.0018))
    fit=e['sim'][np.arange(n),ix]
    drift=np.abs(y-other)
    review=(drift>=3.)|(fit<.05)|(e['q']<.3)
    return Bridge(y,e['linear'],e['cubic'],fit,drift,review,'review' if review.any() else 'proposal')

def restore(image,left,right):
    return refine(energy(image,left,right))
