"""One optional human constraint for the original Papyrus Gap Bridge.

The suggestion uses only CT + the two flanks. A correction point is a
half-pixel location within the gap, not an extra image or a reference mask.
"""
import numpy as np
from bridge import _trace
from refine import energy,refine

def suggest(e,original):
    """Index inside the missing columns. No label or hidden centerline is read."""
    if e['std']<1.e-9:return None
    n=e['n']
    # Alternative-path disagreement often localizes abrupt jumps. The taper
    # reserves the ends for the observed flanks, where a click has little leverage.
    t=(np.arange(n)+1)/(n+1.)
    rank=(np.minimum(original.alternatives,12.)+
          .48*np.minimum(abs(original.y-e['linear']),12.)+
          .9*np.maximum(.35-original.affinity,0.))
    rank=np.convolve(np.pad(rank,2,mode='edge'),[1.,2.,3.,2.,1.],mode='valid')/9
    return int(np.argmax((.05+rank)*np.sqrt(4*t*(1-t))))

def valid_rows(e,j):
    if type(j) is not int or not 0<=j<e['n']:raise ValueError('mark must lie inside the gap')
    a,b=e['yz']
    return max(0,a-4*(j+1),b-4*(e['n']-j)),min(len(e['rows'])-1,a+4*(j+1),b+4*(e['n']-j))

def fix(e,j,y):
    if e['std']<1.e-9:raise ValueError('no contrast, trace manually')
    if type(y) not in (int,float) or not np.isfinite(y):raise ValueError('a finite numeric row is required')
    lo,hi=valid_rows(e,j)
    rows=e['rows']
    if y<rows[lo] or y>rows[hi]:raise ValueError('mark is outside the search corridor or slope limit')
    k=int(round((y-rows[0])*2.))
    if abs(rows[k]-y)>1e-8:raise ValueError('mark must lie on a half-pixel row')
    cost=(-.03*np.clip(e['bright'],-1.,1.)-.60*e['ridge']-.06*e['sim']*min(1.,e['q']/.6)
          +.002*e['prior']**2)
    # Preserve the incoming and outgoing slopes at the mark. Splitting the
    # image into two independent traces would lose that coupling.
    cost[j,:]=np.inf
    cost[j,k]=0.
    ix,_=_trace(cost,*e['yz'],e['d0'],e['d1'])
    if ix[j]!=k:raise ArithmeticError('mark lost in traceback')
    return rows[ix]

def prepare(image,left,right):
    e=energy(image,left,right)
    original=refine(e)
    return e,original,suggest(e,original)
