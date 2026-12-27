"""Create an offline one-point editor. A real-data HTML contains private pixels and costs.
Open locally in a current browser. Never forward a real-data file without permission.
"""
from pathlib import Path
import argparse, json
import numpy as np
from pin import prepare,fix
from annotate import open_array,flanks,window,local
from synthetic import generate
D=Path(__file__).resolve().parent

def block(image,left,right,roi,axes,plane,index,name=None,truth=None):
    e,p,k=prepare(image,left,right)
    if k is None:raise ValueError('no contrast, inspect by hand')
    cost=(-.03*np.clip(e['bright'],-1.,1.)-.60*e['ridge']-.06*e['sim']*min(1.,e['q']/.6)
          +.002*e['prior']**2)
    a,b=np.percentile(image,[1,99])
    if a>=b:a,b=np.min(image),np.max(image)
    pixels=np.rint(np.clip((image.astype(float)-a)/(b-a),0,1)*255).astype('uint8')
    d=dict(cost=cost.tolist(),offset=float(e['rows'][0]),ends=e['yz'].tolist(),
           slope=[float(e['d0']),float(e['d1'])],std=float(e['std']),j=k,
           original=p.y.tolist(),pixels=pixels.tolist(),left=left.tolist(),right=right.tolist(),
           axes=axes,plane=plane,index=index,roi=list(roi),flags=p.review.tolist(),kind=name)
    if truth is not None:
        reference=truth[len(left):-len(right)]
        y0=round(float(reference[k])*2)/2
        d.update(truth=reference.tolist(),mark=y0,expected=fix(e,k,y0).tolist())
    return d

def demo():
    items=[]
    # Chosen to make the effect visible on a small screen. No measured scroll data here.
    for kind,seed in [('crowded',37),('occluded',36),('smooth',2),('bend',101)]:
        f,y,other=generate(seed,kind)
        items.append(block(f,y[:12],y[-12:],[0,0,*f.shape],'yx','yx',None,kind,y))
    return items

def real(source,marks,roi,axes,plane,index):
    a,b=flanks(marks,roi)
    ar,ch=open_array(source)
    f,axes=window(ar,ch,axes,plane,index,roi)
    return [block(f,a,b,roi,axes,plane,index)]

def write(path,data):
    dst=local(path)
    if dst.suffix.lower()!='.html':raise ValueError('use an .html filename')
    raw=json.dumps(data,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')
    core=(D/'pin-core.js').read_text(encoding='utf8').split('  if (typeof module ===')[0]+'\n})(globalThis);'
    txt=(D/'review-template.html').read_text(encoding='utf8')
    assert txt.count('__MODEL_DATA__')==1 and txt.count('__CORE_JS__')==1
    txt=txt.replace('__CORE_JS__',core).replace('__MODEL_DATA__',raw)
    with dst.open('x',encoding='utf8',newline='\n') as out:out.write(txt)
    return dst.stat().st_size

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output');p.add_argument('--source');p.add_argument('--marks')
    p.add_argument('--roi',type=int,nargs=4)
    p.add_argument('--axes');p.add_argument('--plane');p.add_argument('--index',type=int)
    p.add_argument('--synthetic',action='store_true')
    x=p.parse_args()
    if x.synthetic:
        if any(k is not None for k in [x.source,x.marks,x.roi,x.index,x.axes,x.plane]):p.error('choose either --synthetic or input files')
        data=demo()
    else:
        if not all([x.source,x.marks,x.roi]):p.error('provide --source, --marks and --roi')
        if local(x.output).is_relative_to(local(x.source)):p.error('choose a new path outside the source')
        data=real(x.source,x.marks,x.roi,x.axes,x.plane or 'yx',x.index)
    print('Synthetic example' if x.synthetic else 'Contains source pixels. Keep local.',write(x.output,data),'bytes')
if __name__=='__main__':main()
