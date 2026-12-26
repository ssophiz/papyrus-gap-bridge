"""Read a fixed subset of Scroll 1 for non-commercial offline experiments.
EduceLab-Scrolls / Vesuvius Challenge. See SOURCES.md before running.
"""
from pathlib import Path
import urllib.request as u,struct,zlib,hashlib,json,sys,concurrent.futures as cf,re
D=Path(__file__).resolve().parent
ROOT=D/'data'
URL='https://dl.ash2txt.org/full-scrolls/Scroll1/PHercParis4.volpkg/volumetric-instance-labels/instance-labels-harmonized.zip'
SIZE=1471506784
START=1471474505
DEV=['01744_02768_04048','01744_02512_05072','01744_02512_02768','01744_02000_04304','01744_02256_04816']
TEST=['00064_02664_04304','00768_02152_03536','01024_02152_04304','02256_02512_04816','02256_02000_02000','07376_03024_04048','07632_03024_04304','08400_04304_03024','08656_04304_04048','09168_02512_02768','10192_04048_03536','10192_03024_02768','10192_04560_03792','10448_02512_02512','10448_04048_03280']
def get(a,b):
    req=u.Request(URL,headers={'Range':f'bytes={a}-{b-1}','User-Agent':'Scroll1 research / byte-range only'})
    with u.urlopen(req,timeout=80) as f:
        if f.status!=206 or f.getheader('Content-Range')!=f'bytes {a}-{b-1}/{SIZE}':raise ValueError('Need partial range support')
        data=f.read(b-a+1)
        if len(data)!=b-a:raise ValueError('truncated range')
        return data
def catalog():
    data=get(START,SIZE)
    entries={}
    i=0
    while data[i:i+4]==b'PK\x01\x02':
        a=struct.unpack_from('<4s6H3I5H2I',data,i)
        name=data[i+46:i+46+a[10]].decode()
        i+=46+sum(a[10:13])
        base=name.split('/')[-1]
        if name.endswith('.nrrd'):
            assert re.fullmatch(r'\d{5}_\d{5}_\d{5}_(volume|mask)\.nrrd',base) and a[4]==8
            assert base not in entries and 0<a[9]<48_000_000
            entries[base]=(a[-1],a[8],a[9],a[7])
    assert len(entries)==160 and len(set(DEV+TEST))==20
    return entries
def readpair(name):
    keys=[name+'_'+k+'.nrrd' for k in ['volume','mask']]
    def matches(k):
        path=ROOT/k
        return path.is_file() and path.stat().st_size==index[k][2] and zlib.crc32(path.read_bytes())==index[k][3]
    if not all(matches(k) for k in keys):
        start=min(index[k][0] for k in keys)
        end=max(index[k][0]+index[k][1] for k in keys)+512
        if end-start>=60_000_000:raise ValueError('unexpected gap')
        data=get(start,min(end,START))
        for k in keys:
            off,n,raw,crc=index[k]
            t=off-start
            assert data[t:t+4]==b'PK\x03\x04'
            size,extra=struct.unpack_from('<HH',data,t+26)
            assert data[t+30:t+30+size].decode().endswith('/'+k)
            t+=30+size+extra
            val=zlib.decompressobj(-15).decompress(data[t:t+n],raw+1)
            assert len(val)==raw and zlib.crc32(val)==crc and val.startswith(b'NRRD')
            if not matches(k):
                dst=ROOT/k
                with dst.open('xb') as f:f.write(val)
    return {k:hashlib.sha256((ROOT/k).read_bytes()).hexdigest() for k in keys}
if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    index=catalog()
    plan={'source':URL,'dev':DEV,'holdout':TEST,'files':{k:v for k,v in index.items() if k[:17] in DEV+TEST}}
    assert len(plan['files'])==40 and sum(v[1] for v in plan['files'].values())<500_000_000
    meta=D/'subset.json'
    if meta.exists():assert json.loads(meta.read_bytes())==json.loads(json.dumps(plan))
    else:meta.write_text(json.dumps(plan,indent=2),encoding='utf8')
    group=sys.argv[1]
    names={'dev':DEV,'holdout':TEST}[group]
    results={}
    with cf.ThreadPoolExecutor(max_workers=3) as pool:
        jobs=[pool.submit(readpair,n) for n in names]
        for f in cf.as_completed(jobs):
            t=f.result()
            print(list(t)[0],flush=True)
            results.update(t)
    (D/(group+'-hash.json')).write_text(json.dumps(results,indent=2,sort_keys=True),encoding='utf8')
    print('verified bytes',sum(index[k][2] for k in results))
