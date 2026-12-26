"""Read only the attached 256-cubed NRRDs specified in subset.json.
Use NRRD index order (fastest axis first). No orientation inferred from wall labels.
"""
from pathlib import Path
import numpy as np
import gzip,io,hashlib,json
from fetch import D,ROOT
def get(name,kind,approved):
    key=name+'_'+kind+'.nrrd'
    data=(ROOT/key).read_bytes()
    if hashlib.sha256(data).hexdigest()!=approved[key]:raise ValueError(key)
    head,payload=data.split(b'\n\n',1)
    info=dict(s.split(': ',1) for s in head.decode().splitlines() if ': ' in s and not s.startswith('#'))
    dt={'unsigned char':'u1','uint8':'u1','uint16':'<u2','unsigned short':'<u2'}[info['type']]
    if info['encoding']!='gzip' or info['sizes']!='256 256 256' or info.get('endian','little')!='little':
        raise ValueError('unsupported NRRD')
    with gzip.GzipFile(fileobj=io.BytesIO(payload)) as z:
        a=np.frombuffer(z.read(np.dtype(dt).itemsize*256**3+1),dtype=dt)
    return a.reshape((256,)*3,order='F')
def cube(name,group):
    hashes=json.loads((D/(group+'-hash.json')).read_bytes())
    return get(name,'volume',hashes),get(name,'mask',hashes)
