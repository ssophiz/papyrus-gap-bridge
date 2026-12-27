"""Input-only compatibility amendment. The fixed cohort contains one raw NRRD.
Do not alter the protocol, inference code, selection, or scoring function.
"""
import numpy as np
import hashlib,json,section,trial
from pathlib import Path
plain=section.get

def compatible(name,kind,approved):
    key=name+'_'+kind+'.nrrd'
    p=section.ROOT/key
    with p.open('rb') as f:
        marker=f.read(4096).split(b'\n\n',1)[0].splitlines()
    if b'encoding: raw' not in marker:return plain(name,kind,approved)
    b=p.read_bytes()
    if hashlib.sha256(b).hexdigest()!=approved[key]:raise ValueError('hash mismatch')
    header,data=b.split(b'\n\n',1)
    if not header.startswith(b'NRRD') or len(data)!=2*256**3:raise ValueError('unrecognized size')
    fields=dict(t.split(b': ',1) for t in header.splitlines() if b': ' in t and not t.startswith(b'#'))
    if any(fields[k]!=v for k,v in [(b'type',b'uint16'),(b'encoding',b'raw'),(b'sizes',b'256 256 256'),
                                    (b'endian',b'little'),(b'dimension',b'3')]):raise ValueError('unsupported raw format')
    return np.frombuffer(data,dtype='<u2').reshape((256,)*3,order='F')
if __name__=='__main__':
    if not __debug__ or trial.freeze()!=json.loads((trial.D/'protocol.json').read_bytes())['sha256']:raise ValueError('protocol mismatch')
    section.get=compatible
    trial.run('fresh')
