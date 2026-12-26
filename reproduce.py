"""Run the published study locally using data already obtained from the original source.
No download. Refuse to replace existing experiment results.
"""
import json,hashlib,math
from concurrent.futures import ProcessPoolExecutor
from evaluate import D,DEV,TEST,digest,one,summary
from check_paths import verify

def main():
    lock=json.loads((D/'frozen.json').read_bytes())
    for name in ['evaluate.py','section.py','bridge.py','refine.py','fetch.py','subset.json','dev-hash.json','holdout-hash.json']:
        if not (D/name).is_file():raise RuntimeError('See README for data preparation. Missing '+name)
        if digest(D/name)!=lock['sha'][name] and name in ('subset.json','dev-hash.json','holdout-hash.json'):
            # The original run serialized these three generated JSON manifests
            # on Windows. Only normalize if the entire result matches the pin.
            data=(D/name).read_bytes().replace(b'\r\n',b'\n').replace(b'\n',b'\r\n')
            if hashlib.sha256(data).hexdigest()==lock['sha'][name]:(D/name).write_bytes(data)
        if digest(D/name)!=lock['sha'][name]:raise RuntimeError('Unexpected input hash '+name)
    files=[D/(group+'-metrics.json') for group in ('dev','holdout')]
    if any(f.exists() for f in files):raise FileExistsError('Run from a clean copy or recheck with check_paths.py both')
    for group,names,path in zip(['dev','holdout'],[DEV,TEST],files):
        with ProcessPoolExecutor(max_workers=4) as pool:
            rows=sum(pool.map(one,names,[group]*len(names)),[])
        with path.open('x',encoding='utf8') as f:
            json.dump({'group':group,'rows':rows,'summary':summary(rows)},f)
        result=verify(group)
        print(group,'cases',len(rows),'verified')
        if group=='holdout':
            for key,subset in [('all',rows),('28',[r for r in rows if r['span']==28]),('56',[r for r in rows if r['span']==56])]:
                print('Gap',key,'windows',len(subset))
                parts=[summary([r for r in subset if r['name']==name]) for name in names]
                ref=json.loads((D/'aggregate.json').read_bytes())[key]
                for m in lock['methods']:
                    losses=[p[m]['mae'] for p in parts]
                    rate=sum(p[m]['any_other'] for p in parts)/len(parts)
                    avg=sum(losses)/len(parts)
                    count=sum(r['results'][m]['any_other'] for r in subset)
                    equal=all(math.isclose(v,ref['mean'][m][k],abs_tol=1e-10)
                              for k,v in [('mae',avg),('any_other',rate)]) and count==ref['other'][m]
                    print(f'{m:<12} {avg:.6f} px   {count} wrong-layer windows   {100*rate:.3f}% balanced   match={equal}')
                    if not equal:raise RuntimeError('Different result. Check environment and report discrepancy.')
            print('Unflagged paths with a wrong layer',result['clear_wrong_paths'])
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Use Python without -O')
    main()
