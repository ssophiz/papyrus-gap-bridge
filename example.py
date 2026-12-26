"""A self-contained artificial example; no scan, network or account required."""
from pathlib import Path
import csv
import json
import argparse
import numpy as np
from synthetic import generate
from annotate import propose

def demo(folder):
    folder.mkdir(parents=True,exist_ok=False)
    scan,y,neighbors=generate(101,'bend')
    source=folder/'example.npy'
    np.save(source,scan,allow_pickle=False)
    marks=folder/'marks.json'
    output=folder/'proposal.csv'
    marks.write_text(json.dumps({'left':[[x,float(y[x])] for x in range(12)],
        'right':[[x,float(y[x])] for x in range(68,80)]},indent=2),encoding='utf8')
    count,flags,state=propose(source,marks,output,roi=[0,0,112,80])
    with output.open(encoding='utf8') as f:
        path=list(csv.DictReader(f))
    pred=np.array([float(row['y']) for row in path])
    assert len(pred)==count==56 and [int(row['x']) for row in path]==list(range(12,68))
    linear=np.linspace(y[11],y[68],58)[1:-1]
    low,high=np.min(neighbors),np.max(neighbors)
    def track(values,start,color,size=2,dash='none'):
        pts=' '.join(f'{44+11.5*(start+i):.2f},{109+201*(v-low)/(high-low):.2f}' for i,v in enumerate(values))
        return f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="{size}" stroke-dasharray="{dash}" stroke-linejoin="round"/>'
    error=lambda q:np.mean(np.abs(q-y[12:68]))
    print(f'Artificial gap, {count} proposed rows. {flags} flags. Straight line MAE {error(linear):.3f} vs proposal {error(pred):.3f} px.')
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="395" viewBox="0 0 1000 395" role="img" aria-label="Artificial bend with flanks and two centerline estimates">',
        '<rect width="1000" height="395" fill="#112c29"/>',
        '<g fill="#f4eedf" font-family="sans-serif"><text x="44" y="40" font-size="21">Following one sheet through a gap</text>',
        '<text x="44" y="70" font-size="15" fill="#b0ccc5">Synthetic example   /   12 observed columns on each side   /   56 hidden columns</text>',
        '<rect x="176" y="91" width="644" height="235" fill="#193934"/>']
    svg.extend(track(q,0,'#42645c') for q in neighbors)
    svg.extend([track(y,0,'#c7afe7',4),track(linear,12,'#ffb449',3,'6 4'),track(pred,12,'#42eabc',2.5),
                track(y[:12],0,'#ffffff',4),track(y[68:],68,'#ffffff',4)])
    for x,c,t in [(44,'#ffffff','Known flanks'),(245,'#c7afe7','Hidden truth'),(430,'#ffb449',f'Line    {error(linear):.2f} px MAE'),(680,'#42eabc',f'Proposal    {error(pred):.2f} px MAE')]:
        svg.append(f'<path d="M{x} 361h22" stroke="{c}" stroke-width="4"/><text x="{x+31}" y="366" font-size="15">{t}</text>')
    svg.append('</g></svg>')
    (folder/'example.svg').write_text('\n'.join(svg),encoding='utf8',newline='\n')
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder',type=Path)
    demo(ap.parse_args().folder)
