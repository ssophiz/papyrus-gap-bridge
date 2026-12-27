"""Plot per-cube changes after reproducing the original study. No source identifiers."""
from collections import defaultdict
from pathlib import Path
import argparse
import json
import math
from statistics import fmean

def make(source):
    items = json.loads((source/'holdout-metrics.json').read_bytes())['rows']
    aggregate = json.loads(Path(__file__).with_name('aggregate.json').read_bytes())['all']
    groups = defaultdict(list)
    for entry in items:
        scores = entry['results']
        groups[entry['name']].append(scores['brightness']['mae'] - scores['restore']['mae'])
    values = sorted([fmean(group) for group in groups.values()], reverse=True)
    expected = aggregate['mean']['brightness']['mae'] - aggregate['mean']['restore']['mae']
    if (len(items) != 554 or len(groups) != 15 or sum(v>0 for v in values) != 10
            or not math.isclose(fmean(values),expected,abs_tol=1e-9)):
        raise ValueError('Expected the reproduced 554-path holdout and published aggregate.')
    draw=['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="388" viewBox="0 0 960 388" role="img">',
          '<title>Change in mean absolute row error for all 15 holdout cubes</title>',
          '<desc>Ten cubes improved, five worsened. Overall error fell 9.45 percent. Data from EduceLab-Scrolls via Vesuvius Challenge.</desc>',
          '<rect width="960" height="388" rx="10" fill="#f3f2e9"/>',
          '<g font-family="Arial, sans-serif" fill="#153936">']
    def label(x,y,text,size=16,bold=400,anchor='start',color='#153936'):
        draw.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{bold}" text-anchor="{anchor}" fill="{color}">{text}</text>')
    label(35,38,'SCROLL 1    /    554 HELD-OUT PATHS',15,700)
    label(35,80,'The bridge reduced error in 10 of 15 regions',30,700)
    label(35,110,'One bar per cube, ordered by reduction in mean absolute row error (pixels).',18)
    draw.append('<path d="M34 268 H926" stroke="#718981"/>')
    for i,v in enumerate(values):
        x = 61+60*i
        h = round(abs(v)*260,2)
        color = '#06766a' if v>0 else '#ad4623'
        start = round(268-h,2) if v>0 else 268
        draw.append(f'<rect x="{x-18}" y="{start}" width="36" height="{h}" fill="{color}"/>')
        label(x,round(start-9 if v>0 else start+h+19,2),f'{v:+.3f}',14,700,'middle',color)
    label(35,346,'Positive values favor the combined path. Negative values favor brightness alone.',17,700)
    label(35,372,'Each cube has equal weight. Data from EduceLab-Scrolls via the Vesuvius Challenge.',15,400,color='#46625f')
    return '\n'.join(draw+['</g></svg>',''])

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    options=parser.parse_args()
    if options.output.suffix.lower()!='.svg':
        parser.error('Choose a new SVG file')
    result=make(Path(__file__).resolve().parent)
    with options.output.open('x',encoding='utf-8',newline='\n') as f:
        f.write(result)
