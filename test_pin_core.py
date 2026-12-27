"""Synthetic-only parity test. Run with python -B -m unittest test_pin_core."""
import json
from pathlib import Path
import subprocess
import unittest

import numpy as np

from bridge import _trace
from pin import prepare, fix, valid_rows
from refine import solve
from synthetic import generate

CORE = Path(__file__).resolve().with_name('pin-core.js')


def run(jobs):
    result = subprocess.run(['node', str(CORE)], input=json.dumps(jobs, allow_nan=False),
                            text=True, capture_output=True, check=True, timeout=30)
    return json.loads(result.stdout)


class TestPinCore(unittest.TestCase):
    def test_trace_and_fix(self):
        jobs = []
        expected = []
        for i, kind in enumerate(('smooth', 'bend', 'occluded', 'crowded')):
            for seed in (7301 + i, 9207 + i, 11893 + i):
                image, track, _ = generate(seed, kind)
                e, original, suggested = prepare(image, track[:12], track[-12:])
                _, _, cost = solve(e, (.03, .60, .06, .002))
                data = dict(cost=cost.tolist(), offset=float(e['rows'][0]),
                            ends=e['yz'].tolist(), slope=[float(e['d0']), float(e['d1'])])
                points = [[None, None]]
                answers = [original.y.tolist()]
                for j in (0, suggested, e['n']//2, e['n']-1):
                    lo, hi = valid_rows(e, j)
                    for k in (lo, (lo + hi)//2, hi):
                        y = float(e['rows'][k])
                        points.append([j, y])
                        answers.append(fix(e, j, y).tolist())
                jobs.append(dict(data=data, points=points))
                expected.append(answers)
        self.assertEqual(run(jobs), expected)

    def test_boundaries_and_ties(self):
        cost = np.zeros((7, 11))
        data = dict(cost=cost.tolist(), offset=2., ends=[5, 7], slope=[8., -4.])
        indices, _ = _trace(cost, *data['ends'], *data['slope'])
        cases = [dict(data=data, points=[[None,None],[1,2.25],[-1,3.],[7,3.],[0,2.],[6,2.]]),
                 dict(data=dict(data, ends=[0,10], cost=[[0.]*11]), points=[[None,None]]),
                 dict(data=dict(data, std=0.), points=[[3,4.]])]
        result = run(cases)
        self.assertEqual(result[0][0], (2.+indices*.5).tolist())
        for answer in result[0][1:] + result[1] + result[2]:
            self.assertEqual(answer, {'error': 'RangeError'})


if __name__ == '__main__':
    unittest.main()
