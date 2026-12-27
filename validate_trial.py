"""Read-only local audit of the prospective trial. See SOURCES.md for terms.

Only the sample selector and prediction methods are shared with the original
trial. Decoding, column indexing, label extraction, scoring and grouping are
reconstructed here. Never print source identifiers or write individual records.
"""
import os
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'

from collections import Counter
import gzip
from hashlib import sha256
import json
from math import fsum, isfinite
from pathlib import Path
import sys

import numpy as np
from evaluate import samples
from fetch import DEV, TEST
from pin import prepare, fix

HERE = Path(__file__).resolve().parent
METHODS = ('auto', 'middle', 'suggested', 'up1', 'down1')
SIZES = ('all', '28', '56')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(name):
    return json.loads((HERE / name).read_bytes())


def check_cohort(plan, source):
    fresh = plan['new_cubes']
    old = [*DEV, *TEST]
    require(len(fresh) == 12 and len(old) == 20, 'cohort size')
    require(source['keys'] == fresh, 'sample roster')
    require(set(source['files']) == {
        f'{name}_{kind}.nrrd' for name in fresh for kind in ('mask', 'volume')
    }, 'input manifest')
    tested = 0
    prior = old.copy()
    for name in fresh:
        start = list(map(int, name.split('_')))
        for other in prior:
            prev = list(map(int, other.split('_')))
            require(len(start) == len(prev) == 3, 'invalid cube origin')
            disjoint = any(a + 256 <= b or b + 256 <= a for a, b in zip(start, prev))
            require(disjoint, 'intersecting trial cubes')
            tested += 1
        prior.append(name)
    require(tested == 240 + 66, 'pair count')


def decode(filename, hashes, encodings):
    blob = (HERE / 'trial-input' / filename).read_bytes()
    require(sha256(blob).hexdigest() == hashes[filename], 'input digest mismatch')
    header, payload = blob.split(b'\n\n', 1)
    lines = header.decode('ascii').splitlines()
    require(lines[0].startswith('NRRD'), 'missing NRRD header')
    fields = {}
    for line in lines[1:]:
        if line and line[0] != '#' and ':' in line:
            k, v = line.split(':', 1)
            fields[k.strip()] = v.strip()
    require(fields['sizes'].split() == ['256'] * 3 and fields['dimension'] == '3',
            'unexpected dimensions')
    require(fields.get('endian', 'little') == 'little', 'unexpected endianness')
    encoding = fields['encoding']
    require(encoding in ('raw', 'gzip'), 'unsupported encoding')
    encodings[encoding] += 1
    typ = np.dtype({'unsigned char': '|u1', 'uint8': '|u1',
                    'unsigned short': '<u2', 'uint16': '<u2'}[fields['type']])
    buf = payload if encoding == 'raw' else gzip.decompress(payload)
    require(len(buf) == typ.itemsize * 256**3, 'wrong decoded byte count')
    # C-order means the file's first (fast) index is the last array index.
    return np.frombuffer(buf, dtype=typ).reshape(256, 256, 256)


def get_columns(a, meta):
    start = int(meta['x'])
    stop = start + 24 + int(meta['span'])
    z = int(meta['z'])
    if meta['trans']:
        return a[:, start:stop, z].T
    return a[start:stop, :, z]


def score_path(path, columns, label, centers, included, rejected):
    n = len(centers)
    require(len(path) == n and all(isfinite(y) and 0 <= y <= 255 for y in path),
            'invalid trace')
    observed = [int(col[round(float(y))]) for col, y in zip(columns, path)]
    errors = [abs(float(y)-z) for y, z in zip(path, centers)]
    hits = [v == label for v in observed]
    return dict(full_mae=fsum(errors)/n, full_on=sum(hits)/n,
                rest_mae=fsum(errors[i] for i in included)/len(included),
                rest_on=sum(hits[i] for i in included)/len(included),
                jump=any(v != 0 and v != label for v in observed),
                rejected=rejected)


def batch(name, hashes, counts):
    ct = decode(name + '_volume.nrrd', hashes, counts)
    ann = decode(name + '_mask.nrrd', hashes, counts)
    output = []
    for meta, known_center, known_mask in samples(ann.transpose(2, 1, 0), name):
        n, label = int(meta['span']), int(meta['label'])
        require(n in (28, 56) and label > 0, 'unknown trial stratum')
        cols = get_columns(ann, meta)
        require(np.array_equal(known_mask.T, cols), 'label orientation mismatch')
        # A contiguous run's arithmetic mean equals its center. Derive from
        # all contributing pixels, not the two extrema used by evaluate.score.
        ys = []
        for col in cols:
            rows = np.flatnonzero(col == label)
            require(len(rows) and all(np.diff(rows) == 1), 'nonunique target')
            ys.append(float(rows.mean()))
        require(np.array_equal(ys, known_center), 'reference centers differ')
        left, right = np.array(ys[:12]), np.array(ys[-12:])
        e, original, j = prepare(get_columns(ct, meta).T.astype(float), left, right)
        mid = n//2
        if j is None:
            j = mid
        require(0 <= j < n, 'invalid recommendation')
        # Construct the exclusion as a set union. Overlapping neighborhoods
        # contribute only once. Use exactly the same columns for all methods.
        excluded = {i for center in (mid, j)
                    for i in range(max(0, center-2), min(n, center+3))}
        included = sorted(set(range(n)) - excluded)
        require(included == [k for k in range(n)
                             if k not in range(mid-2, mid+3) and k not in range(j-2, j+3)],
                'exclusion mismatch')
        require(5 <= len(excluded) <= 10 and len(included) >= n-10, 'exclusion size')
        counts['removed'] += len(excluded)
        counts['retained'] += len(included)
        counts['paths'] += 1
        gap = ys[12:-12]
        methods = {}
        for mode, at, offset in (('auto', None, 0), ('middle', mid, 0),
                                 ('suggested', j, 0), ('up1', j, -1), ('down1', j, 1)):
            prediction, rejected = original.y, False
            if at is not None:
                mark = gap[at] + offset
                # Independent acceptance test in physical row units.
                allowed = (e['std'] >= 1e-9 and e['rows'][0] <= mark <= e['rows'][-1]
                           and abs(mark-left[-1]) <= 2*(at+1)
                           and abs(mark-right[0]) <= 2*(n-at)
                           and 2*mark == round(2*mark))
                try:
                    prediction = fix(e, at, mark)
                except ValueError:
                    rejected = True
                require(allowed == (not rejected), 'mark acceptance mismatch')
                require(rejected or prediction[at] == mark, 'required mark missed')
            result = score_path(prediction, cols[12:-12], label, gap, included, rejected)
            if rejected:
                require(all(v == methods['auto'][k] for k, v in result.items() if k != 'rejected'),
                        'rejected mark changed the estimate')
            methods[mode] = result
        output.append((n, methods))
    return output


def estimate(runs, size):
    groups = [[m for n, m in cube if size == 'all' or str(n) == size] for cube in runs]
    groups = [g for g in groups if g]
    population = sum(map(len, groups))
    def avg(g, mode, stat):
        return fsum(m[mode][stat] for m in g)/len(g)
    result = {}
    for mode in METHODS:
        stats = {stat: fsum(avg(g, mode, stat) for g in groups)/len(groups)
                 for stat in ('rest_mae', 'full_mae', 'rest_on', 'full_on')}
        changes = [avg(g, mode, 'rest_mae') - avg(g, 'auto', 'rest_mae') for g in groups]
        switches = Counter((m['auto']['jump'], m[mode]['jump']) for g in groups for m in g)
        rescued, introduced = switches[True,False], switches[False,True]
        stats.update(rejected=sum(m[mode]['rejected'] for g in groups for m in g),
                     jumps=switches[True,True]+introduced,
                     rescued=rescued, introduced=introduced,
                     better_cubes=sum(change < -1e-9 for change in changes),
                     worse_cubes=sum(change > 1e-9 for change in changes))
        result[mode] = stats
    return dict(cubes=len(groups), paths=population, methods=result)


def compare(actual, expected, errors):
    if isinstance(actual, dict):
        require(actual.keys() == expected.keys(), 'score keys')
        for key, val in actual.items():
            compare(val, expected[key], errors)
    else:
        error = abs(actual-expected)
        require(error <= (1e-12 if type(actual) is float else 0), 'aggregate mismatch')
        errors.append(error)


def main():
    plan, source = read('protocol.json'), read('trial-hashes.json')
    check_cohort(plan, source)
    for f, expected in plan['sha256'].items():
        require(sha256((HERE/f).read_bytes()).hexdigest() == expected, 'frozen file mismatch')
    counts = Counter()
    runs = [batch(name, source['files'], counts) for name in plan['new_cubes']]
    reconstructed = {size: estimate(runs, size) for size in SIZES}
    errors = []
    compare(reconstructed, read('scores-fresh.json'), errors)
    print('PASS fresh=12 disjoint_pairs=306', dict(counts),
          'statistics=', len(errors), 'max_error=', max(errors))
    for size, group in reconstructed.items():
        print(size, 'paths=', group['paths'], 'cubes=', group['cubes'],
              'rejected_by_method=', [group['methods'][m]['rejected'] for m in METHODS])


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        # Even on failure, never expose input names, locations or label values.
        print('Audit failed:', type(exc).__name__,
              'at audit line', exc.__traceback__.tb_next.tb_lineno if exc.__traceback__.tb_next else 0)
        sys.exit(1)
