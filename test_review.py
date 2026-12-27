"""Exercise local HTML creation with generated data only. No browser or scan needed."""
import contextlib
import csv
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import example
import pin
import review
from refine import solve
from synthetic import generate

try:
    import zarr
except ImportError:
    zarr = None


class TestReview(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def run_cli(self, out, *options):
        log = io.StringIO()
        args = ['review.py', str(out), *map(str, options)]
        with patch.object(sys, 'argv', args), contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            review.main()
        return log.getvalue()

    def read(self, file):
        text = file.read_text(encoding='utf8')
        self.assertNotIn('__CORE_JS__', text)
        self.assertNotIn('__MODEL_DATA__', text)
        self.assertIn('function pinPath(', text)
        self.assertIn("connect-src 'none'", text)
        self.assertNotIn('node:fs', text)
        self.assertNotIn('module.exports', text)
        self.assertNotRegex(text, r'(?i)<script\b[^>]*\bsrc\s*=')
        head = 'const data='
        self.assertEqual(text.count(head), 1)
        data, end = json.JSONDecoder().raw_decode(text, text.index(head) + len(head))
        self.assertEqual(text[end], ';')
        return data

    def test_synthetic_cli_reproducible_and_oracle_limited_to_demo(self):
        first, repeat = self.root/'first.html', self.root/'repeat.html'
        self.run_cli(first, '--synthetic')
        self.run_cli(repeat, '--synthetic')
        self.assertEqual(first.read_bytes(), repeat.read_bytes())
        rows = self.read(first)
        self.assertEqual(len(rows), 4)
        fixtures = [('crowded', 37), ('occluded', 36), ('smooth', 2), ('bend', 101)]
        for item, (kind, seed) in zip(rows, fixtures):
            with self.subTest(kind=kind):
                img, y, _ = generate(seed, kind)
                e, original, j = pin.prepare(img, y[:12], y[-12:])
                self.assertEqual(item['kind'], kind)
                self.assertEqual(item['j'], j)
                self.assertEqual(item['truth'], y[12:-12].tolist())
                self.assertEqual(item['original'], original.y.tolist())
                self.assertEqual(item['mark'], round(float(y[j+12])*2)/2)
                self.assertEqual(item['expected'], pin.fix(e, j, item['mark']).tolist())
                self.assertEqual(item['expected'][j], item['mark'])

    def test_example_run_html_matches_existing_csv_and_no_hidden_data(self):
        folder = self.root/'example-run'
        example.demo(folder)
        target = self.root/'local.html'
        args = ['--source', folder/'example.npy', '--marks', folder/'marks.json',
                '--roi', 0, 0, 112, 80]
        note = self.run_cli(target, *args)
        self.assertIn('Keep local', note)
        self.assertNotIn(self.root.name, target.read_text(encoding='utf8'))
        item, = self.read(target)
        self.assertEqual(set(item), {'cost', 'offset', 'ends', 'slope', 'std', 'j', 'original',
                                     'pixels', 'left', 'right', 'axes', 'plane', 'index',
                                     'roi', 'flags', 'kind'})
        self.assertIsNone(item['kind'])
        self.assertIsNone(item['index'])
        self.assertEqual(item['roi'], [0, 0, 112, 80])
        with (folder/'proposal.csv').open(encoding='utf8', newline='') as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(item['original'], [float(v['y']) for v in rows])
        self.assertEqual(item['flags'], [bool(int(v['review'])) for v in rows])
        pixels = np.asarray(item['pixels'])
        self.assertEqual(pixels.shape, (112, 80))
        self.assertTrue(np.issubdtype(pixels.dtype, np.integer))
        self.assertEqual((pixels.min(), pixels.max()), (0, 255))
        saved = target.read_bytes()
        with self.assertRaises(FileExistsError):
            self.run_cli(target, *args)
        self.assertEqual(target.read_bytes(), saved)

    def fixture(self):
        img, y, _ = generate(7381, 'occluded')
        roi = (9, 13, 121, 93)
        field = np.full((131, 109), 7.0, dtype=np.float32)
        field[9:121, 13:93] = img
        marks = self.root/'two-flanks.json'
        marks.write_text(json.dumps({
            'left': [[13+x, 9+float(y[x])] for x in range(12)],
            'right': [[13+x, 9+float(y[x])] for x in range(68, 80)]}), encoding='utf8')
        return field, marks, roi

    def test_offset_window_only_costs_and_reachable_limits(self):
        field, marks, roi = self.fixture()
        file = self.root/'offset.npy'
        np.save(file, field)
        item, = review.real(file, marks, roi, None, 'yx', None)
        left, right = review.flanks(marks, roi)
        e, original, j = pin.prepare(field[9:121, 13:93], left, right)
        _, _, cost = solve(e, (.03, .60, .06, .002))
        self.assertEqual(item['cost'], cost.tolist())
        self.assertEqual(item['original'], original.y.tolist())
        self.assertEqual(item['offset'], e['rows'][0])
        self.assertEqual(item['slope'], [e['d0'], e['d1']])
        self.assertEqual(item['j'], j)
        self.assertEqual(item['ends'], e['yz'].tolist())
        self.assertEqual(item['left'], left.tolist())
        self.assertEqual(item['right'], right.tolist())
        for i in range(len(cost)):
            a, b = [k/2+item['offset'] for k in item['ends']]
            limits = [max(item['offset'], a-2*(i+1), b-2*(len(cost)-i)),
                      min(item['offset']+(len(cost[i])-1)/2, a+2*(i+1), b+2*(len(cost)-i))]
            self.assertEqual(limits, [e['rows'][k] for k in pin.valid_rows(e, i)])
            self.assertLessEqual(limits[0], item['original'][i])
            self.assertGreaterEqual(limits[1], item['original'][i])
        # Every value outside the requested window changes, including its border.
        cropped = field[9:121, 13:93].copy()
        field.fill(-700)
        field[9:121, 13:93] = cropped
        np.save(file, field.T)
        other, = review.real(file, marks, roi, 'xy', 'yx', None)
        self.assertEqual(other, dict(item, axes='xy'))

    @unittest.skipUnless(zarr is not None, 'optional Zarr dependency')
    def test_zarr_levels_and_axis_order(self):
        field, marks, roi = self.fixture()
        ref = self.root/'reference.npy'
        np.save(ref, field)
        original, = review.real(ref, marks, roi, None, 'yx', None)
        stack = np.stack([field*0, field, field*0]).transpose(2, 0, 1)
        for fmt in (2, 3):
            with self.subTest(format=fmt):
                group_dir = self.root/f'generated-{fmt}.ome.zarr'
                g = zarr.open_group(str(group_dir), mode='w', zarr_format=fmt)
                g.create_array('0', data=stack, chunks=(32, 1, 32))
                dst = self.root/f'level-{fmt}.html'
                args = ['--source', group_dir/'0', '--axes', 'xzy', '--plane', 'yx',
                        '--index', 1, '--roi', *roi, '--marks', marks]
                self.run_cli(dst, *args)
                item, = self.read(dst)
                self.assertEqual(item, dict(original, axes='xzy', index=1))
                with self.assertRaises(SystemExit):
                    self.run_cli(group_dir/'0'/'nested.html', *args)
                self.assertFalse((group_dir/'0'/'nested.html').exists())

    def test_escaping_and_nonfinite_rejection(self):
        file = self.root/'text.html'
        label = '철자 </script> <글자> "quote" & slash\\'
        self.assertEqual(review.write(file, [{'name': label}]), file.stat().st_size)
        self.assertNotIn(label, file.read_text(encoding='utf8'))
        self.assertEqual(self.read(file), [{'name': label}])
        missing = self.root/'missing.html'
        with self.assertRaises(ValueError):
            review.write(missing, [{'cost': [[np.nan]]}])
        self.assertFalse(missing.exists())
        with self.assertRaises(ValueError):
            review.write(self.root/'wrong.txt', [])

    def test_source_boundaries_and_contrast(self):
        field, marks, roi = self.fixture()
        file = self.root/'sample.npy'
        np.save(file, field)
        dst = self.root/'bad.html'
        for expected, arguments in [
            (SystemExit, ['--synthetic', '--source', file]),
            (SystemExit, ['--source', file, '--roi', *roi]),
            (ValueError, ['--source', file, '--marks', marks, '--roi', 9, 13, 135, 93]),
            (ValueError, ['--source', file, '--marks', marks, '--roi', *roi, '--index', 0]),
            (ValueError, ['--source', file, '--marks', marks, '--roi', *roi, '--plane', 'yy'])]:
            with self.subTest(args=arguments), self.assertRaises(expected):
                self.run_cli(dst, *arguments)
            self.assertFalse(dst.exists())
        np.save(file, field*0)
        with self.assertRaisesRegex(ValueError, 'no contrast'):
            review.real(file, marks, roi, None, 'yx', None)
        data = json.loads(marks.read_text(encoding='utf8'))
        data['truth'] = [0]*56
        marks.write_text(json.dumps(data), encoding='utf8')
        with self.assertRaisesRegex(ValueError, 'only left and right'):
            review.real(file, marks, roi, None, 'yx', None)


if __name__ == '__main__':
    unittest.main()
