"""Offline E14 coverage tests using fake prompts and worker receipts."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import e14_coverage as audit


class CoverageTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.pairs = []

    def add(self, text, valid, n=19904, route='native', case='heldout', warm=False, hit=True, chunks=4):
        name = f'private-{len(self.pairs)}'
        order = 'forward' if case == 'standard' else 'reverse'
        folder = self.root/order/'A-service'
        (folder/name).mkdir(parents=True)
        (folder/'policy.json').write_text('{"19904": {"chunks": 4}}')
        (folder/'sp.json').write_text('{"valid": [39777, 39804]}')
        (folder/name/'request.json').write_text(json.dumps({'fields': {'prompt': text}}))
        self.pairs.append(dict(name=name, order=order, case=case, warmup=warm,
                               hit=hit, chunks=chunks, sp_transport=route, sp_valid=valid,
                               tokens_per_rank=n, api_s_base=35, api_s_test=31, digest='fakehash'))

    def run_audit(self):
        with (self.root/'e14-pairs.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(self.pairs[0]))
            writer.writeheader()
            writer.writerows(self.pairs)
        return audit.analyze(self.root, len)

    def test_actual_routes_and_holdout_errors(self):
        self.add('warm-secret', 39000, case='standard', warm=True)
        self.add('secret0', 39777, case='standard', route='ce')
        self.add('a'*34, 39804, route='ce')
        self.add('b'*38, 39808)
        self.add('c'*39, 39809, n=19936, hit=False, chunks=1)
        self.add('d'*38, 39809, n=19936, hit=False, chunks=1)
        self.add('e'*33, 39804)  # Eligible length, but some other guard forced native.
        self.pairs[-1].update(api_s_base=40, api_s_test=42)
        standard, _, heldout, small, large = self.run_audit()
        self.assertEqual((standard['requests'], standard['valid_misses']), (1, 0))
        self.assertEqual((heldout['requests'], heldout['valid_misses'], heldout['rows_misses']), (5, 2, 1))
        self.assertEqual((heldout['tp_hits'], heldout['tp_split'], heldout['sp_ce']), (3, 3, 1))
        self.assertAlmostEqual(heldout['saved_pct'], 100*(1-166/180), places=4)
        self.assertEqual((small['sp_valid_fallback'], small['sp_other_fallback']), (1, 1))
        self.assertEqual((large['sp_rows_fallback'], large['requests']), (2, 2))
        with (self.root/'e14-lengths.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertTrue(all(r['fixed_rows'] == '39770' for r in rows))
        self.assertEqual([r['predicted_per_rank'] for r in rows[2:5]], ['19904', '19936', '19904'])
        self.assertEqual(rows[4]['tp_status'], 'uncached_rows')
        for name in ('lengths', 'coverage'):
            contents = (self.root/f'e14-{name}.csv').read_text()
            for private in ('private-', 'secret', 'aaaaa', 'fakehash', 'A-service'):
                self.assertNotIn(private, contents)

    def test_heldout_prompts_are_disjoint(self):
        self.add('seen', 39777, case='standard')
        self.add('seen', 39777)
        with self.assertRaisesRegex(ValueError, 'disjoint'):
            self.run_audit()

    def test_bad_pair_cannot_be_silently_counted(self):
        self.add('seen', 39777, case='standard')
        self.add('novel', 39778)
        for key, value in (('name', '../escape'), ('hit', 'no'), ('api_s_base', 'nan'),
                           ('sp_valid', '40000'), ('sp_transport', 'unknown')):
            old = self.pairs[-1][key]
            self.pairs[-1][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.run_audit()
            self.pairs[-1][key] = old


if __name__ == '__main__':
    unittest.main()
