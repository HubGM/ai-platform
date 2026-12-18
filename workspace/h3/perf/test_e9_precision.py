from types import SimpleNamespace
import unittest

from e9_precision import LAYERS, checked_table, prefix, validate


class PrecisionTest(unittest.TestCase):
    def test_shape_and_prefix(self):
        for invalid in ([], [1], [33], [20000], [-32], [32, 32], [8992.0]):
            with self.assertRaises(ValueError):
                validate(invalid)
        validate([8992, 17344, 17376, 19904])
        rows = list(range(64))
        data = SimpleNamespace(a=rows, residual=rows, indices=rows)
        small = prefix(data, 32)
        self.assertEqual(small.indices, rows[:32])
        self.assertEqual(small.residual, rows[:32])
        self.assertEqual(small.a, rows[:32])
        self.assertEqual(data.a, rows)

    def test_incomplete_or_unsafe(self):
        rows = [dict(layer=layer, rank=rank, tokens=8992, single4_vs_serial=0, dual4_vs_serial=0)
                for layer in LAYERS for rank in range(4)]
        self.assertEqual(checked_table(rows[::-1], [8992]), rows)
        for invalid in (rows[:-1], rows[:-1]+rows[:1], [*rows[:-1], dict(rows[-1], dual4_vs_serial=1)]):
            with self.assertRaises(ValueError):
                checked_table(invalid, [8992])


class SelectionTest(unittest.TestCase):
    def test_rows_are_separate_and_precision_is_mandatory(self):
        from e9_review import review
        samples = []
        for shot in ('warm1', 'bowl', 'aerial'):
            for mode in ('default', 'dual4'):
                samples.append(dict(case='small', mode=mode, shot=shot, warmup=str(shot=='warm1'),
                                    width='896', height='512', frames='124', audio_samples='165600',
                                    api_s='15' if mode=='default' else '13', stage_s='14' if mode=='default' else '12',
                                    file_equal='True', video_equal='True', audio_equal='True', tokens_per_rank='8992'))
        checks = [dict(tokens=str(t), layer=l, rank=r, first_4='none', different_4=0, split_a=0,
                       split_skip=0, split_b=0, split_final=0, single4_vs_serial=0, dual4_vs_serial=0)
                  for l in LAYERS for r in range(4) for t in (8992, 9024)]
        self.assertEqual(review(samples, checks)[0]['next_trial'], 'dual4')
        for key, value in [('split_b', 1), ('first_4', 'fc1_shrink0')]:
            self.assertEqual(review(samples, [dict(checks[0], **{key:value}), *checks[1:]])[0]['next_trial'], 'native')
        with self.assertRaises(ValueError):
            review(samples, checks[1:])
        samples[1]['audio_equal'] = 'False'
        self.assertEqual(review(samples, checks)[0]['next_trial'], 'native')
        samples[1]['audio_equal'] = 'True'
        samples[-1]['tokens_per_rank'] = '9024'
        self.assertEqual([r['next_trial'] for r in review(samples, checks)], ['native', 'native'])
