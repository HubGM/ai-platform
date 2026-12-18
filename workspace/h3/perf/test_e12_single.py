"""E12.2 offline schedule, precision, budget and evidence checks."""
from collections import Counter
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import e12_single as single


def records():
    return [dict(valid=v,
                 trials=[[dict(first=h, cuda_ms=50+h+i) for h in single.probe.trial_order(single.FIRST, i)]
                         for i in range(single.ITERS)],
                 before={str(h): [0]*14 for h in single.FIRST},
                 after={str(h): [0]*14 for h in single.FIRST},
                 kernels={str(h): ['cudnn_sdpa'] for h in single.FIRST})
            for v in single.VALID]


class SingleTest(unittest.TestCase):
    def test_shapes_and_balance(self):
        self.assertEqual(single.SHAPE, single.probe.SHAPE)
        self.assertEqual(single.VALID, (39777, 39804))
        self.assertEqual(single.groups(14), (14,))
        for h in range(1, 14):
            self.assertEqual(single.groups(h), (h, 14-h))
        for h in (-1, 0, 15, 4.0, True):
            with self.assertRaises(ValueError):
                single.groups(h)
        schedule = [single.probe.trial_order(single.FIRST, i) for i in range(single.ITERS)]
        for col in zip(*schedule, strict=True):
            self.assertEqual(Counter(col), Counter({h:2 for h in range(1, 15)}))

    def test_scheduling_model(self):
        self.assertEqual(single.e5_budget(14), 0)
        self.assertEqual(max(single.FIRST, key=single.e5_budget), 3)
        # Compare to the original two-stream E5 model in seconds per 200 calls.
        for h, seconds in ((1, .753), (3, 1.921), (4, 1.818), (7, 1.508), (11, 1.095), (13, .842)):
            self.assertAlmostEqual(single.e5_budget(h)*.2, seconds, delta=.001)

    def test_per_head_bitwise_and_paired_summary(self):
        data = records()
        data[0]['before']['3'][-1] = 5
        data[1]['after']['11'][0] = 1
        rows, raw = single.summarize(data)
        self.assertEqual((len(rows), len(raw)), (28, 784))
        self.assertEqual([(r['valid'], r['first'], r['max_differing']) for r in rows if not r['exact']],
                         [(39777, 3, 5), (39804, 11, 1)])
        for r in rows:
            self.assertEqual(r['paired_extra_ms'], r['first']-14)
            self.assertEqual(r['first']+r['second'], 14)
            self.assertAlmostEqual(r['e5_ideal_ms']-r['paired_extra_ms'], r['e5_margin_ms'])

    def test_reject_incomplete_or_invalid_results(self):
        for issue in ('length','schedule','backend','missing','nan','reference','width','negative'):
            cases = records()
            c = cases[1]
            if issue == 'length':
                c['valid'] = cases[0]['valid']
            elif issue == 'schedule':
                c['trials'][0].reverse()
            elif issue == 'backend':
                c['kernels']['7'] = ['unrelated']
            elif issue == 'missing':
                c['trials'].pop()
            elif issue == 'nan':
                c['trials'][3][0]['cuda_ms'] = float('nan')
            elif issue == 'reference':
                c['after']['14'][0] = 1
            elif issue == 'width':
                c['after']['11'].pop()
            else:
                c['before']['4'][0] = -1
            with self.subTest(issue=issue), self.assertRaises(ValueError):
                single.summarize(cases)

    def test_busy_gpu_cannot_launch(self):
        with (TemporaryDirectory() as tmp,
              patch.object(single.e11_tune, 'OUTPUT', Path(tmp)),
              patch.object(single.e11_tune, 'locked', return_value=[3]) as lock,
              patch.object(single.os, 'umask'), patch('builtins.print'),
              patch.dict(single.os.environ, {'FLASHINFER_WORKSPACE_BASE': tmp}),
              patch.object(sys, 'argv', ['probe', '--gpu', '0']),
              patch.object(single.subprocess, 'run', side_effect=subprocess.CalledProcessError(1, 'busy')) as sub,
              self.assertRaises(subprocess.CalledProcessError)):
            single.main()
        lock.assert_called_once()
        sub.assert_called_once()
        self.assertEqual(sub.call_args.args[0][-2:], ['--gpus', '0'])
        self.assertEqual(sub.call_args.kwargs['env']['CUDA_VISIBLE_DEVICES'], '0')
