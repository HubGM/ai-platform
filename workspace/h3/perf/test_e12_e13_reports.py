"""Recompute published E12/E13 metrics with the standard library, without server access."""
from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean, median, quantiles
import unittest


def rows(name):
    path = Path(__file__).resolve().parents[3] / 'docs' / 'h3' / (name + '.csv')
    with path.open(encoding='utf-8', newline='') as file:
        return list(csv.DictReader(file))


class PublishedMetrics(unittest.TestCase):
    def test_four_gpu_selection(self):
        for transport in ('nccl', 'ce'):
            prefix = 'E12-' + transport
            checks = rows(prefix + '-checks')
            self.assertEqual(len(checks), 528)
            self.assertTrue(all(r['differing'] == '0' and r['finite'] == 'True' for r in checks))
            trials = defaultdict(list)
            for r in rows(prefix + '-trials'):
                for layer in (r['layer'], 'all'):
                    trials[r['valid'], layer, r['name']].append(float(r['slowest_ms']))
            self.assertEqual(len(trials), 88)
            candidates = defaultdict(list)
            for r in rows(prefix + '-summary'):
                v, layer, name = r['valid'], r['layer'], r['name']
                times = trials[v, layer, name]
                self.assertEqual(len(times), 90 if layer == 'all' else 30)
                self.assertAlmostEqual(median(times), float(r['median_ms']))
                if r['candidate'] == 'True':
                    self.assertGreaterEqual(median(trials[v, layer, 'native']) - median(times), 3.21)
                    self.assertGreater(median(trials[v, layer, name.replace('overlap', 'serial')]), median(times))
                    self.assertGreater(float(r['trace_min_shared_ms']), 0)
                    if layer == 'all':
                        candidates[name].append(median(times))
            eligible = {name: mean(times) for name, times in candidates.items() if len(times) == 2}
            if transport == 'ce':
                self.assertEqual(min(eligible, key=eligible.get), 'overlap_7')
            else:
                self.assertFalse(eligible)

    def test_counterbalanced_replay(self):
        pairs = rows('E12-pairs')
        self.assertEqual(len(pairs), 8)
        for order in ('forward', 'reverse'):
            batch = [r for r in pairs if r['order'] == order]
            self.assertEqual({r['shot'] for r in batch}, {'warm1', 'bowl', 'keeper', 'aerial'})
            for r in batch:
                for mode in ('serial_', 'overlap_'):
                    self.assertTrue(all(r[mode + k + '_equal'] == 'True' for k in ('file', 'audio', 'video')))
                    self.assertEqual(int(r[mode + 'ssim_frames']), 124)
                    self.assertEqual(float(r[mode + 'ssim_min']), 1)
        hot = [r for r in pairs if r['warmup'] == 'False']
        self.assertEqual(len(hot), 6)
        for summary in rows('E12-summary'):
            metric = summary['metric']
            for mode in ('native', 'serial', 'overlap'):
                value = mean(float(r[mode + '_' + metric]) for r in hot)
                self.assertAlmostEqual(value, float(summary[mode]))
            for baseline in ('native', 'serial'):
                pct = 100 * (1 - float(summary['overlap']) / float(summary[baseline]))
                self.assertAlmostEqual(pct, float(summary['saved_vs_' + baseline + '_pct']))

    def test_service_routes_and_timings(self):
        samples = rows('E13-samples')
        self.assertEqual(len(samples), 24)
        routes = {'19904': ('4', 'True', 'ce'), '12128': ('2', 'True', 'native'),
                  '8992': ('1', 'True', 'native'), '7840': ('1', 'False', 'native')}
        for r in samples:
            self.assertEqual((r['chunks'], r['hit'], r['sp_transport']), routes[r['tokens_per_rank']])
            self.assertEqual(r['frames'], r['ssim_frames'])
            self.assertTrue(all(r[k + '_equal'] == 'True' for k in ('file', 'audio', 'video')))
        for summary in rows('E13-summary'):
            case = summary['case']
            hot = [r for r in samples if r['warmup'] == 'False' and case in ('all', r['case'])]
            self.assertEqual(len(hot), 20 if case == 'all' else 5)
            times = [float(r['api_s']) for r in hot]
            self.assertAlmostEqual(median(times), float(summary['api_s_p50']), places=5)
            p95 = quantiles(times, n=100, method='inclusive')[94]
            self.assertAlmostEqual(p95, float(summary['api_s_p95']), places=5)
            if case == 'all':
                span = float(hot[-1]['end_s']) - float(hot[0]['start_s'])
                self.assertAlmostEqual(3600 * len(hot) / span, float(summary['clips_per_hour']), places=3)
        cancel, = rows('E13-cancellation')
        self.assertEqual((cancel['outcome'], cancel['calls'], cancel['recovered']), ('aborted', '50', 'True'))


if __name__ == '__main__':
    unittest.main()
