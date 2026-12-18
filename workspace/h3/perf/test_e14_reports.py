"""Read-only, standard-library checks of the published E14 measurements."""
from collections import Counter, defaultdict
import csv
from pathlib import Path
from statistics import median
import sys
import unittest
from xml.etree import ElementTree

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import e14_figure

DOCS = Path(__file__).resolve().parents[3] / 'docs' / 'h3'


def read(name):
    with (DOCS/f'E14-{name}.csv').open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


class E14Published(unittest.TestCase):
    def test_paired_time_and_media(self):
        pairs = read('pairs')
        self.assertEqual(len(pairs),27)
        self.assertEqual(len({(p['order'],p['name']) for p in pairs}),27)
        self.assertEqual([r['variant'] for r in read('starts')],
                         ['A-default','A-service','A-service','A-default'])
        for p in pairs:
            self.assertEqual(p['warmup'],str(p['name']=='warm1'))
            self.assertTrue(all(p[k]=='True' for k in ('exact','file_equal','audio_equal','video_equal')))
            self.assertEqual((int(p['ssim_frames']),float(p['ssim_min'])),(124,1))
            self.assertEqual(int(p['calls']),200)
        hot = [p for p in pairs if p['warmup']=='False']
        self.assertEqual(Counter(p['case'] for p in hot),dict(standard=12,heldout=13))
        self.assertEqual([r['name'] for r in hot if r['order']=='forward' and r['case']=='standard'],
                         [r['name'] for r in reversed(hot) if r['order']=='reverse' and r['case']=='standard'])
        for row in read('summary'):
            subset = [p for p in hot if row['order'] in ('both',p['order']) and
                      row['group'] in ('all',p['case'],p['sp_transport'],
                                       'ce' if p['sp_transport']=='ce' else
                                       ('tp_only' if int(p['chunks'])>1 else 'fallback'))]
            self.assertEqual(int(row['n']),len(subset))
            for metric in ('api_s','stage_s','gpu_wh','gpu_seconds'):
                a,b = [sum(float(p[metric+'_'+v]) for p in subset) for v in ('base','test')]
                self.assertAlmostEqual(float(row[metric+'_saved_pct']),100*(1-b/a),places=4)
            self.assertEqual(int(row['api_s_wins']),sum(float(p['api_saved_s'])>0 for p in subset))
        src = e14_figure.render(pairs)
        ElementTree.fromstring(src)
        self.assertEqual((DOCS/'E14-latency.svg').read_text().strip(),src)

    def test_coverage_is_measured(self):
        pairs = read('pairs')
        samples = read('lengths')
        self.assertEqual({int(s['pair_index']) for s in samples},
                         {i for i,p in enumerate(pairs,1) if p['warmup']=='False'})
        for s in samples:
            pair = pairs[int(s['pair_index'])-1]
            for k in ('case','order','sp_transport','sp_valid','tokens_per_rank','hit','chunks'):
                self.assertEqual(s[k],pair[k])
            valid = int(s['prompt_tokens']) + int(s['fixed_rows'])
            self.assertEqual(valid-int(s['sp_valid']),int(s['valid_error']))
            self.assertEqual((valid+63)//64*32-int(s['tokens_per_rank']),int(s['rows_error']))
        for c in read('coverage'):
            rows = [s for s in samples if s['case']==c['case'] and c['tokens_per_rank'] in ('all',s['tokens_per_rank'])]
            self.assertEqual(len(rows),int(c['requests']))
            self.assertEqual(sum(s['sp_transport']=='ce' for s in rows),int(c['sp_ce']))
            self.assertEqual(sum(int(s['chunks'])>1 for s in rows),int(c['tp_split']))

    def test_copy_comparison(self):
        self.assertTrue((DOCS/'E14-copy-trials.csv').is_file())
        for artifact in DOCS.glob('E14-copy*-trials.csv'):
            prefix = artifact.stem[4:-6]
            times = defaultdict(list)
            for t in read(prefix+'trials'):
                for layer in (t['layer'],'all'):
                    times[t['valid'],layer,t['name']].append(float(t['slowest_ms']))
            for r in read(prefix+'summary'):
                v,layer,name = r['valid'],r['layer'],r['name']
                ts = times[v,layer,name]
                self.assertEqual(len(ts),int(r['n']))
                self.assertAlmostEqual(median(ts),float(r['median_ms']))
                self.assertAlmostEqual(median(times[v,layer,'A7'])-median(ts),float(r['saved_vs_A7_ms']))
                if r['eligible']=='True' and layer=='all':
                    self.assertGreaterEqual(float(r['saved_vs_A7_ms']),1.5)
            for r in read(prefix+'checks'):
                self.assertEqual((r['finite'],r['differing']),('True','0'))


if __name__=='__main__':
    unittest.main()
