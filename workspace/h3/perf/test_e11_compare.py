"""CPU checks for E11 control pairing, worker decisions, media and public metrics."""
from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import patch

import e11_compare as compare

PIDS = [1, 3, 2, 9]
POLICY = {'19904': dict(chunks=4, reuse=True, median_ms=17., baseline_ms=24.),
          '12128': dict(chunks=2, reuse=False, median_ms=15., baseline_ms=19.)}
SPECS = {v: compare.e11_run.plan(v) for v in (compare.BASE, compare.TEST)}


def block(seq, mode, n, chunks, reuse, hit):
    return ''.join(f'E11_PICK pid={p} tokens={n} chunks={chunks} reuse={reuse} hit={hit}'
                   f'E9_TP pid={p} calls={seq*200} tokens={n} mode={mode}' for p in PIDS)


class BufferTests(unittest.TestCase):
    def test_plans(self):
        plan = dict(e9=SPECS, variants=list(SPECS), orders={'A': '0,3,1,4', 'B': '0,1,3,4'},
                    gpu_group='numa0', key='a'*64, seed_offset=4096)
        for policy in (POLICY, {'19904': POLICY['19904']}, dict(POLICY, **{'7840': POLICY['12128']}),
                       *[{**POLICY, '12128': dict(POLICY['12128'], **kw)}
                         for kw in [dict(reuse=1), dict(chunks=1), dict(chunks=4.), dict(median_ms=18.99)]]):
            with patch.object(compare, 'load', side_effect=[plan, policy]):
                if policy is POLICY:
                    self.assertEqual(compare.plans(Path('.')), (SPECS, POLICY))
                else:
                    with self.assertRaises(ValueError):
                        compare.plans(Path('.'))
        with patch.object(compare, 'load', return_value=dict(plan, seed_offset=0)):
            with self.assertRaisesRegex(ValueError, 'plan'):
                compare.plans(Path('.'))

    def test_receipts(self):
        for case, n, chunks, chosen in [('standard', 19904, 4, 1), ('medium', 12128, 2, 0), ('miss', 7840, 1, 0)]:
            for mode in ('tuned', 'toggle') if case != 'miss' else ('tuned',):
                spec = dict(case=case, mode=mode)
                reuse = chosen if mode == 'tuned' else 1-chosen
                hit = int(case != 'miss')
                raw = block(3, mode, n, chunks, reuse, hit)
                self.assertEqual(compare.decision(raw, PIDS, 3, spec, POLICY),
                                 dict(tokens_per_rank=n, chunks=chunks, reuse=bool(reuse), hit=bool(hit)))
                for bad in (raw.replace('pid=9', 'pid=3'), raw+'E11_PICK', raw[:-1],
                            raw.replace('600', '400', 1), raw.replace('chunks=', 'chunks=1', 1),
                            block(3, mode, n, chunks, 1-reuse, hit), block(3, mode, n, chunks, reuse, 1-hit)):
                    with self.assertRaises(ValueError):
                        compare.decision(bad, PIDS, 3, spec, POLICY)
        for case in ('miss', 'medium'):
            with self.assertRaises(ValueError):
                compare.decision(block(2, 'tuned', 19904, 4, 1, 1), PIDS, 2, dict(case=case, mode='tuned'), POLICY)

    def test_compare_checked_hashes(self):
        a = dict(path='a.mp4', media=dict(ok=True, sha256='a',
                 video=dict(width=32, height=32, frames=2, fps=24, pix_fmt='yuv420p', sha256='x'),
                 audio=dict(samples_per_channel=2667, sample_rate=32000, channels=2, sha256='same')))
        b = deepcopy(a)
        b['media']['sha256'] = 'b'
        b['media']['video']['sha256'] = 'y'
        with patch.object(compare.quality, 'run', return_value=b'All:0.91\nAll:0.95\n') as run:
            diff = compare.compare_media(a, b)
            self.assertEqual(run.call_count, 1)
            self.assertEqual(diff, dict(file_equal=False, video_equal=False, audio_equal=True,
                                        ssim_mean=.93, ssim_min=.91, ssim_min_frame=0, ssim_frames=2))
            run.return_value = b'All:1.0\n'
            with self.assertRaisesRegex(ValueError, 'SSIM'):
                compare.compare_media(a, b)
            b['media']['audio']['samples_per_channel'] += 1
            with self.assertRaisesRegex(ValueError, 'shape'):
                compare.compare_media(a, b)

    def test_paired_output(self):
        def launch(folder, specs):
            variant = folder.name
            t = 0 if variant == compare.BASE else 1000
            cfg = dict(cmd=['--lora-path', 'adapter'], start_epoch=t, ready_epoch=t+1, ready_s=1)
            workers = [dict(index=i, pid=p, uuid=str(i), pci_bus_id=str(i)) for p, i in zip(PIDS, [0, 3, 1, 4])]
            blocks = []
            for seq, spec in enumerate(specs, 1):
                mode = spec['mode']
                n = compare.LENGTHS.get(spec['case'], 7840)
                policy = POLICY.get(str(n), dict(chunks=1, reuse=False))
                reuse = policy['reuse'] ^ (mode == 'toggle')
                blocks.append('' if mode == 'default' else
                              block(seq, mode, n, policy['chunks'], int(reuse), int(n != 7840)))
            return cfg, dict(workers=workers, order=[0, 3, 1, 4]), blocks, variant

        req = dict(sha256='hash', fields=dict(prompt='secret', seed='4096'))

        def request(path, spec, seq, log, cmd, start):
            seconds = 999 if spec['warmup'] else dict(default=20, tuned=16, toggle=18)[spec['mode']]
            timing = dict(job='job-'+spec['name'], end_epoch=start+1, api_s=seconds, encode_s=.5)
            return timing, req, 124, seconds-1, 165600

        metrics = dict(peak_mib=42000, gpu_wh=12)
        devices = {0: dict(peak_mib=42000, mean_w=220, busy=15)}
        diff = dict(file_equal=True, video_equal=True, audio_equal=True)
        self.enterContext(patch.object(compare, 'plans', return_value=(SPECS, POLICY)))
        self.enterContext(patch.object(compare, 'provenance', return_value=dict(adapter=dict(file='adapter'))))
        self.enterContext(patch.object(compare.e9, 'launch', side_effect=launch))
        self.enterContext(patch.object(compare.e9, 'check_request', side_effect=request))
        self.enterContext(patch.object(compare.telemetry, 'read'))
        self.enterContext(patch.object(compare.telemetry, 'summarize', return_value=(devices, metrics)))
        self.enterContext(patch.object(compare.e10, 'media_check', return_value={}))
        self.enterContext(patch.object(compare, 'compare_media', return_value=diff))
        self.enterContext(patch.object(Path, 'read_text', side_effect=['', 'E11_PICK'*64]))
        with patch('builtins.print'):
            report = compare.analyze(Path('.'))
        self.assertEqual(len(report['samples']), 16)
        self.assertEqual(sum(s['n'] for s in report['summary']), 11)
        self.assertEqual([s['api_s_saved_pct'] for s in report['summary']], [10, 20, 10, 20, 20])
        csv = compare.e9.table(report['samples'])
        self.assertNotIn('secret', csv)
        self.assertNotIn('job-', csv)
        self.assertIn('peak_mib_test', csv)
        self.assertIn('gpu_wh_base', csv)
