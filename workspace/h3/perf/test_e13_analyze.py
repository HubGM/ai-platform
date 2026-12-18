"""Synthetic E13 audit checks. No GPU, server, caller-owned prompts or video files."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import e13_analyze as audit

PIDS = (1, 4, 5, 6)
POLICY = {'19904': dict(chunks=4, reuse=True), '12128': dict(chunks=2, reuse=True),
          '8992': dict(chunks=1, reuse=False)}
CANCEL = dict(job='deleted_00', elapsed_s=1.21, status=404)


def block(case, rid, status='ok', calls=200):
    n = audit.TOKENS[case]
    policy = POLICY.get(str(n), dict(chunks=1, reuse=False))
    return ''.join(
        f"E13_PICK pid={pid} rid={rid:016x} tokens={n} chunks={policy['chunks']} "
        f"reuse={int(policy['reuse'])} hit={int(str(n) in POLICY)}\n"
        f"E13_END pid={pid} rid={rid:016x} calls={calls} status={status}\n" for pid in PIDS)


def abort(status='cancel', calls=50):
    return ('4 seed=8202\n' + block('standard', 0xffff, status, calls) +
            'DELETE /v1/videos/deleted_00 HTTP/1.1\nGET /v1/videos/deleted_00 HTTP/1.1\n')


class AnalyzeTests(unittest.TestCase):
    def test_cancel_and_full_drain(self):
        for log, result in ((abort(), 'aborted'), (abort('ok', 200), 'full_drain')):
            receipt, row = audit.cancellation(log, CANCEL, PIDS, POLICY, 10)
            self.assertEqual(row['outcome'], result)
            self.assertEqual(row['calls'], receipt['calls'])
            self.assertNotIn('deleted_00', str(row))
        for log in (abort('error'), abort().replace('pid=1', 'pid=4'), abort().replace('DELETE', 'POST'),
                    abort().replace('seed=8202', 'seed=0'), abort().replace('calls=50', 'calls=51', 1)):
            with self.assertRaises(ValueError):
                audit.cancellation(log, CANCEL, PIDS, POLICY, 10)

    def test_policy(self):
        for i, case in enumerate(audit.TOKENS):
            receipt = audit.e13_overlay.receipts(block(case, i), PIDS)
            audit.check_policy(receipt, POLICY, case)
            with self.assertRaises(ValueError):
                audit.check_policy(dict(receipt, hit=not receipt['hit']), POLICY, case)

    def test_quantiles_and_span(self):
        rows = [dict(case=case, warmup=i==0, file_equal=True, video_equal=True, audio_equal=True,
                     hit=case!='miss', chunks=1, api_s=100 if not i else i, stage_s=.5,
                     peak_mib=1000+i, max_c=77, start_s=t*10., end_s=t*10.+i)
                for t,(case,i) in enumerate((case,i) for i in range(3) for case in audit.TOKENS)]
        total, *cases = audit.summary(rows)
        self.assertEqual(total['clips_per_hour'], 400)
        self.assertEqual(total['span_s'], 72.)
        self.assertEqual((total['checked'], total['n'], total['hits']), (12,8,6))
        for row in cases:
            self.assertEqual((row['api_s_p50'], row['api_s_p95']), (1.5,1.95))
            self.assertEqual(row['peak_mib_change'], 1)
            self.assertIsNone(row['clips_per_hour'])
        rows[-1]['start_s'] = 0
        with self.assertRaises(ValueError):
            audit.summary(rows)

    def test_end_to_end_and_public_export(self):
        specs = audit.e13_service.plan(1)
        self.enterContext(patch.object(audit, 'plan', return_value=(
            specs, {'adapter': {'file': 'adapter'}}, POLICY)))
        blocks = [block(s['case'], i) for i, s in enumerate(specs)]
        cfg = dict(cmd=['--lora-path','adapter'], ready_epoch=500.)
        ranks = dict(workers=[dict(pid=p) for p in PIDS], order=[0,3,1,4])
        self.enterContext(patch.object(audit, 'launch', return_value=(cfg, ranks, blocks, abort(), 'digest')))
        req = dict(fields=dict(seed='10',prompt='SECRET_PROMPT'))
        refs = {(s['case'],s['shot']): dict(req=req) for s in specs}
        self.enterContext(patch.object(audit, 'references', return_value=refs))
        saved = {'cancel.json': CANCEL, 'plan.json': {'sp': None}}
        for s, log in zip(specs, blocks):
            saved[s['name']] = audit.e13_overlay.receipts(log, PIDS)
        self.enterContext(patch.object(audit, 'load', side_effect=lambda p:
            saved[p.parent.name if p.name == 'receipt.json' else p.name]))

        def request(path, spec, seq, log, cmd, start):
            self.assertEqual(seq, 1)
            timing = dict(job='id-'+spec['name'], api_s=10., start_epoch=start+1,
                          end_epoch=start+11, encode_s=.2)
            return timing, req, 107, 9.5, 1234

        self.enterContext(patch.object(audit.e9, 'check_request', side_effect=request))
        self.enterContext(patch.object(audit.telemetry, 'read'))
        devices = {i: dict(peak_mib=100, busy=11, mean_w=123) for i in ranks['order']}
        self.enterContext(patch.object(audit.telemetry, 'summarize', return_value=(
            devices, dict(peak_mib=100, max_c=40))))
        self.enterContext(patch.object(audit.e10, 'media_check', return_value={}))
        self.enterContext(patch.object(audit.e11, 'compare_media', return_value=dict(
            file_equal=True, video_equal=True, audio_equal=True, ssim_frames=107, ssim_min=1.)))
        self.enterContext(patch('builtins.print'))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = audit.analyze(root, Path('old'), Path('new'))
            self.assertTrue(result['cancellation'][0]['recovered'])
            self.assertEqual(result['summary'][0]['n'], 4)
            audit.write(root, result)
            files = list(root.glob('*.csv'))
            self.assertEqual(len(files),3)
            for path in files:
                for private in ('SECRET_PROMPT', 'rid', 'deleted_00', 'id-warm'):
                    self.assertNotIn(private, path.read_text())
            faulty = deepcopy(result)
            faulty['samples'][0]['audio_equal'] = False
            with self.assertRaisesRegex(ValueError, 'non-identical'):
                audit.write(root, faulty)
            blocks[-1] = block(specs[-1]['case'], 0)
            with self.assertRaisesRegex(ValueError, 'duplicate or stale'):
                audit.analyze(root, Path('old'), Path('new'))
