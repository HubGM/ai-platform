"""Offline constraints for the adaptive pilot and the public timing table."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import e10_compare as pilot


class PilotTests(unittest.TestCase):
    def test_policy_and_plan(self):
        expected = [dict(r, mode='auto') for r in pilot.e9.plan('A-default')]
        header = dict(e9={pilot.TEST: expected}, gpu_group='numa0',
                      variants=[pilot.TEST], orders={'A': '0,3,1,4', 'B': '0,1,3,4'})
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/pilot.TEST).mkdir()
            (root/'plan.json').write_text(json.dumps(header))
            policy = root/pilot.TEST/'policy.json'
            for bad in ({}, {**pilot.POLICY, '8992': 1}, {**pilot.POLICY, '19904': 4.0},
                        {**pilot.POLICY, '17344': 4}):
                policy.write_text(json.dumps(bad))
                with self.assertRaisesRegex(ValueError, 'policy'):
                    pilot.plans(root, True)
            policy.write_text(json.dumps(pilot.POLICY))
            self.assertEqual(pilot.plans(root, True), header['e9'])
            expected[1]['mode'] = 'dual4'
            (root/'plan.json').write_text(json.dumps(header))
            with self.assertRaisesRegex(ValueError, 'plan'):
                pilot.plans(root, True)

    def test_wrong_reference(self):
        with patch.object(pilot, 'load', return_value=dict(base='correct')):
            with self.assertRaisesRegex(ValueError, 'reference'):
                pilot.analyze(Path('trial'), Path('different'))

    def test_consensus(self):
        pids = [3, 1, 8, 9]
        for tokens, chunks in [(19904, 4), (17344, 2), (17376, 2), (8992, 1)]:
            block = ''.join(f'E10_PICK pid={p} tokens={tokens} chunks={chunks}'
                            f'E9_TP pid={p} calls=600 tokens={tokens} mode=auto' for p in pids)
            self.assertEqual(pilot.decision(block, pids, 3, tokens), chunks)
            for invalid in (block.replace('chunks=', 'chunks=9', 1), block.replace('pid=8', 'pid=9', 1),
                            block.replace('tokens=', 'tokens=1', 1), block.replace('auto', 'moved', 1),
                            block.replace('calls=600', 'calls=400', 1), block+'E10_PICK', block[:-1]):
                with self.assertRaises(ValueError):
                    pilot.decision(invalid, pids, 3, tokens)
            with self.assertRaisesRegex(ValueError, 'token mismatch'):
                pilot.decision(block, pids, 3, tokens+32)

    def test_source_integrity(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'inputs').mkdir()
            (root/'scripts').mkdir()
            (root/'inputs/FrameTurbo4.verified.json').write_text(json.dumps(dict(
                sha256_verified=True, hash_verified=True, sha256='a'*64)))
            (root/'gpus.csv').write_text('gpu')
            hashes = {}
            for name in pilot.SHARED:
                (root/'scripts'/name).write_text(name)
                hashes[name] = hashlib.sha256(name.encode()).hexdigest()
            (root/'versions.json').write_text(json.dumps(dict(model_revision='v1', packages={'torch': '1'},
                                                                scripts_sha256=hashes)))
            self.assertEqual(pilot.provenance(root)['scripts'], hashes)
            (root/'scripts/client.py').write_text('modified')
            with self.assertRaisesRegex(ValueError, 'source mismatch'):
                pilot.provenance(root)

    def test_media_length_and_hash(self):
        media = dict(ok=True, sha256='a', issues=[], audio=dict(samples_per_channel=165600))
        args = (Path('movie.mp4'), pilot.e9.plan(pilot.BASE)[0], dict(sha256='a'), 124)
        with patch.object(pilot.e9_media, 'inspect', return_value=media):
            self.assertEqual(pilot.media_check(*args, 165600), media)
            with self.assertRaisesRegex(ValueError, 'PCM'):
                pilot.media_check(*args, 165599)
            media['sha256'] = 'b'
            with self.assertRaises(ValueError):
                pilot.media_check(*args, 165600)

    def test_inexact_warmup_excluded_only_from_speed(self):
        rows = pilot.e9.plan(pilot.BASE)
        for row in rows:
            row.update(file_equal=True, audio_equal=True, video_equal=True)
            for key in ('api_s', 'stage_s', 'gpu_wh'):
                row[key+'_base'] = 20
                row[key+'_test'] = 999 if row['warmup'] else 18
        rows[0]['audio_equal'] = False
        summary = pilot.summary(rows)
        self.assertEqual([r['n'] for r in summary], [3, 2, 2])
        self.assertEqual([r['checked'] for r in summary], [5, 3, 3])
        self.assertEqual([r['exact'] for r in summary], [4, 3, 3])
        self.assertEqual([r['api_s_saved_pct'] for r in summary], [10, 10, 10])
