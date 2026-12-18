"""CPU-only checks for request ownership, consensus, cancellation and frozen overlays."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import e13_overlay as overlay
import e13_runtime as service


BATCH = SimpleNamespace(num_reqs=1, request_id='clip-one')
CONTEXT = dict(task='fl2va', num_outputs=1, num_steps=4)
POLICY = {'19904': dict(chunks=4, reuse=True, median_ms=32., baseline_ms=40.)}


class Tensor:
    device = 'fake'

    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return self.rows


def block(layer, n=19904):
    return service.dispatch(layer, Tensor(n), None, None, None, None, None)


def complete(n):
    for _ in range(4):
        for layer in range(50):
            block(layer, n)


class DiffusionRequestAbortedError(RuntimeError):
    pass


class RuntimeTest(unittest.TestCase):
    def setUp(self):
        self.log = self.enterContext(patch.object(service, '_record'))
        self.vote = self.enterContext(patch.object(service, '_decide', return_value=(4, True, True)))
        self.run = self.enterContext(patch.object(service, 'run', return_value='output'))

    def tearDown(self):
        with self.assertRaises(RuntimeError):
            service.current()
        self.assertFalse(service._exclusive.locked())

    def test_mix_known_and_missing_without_schedule(self):
        self.vote.side_effect = [(4, True, True), (1, False, False), (1, False, True)]
        for i, n in enumerate((19904, 7808, 7840)):
            batch = SimpleNamespace(num_reqs=1, request_id=f'clip-{i}')
            with service.request_scope(batch):
                service.bind(CONTEXT, 50)
                complete(n)
                self.assertEqual(service.current().rid, hashlib.sha256(batch.request_id.encode()).hexdigest()[:16])
                self.assertEqual(service.current().calls, 200)
                self.assertEqual(self.vote.call_count, i+1)
                self.assertEqual(self.run.call_args.kwargs['framework'], i != 0)
            with self.assertRaises(RuntimeError):
                service.current()
        self.assertEqual(self.run.call_count, 600)
        self.assertEqual([m.args[0] for m in self.log.call_args_list], ['PICK', 'END']*3)
        self.assertIn('hit=0', self.log.call_args_list[2].args[2])
        self.assertIn('hit=1', self.log.call_args_list[4].args[2])

    def test_cancel_mid_step_then_new_request(self):
        for failure, completed, status in [(DiffusionRequestAbortedError, 17, 'cancel'),
                                           (KeyboardInterrupt, 0, 'error'), (RuntimeError, 51, 'error')]:
            with self.assertRaises(failure), service.request_scope(BATCH):
                service.bind(CONTEXT, 50)
                for i in range(completed):
                    block(i % 50)
                raise failure
            self.assertEqual(self.log.call_args.args[2], f'calls={completed} status={status}')
            with service.request_scope(SimpleNamespace(num_reqs=1, request_id='next')):
                service.bind(CONTEXT, 50)
                self.assertEqual(service.current().calls, 0)
                complete(19904)
            self.assertEqual(self.log.call_args.args[2], 'calls=200 status=ok')

    def test_failure_in_compute_releases_scope(self):
        self.run.side_effect = OSError
        with self.assertRaises(OSError), service.request_scope(BATCH):
            service.bind(CONTEXT, 50)
            block(0)
        self.assertEqual(self.log.call_args.args[2], 'calls=0 status=error')
        self.run.side_effect = None
        with service.request_scope(BATCH):
            service.bind(CONTEXT, 50)
            complete(19904)

    def test_partial_missing_repeated_and_wrong_input(self):
        with self.assertRaises(RuntimeError):
            block(0)
        for change in ({'task':'ref2va'}, {'continuation':True}, {'num_steps':5}, {'num_outputs':2}):
            with self.assertRaises(ValueError), service.request_scope(BATCH):
                service.bind({**CONTEXT, **change}, 50)
        for batch in (SimpleNamespace(num_reqs=2), SimpleNamespace(num_reqs=1, request_id='')):
            with self.assertRaises(ValueError), service.request_scope(batch):
                self.fail('accepted invalid input')
        with self.assertRaisesRegex(RuntimeError, 'incomplete'), service.request_scope(BATCH):
            service.bind(CONTEXT, 50)
            block(0)
        with self.assertRaisesRegex(RuntimeError, 'unexpected layer'), service.request_scope(BATCH):
            service.bind(CONTEXT, 50)
            block(1)
        with self.assertRaisesRegex(RuntimeError, 'changed'), service.request_scope(BATCH):
            service.bind(CONTEXT, 50)
            block(0)
            block(1, 32)
        with self.assertRaisesRegex(RuntimeError, 'unexpected layer'), service.request_scope(BATCH):
            service.bind(CONTEXT, 50)
            complete(19904)
            block(0)

    def test_concurrent_call_cannot_replace_state(self):
        def overlap():
            with service.request_scope(BATCH):
                self.fail('accepted overlapping request')
        with service.request_scope(BATCH):
            service.bind(CONTEXT, 50)
            state = service.current()
            with self.assertRaisesRegex(RuntimeError, 'concurrent'):
                overlap()
            with ThreadPoolExecutor(max_workers=1) as pool:
                with self.assertRaisesRegex(RuntimeError, 'concurrent'):
                    pool.submit(overlap).result()
            self.assertIs(state, service.current())
            complete(19904)

    def test_consensus(self):
        a = [0, 123, 19904, 4, 1, 1]
        self.assertEqual(service.agree([a]*4), (4, True, True))
        for other in ([0, 123, 19904, 4, 0, 1], [0, 123, 19904, 1, 0, 0]):
            self.assertEqual(service.agree([a]*3+[other]), (1, False, False))
        for other in ([0, 234, 19904, 4, 1, 1], [0, 123, 12128, 2, 1, 1], [1], []):
            with self.assertRaises(ValueError):
                service.agree([a]*3+[other])
        for invalid in ([0, 123, 19904, 4, 1, 0], [0, 123, 19904, 1, 1, 1], [0, 123, 33, 2, 1, 1]):
            with self.assertRaises(ValueError):
                service.agree([invalid]*4)


class OverlayTest(unittest.TestCase):
    def test_receipts(self):
        rid = 'fe1060df31141aaa'
        log = ''.join(f'E13_PICK pid={i} rid={rid} tokens=19904 chunks=4 reuse=1 hit=1\n'
                      f'E13_END pid={i} rid={rid} calls=200 status=ok\n' for i in range(4))
        self.assertEqual(overlay.receipts(log, range(4)), dict(
            rid=rid, calls=200, tokens_per_rank=19904, chunks=4, reuse=True, hit=True))
        cancelled = log.replace('calls=200 status=ok', 'calls=50 status=cancel')
        self.assertEqual(overlay.cancelled_receipts(cancelled, range(4))['calls'], 50)
        for bad in (log, cancelled.replace('cancel', 'error'), cancelled.replace('50 status', '200 status'),
                    cancelled.replace('50 status', '150 status', 1), cancelled.replace('cancel', 'ok', 1)):
            with self.assertRaises(ValueError):
                overlay.cancelled_receipts(bad, range(4))
        for bad in (log+log, log.replace('pid=2','pid=1'), log.replace('calls=200','calls=199'),
                    log.replace(rid, '0'*16, 1), log.replace('ok','cancel'), log.replace('hit=1','hit=0')):
            with self.assertRaises(ValueError):
                overlay.receipts(bad, range(4))

    def test_overlay(self):
        if not (overlay.base.LIB/'vllm_omni').is_dir():
            self.skipTest('pinned H3 package unavailable')
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)/'A-service'
            folder.mkdir()
            policy = folder/'policy.json'
            policy.write_text(json.dumps(POLICY))
            payload = overlay.files(folder)
            self.assertIn(b'with _e13.request_scope(request):', payload['pipeline_minimax_h3.py'])
            self.assertIn(b'MappingProxyType({19904: (4, True)})', payload['e13_runtime.py'])
            self.assertIn(b'_e13.dispatch(', payload['minimax_h3_blocks.py'])
            self.assertNotIn(b'_e9_schedule', b''.join(payload.values()))
            self.assertNotIn(b'// 200', b''.join(payload.values()))
            policy.write_text('{}')
            self.assertNotEqual(overlay.files(folder), payload)
            self.assertIn(b'MappingProxyType({19904: (4, True)})', payload['e13_runtime.py'])

    def test_reject_duplicate_invalid_and_slow_candidates(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)/'A-service'
            folder.mkdir()
            for table in ('{"32": {}, "32": {}}', '{"032": {}}', '{"32": {}}',
                          json.dumps({'32': dict(POLICY['19904'], median_ms=42.)})):
                (folder/'policy.json').write_text(table)
                with self.assertRaises(ValueError):
                    overlay.files(folder)
