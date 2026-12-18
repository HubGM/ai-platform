"""Offline checks for the E11 research cache. No real GPU or model required."""
import json
import os
from pathlib import Path
import stat
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import e11_cache as cache


class CacheTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root/'private/cache.json'
        self.key = '0'*64
        self.row = dict(chunks=4, reuse=True, median_ms=12.01, baseline_ms=18.2)
        self.entries = {19904: self.row, 17376: dict(self.row, chunks=2, reuse=False),
                        8992: dict(self.row, chunks=1, reuse=False), 17344: dict(self.row, chunks=8)}

    def test_roundtrip_private_exact_keys_and_missing(self):
        self.assertEqual(cache.load(self.path, self.key), {})
        cache.save(self.path, self.key, self.entries)
        self.assertEqual(stat.S_IMODE(self.path.stat().st_mode), 0o600)
        self.assertEqual(cache.load(self.path, self.key), self.entries)
        self.assertNotIn(17312, cache.load(self.path, self.key))
        self.assertEqual(cache.load(self.path, '1'*64), {})
        self.assertEqual(cache.load(self.path, 'invalid'), {})
        cache.save(self.path, '1'*64, {19904: self.row})
        self.assertEqual(cache.load(self.path, self.key), {})
        self.assertEqual(cache.load(self.path, '1'*64), {19904: self.row})

    def test_reject_nonprivate_and_special_files(self):
        cache.save(self.path, self.key, self.entries)
        link = self.root/'link'
        link.symlink_to(self.path)
        self.assertEqual(cache.load(link, self.key), {})
        os.mkfifo(self.root/'pipe')
        self.assertEqual(cache.load(self.root/'pipe', self.key), {})
        self.path.chmod(0o640)
        self.assertEqual(cache.load(self.path, self.key), {})
        self.path.chmod(0o600)
        with patch.object(os, 'getuid', return_value=os.getuid()+1):
            self.assertEqual(cache.load(self.path, self.key), {})

    def test_reject_tampering_duplicate_fields_and_truncation(self):
        cache.save(self.path, self.key, self.entries)
        data = self.path.read_bytes()
        for corrupted in (b'', b'\xff', b'[]', b'{}', data[:-10], data.replace(b'12.01', b'12.02'),
                          data.replace(b'12.01', b'NaN'), data.replace(b'"chunks":4', b'"chunks":8,"chunks":4'),
                          data.replace(b'"19904"', b'"019904"'), data.replace(b'"schema":1', b'"schema":2'),
                          b' '* (cache.MAX_BYTES+1)):
            self.path.write_bytes(corrupted)
            self.assertEqual(cache.load(self.path, self.key), {})

    def test_validation_precedes_write(self):
        cache.save(self.path, self.key, self.entries)
        malformed = [{}, {True: self.row}, {'19904': self.row}, {0: self.row}, {7: self.row},
                     {2**33: self.row}, {19904: {}}, {19904: []}]
        for changes in (dict(chunks=True), dict(chunks=3), dict(chunks=1), dict(reuse=1), dict(extra='x'),
                        dict(median_ms=1), dict(baseline_ms=0.), dict(median_ms=True),
                        dict(median_ms=float('inf')), dict(baseline_ms=float('nan')), dict(median_ms=1e12)):
            malformed.append({19904: dict(self.row, **changes)})
        for entries in malformed:
            with self.assertRaises(ValueError):
                cache.save(self.path, self.key, entries)
        self.assertEqual(cache.load(self.path, self.key), self.entries)

    def test_failed_atomic_replace_preserves_old_snapshot(self):
        cache.save(self.path, self.key, self.entries)
        with patch.object(os, 'replace', side_effect=OSError('test')):
            with self.assertRaises(OSError):
                cache.save(self.path, '1'*64, {19904: self.row})
        self.assertEqual(cache.load(self.path, self.key), self.entries)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_fingerprint_binds_model_adapter_packages_and_hardware(self):
        model = self.root/'logs/setup/model-download-status.json'
        adapter = self.root/'logs/h3/turbo2/FrameTurbo4.verified.json'
        model.parent.mkdir(parents=True)
        adapter.parent.mkdir(parents=True)
        model.write_text(json.dumps(dict(state='complete', all_hashes_verified=True, revision='rev1')))
        adapter.write_text(json.dumps(dict(sha256_verified=True, hash_verified=True, sha256='a'*64)))
        sources = {'worker': 'b'*64, 'pipeline': 'c'*64}
        packages = [SimpleNamespace(name=n, version='1') for n in
                    ('torch', 'vllm', 'vllm-omni', 'triton', 'nvidia-nccl-cu13', 'nvidia-cuda-runtime')]

        def key(src=sources, devices='ordered-gpus', topo='topology'):
            return cache.fingerprint(self.root, src, devices, topo)

        with patch.object(cache.importlib.metadata, 'distributions', return_value=packages):
            initial = key()
            self.assertRegex(initial, r'^[0-9a-f]{64}$')
            self.assertEqual(initial, key(dict(reversed(list(sources.items())))))
            self.assertNotEqual(initial, key(devices='other-order'))
            self.assertNotEqual(initial, key(topo='different'))
            self.assertNotEqual(initial, key(dict(sources, worker='a'*64)))
            for package in packages:
                with patch.object(package, 'version', '2'):
                    self.assertNotEqual(initial, key())
            model.write_text(model.read_text().replace('rev1', 'rev2'))
            second = key()
            self.assertNotEqual(initial, second)
            adapter.write_text(adapter.read_text().replace('a'*64, 'b'*64))
            self.assertNotEqual(second, key())
            with self.assertRaises(ValueError):
                key({'worker': 'invalid'})
            with self.assertRaises(ValueError):
                key(topo='')
            packages.pop()
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                key()
            model.write_text(model.read_text().replace('complete', 'pending'))
            with self.assertRaisesRegex(ValueError, 'unverified'):
                key()
