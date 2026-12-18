"""CPU-only regression checks using counts, not archived images or prompts."""
from contextlib import redirect_stdout
from io import StringIO
import json
import sys
import unittest
from unittest.mock import patch

import attention_lengths as lengths


class AttentionLengthsTests(unittest.TestCase):
    def setUp(self):
        self.fields = dict(lengths.EXPECTED, prompt='private', extra_params=json.dumps(lengths.EXTRA))

    def test_first_frame_packing(self):
        for n, expected in [(43, (43, 1059, 39777, 39808, 31)),
                            (70, (70, 1086, 39804, 39808, 4)),
                            (74, (74, 1090, 39808, 39808, 0)),
                            (75, (75, 1091, 39809, 39872, 63))]:
            count = {'<Picture 1>: ': 6, 'private': n}.__getitem__
            self.assertEqual(lengths.lengths(self.fields, count), expected)

    def test_unsupported_layout(self):
        for change in [dict(n='2'), dict(num_frames='124'), dict(width='768'),
                       dict(pad_seq_len=40000), dict(negative_prompt='other'),
                       dict(extra_params=json.dumps(dict(lengths.EXTRA, frame_indices=[0, -1]))),
                       dict(extra_params=json.dumps(dict(lengths.EXTRA, pad_seq_len=40000)))]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                lengths.lengths(dict(self.fields, **change), len)

    def test_launch_contract(self):
        cmd = ['numactl', '--cpunodebind=0', '--membind=0', 'vllm', 'serve', str(lengths.MODEL),
               '--task-type', 'fl2va', '--num-gpus', '4', '--tensor-parallel-size', '2',
               '--usp', '2', '--ring', '1', '--diffusion-attention-backend', 'CUDNN_ATTN']
        lengths.check_config(cmd)
        for other in [cmd[:-1], cmd + ['--ring', '2'], cmd[:-1]+['FLASHINFER_ATTN']]:
            with self.assertRaises(ValueError):
                lengths.check_config(other)

    def test_cli_prints_counts_only(self):
        row = ('bowl', *lengths.lengths(self.fields, len))
        buf = StringIO()
        with (patch.object(lengths, 'reconstruct', return_value=[row]),
              patch.object(sys, 'prefix', str(lengths.ROOT/'envs/h3')),
              patch.object(sys, 'argv', ['tool', 'private-folder']), redirect_stdout(buf)):
            lengths.main()
        self.assertIn('bowl', buf.getvalue())
        self.assertNotIn('private', buf.getvalue())


if __name__ == '__main__':
    unittest.main()
