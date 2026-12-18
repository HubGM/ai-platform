"""Offline ComfyUI client regression tests. Run standalone in envs/comfyui.

bin/with-platform-env envs/comfyui/bin/python -I -B workspace/h3/perf/check_native_api.py
"""
import asyncio
from io import BytesIO
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

os.environ.update(CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                  OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1')
ROOT = Path(__file__).resolve().parents[3]
UI = ROOT/'workspace/comfy/ComfyUI-0.48.0'
sys.path[:0] = [str(UI), str(UI/'custom_nodes/ComfyUI-vLLM-Omni')]
import comfy.cli_args
comfy.cli_args.args.cpu = True
import comfy_api.latest
from comfy_api.input import VideoInput
import av
import numpy as np
import torch

# Keep the deployed service, its launcher and credentials out of these tests.
sys.modules['h3_local'] = SimpleNamespace(managed=lambda f: f, auth_headers=lambda url: {})
from comfyui_vllm_omni.utils import api_client, format as media


def fixture(video=True, audio=True):
    """A quarter second of nonconstant pixels and AAC, entirely in memory."""
    out = BytesIO()
    with av.open(out, mode='w', format='mp4') as container:
        if video:
            v = container.add_stream('libx264', rate=24)
            v.width, v.height = 64, 32
        if audio:
            a = container.add_stream('aac', rate=48000, layout='mono')
        if video:
            for i in range(6):
                rgb = np.full((32, 64, 3), 32*i, dtype=np.uint8)
                container.mux(v.encode(av.VideoFrame.from_ndarray(rgb, format='rgb24')))
            container.mux(v.encode(None))
        if audio:
            wave = np.sin(np.arange(12000) * 0.05).astype(np.float32)
            frame = av.AudioFrame.from_ndarray(wave[None, :], format='fltp', layout='mono')
            frame.sample_rate = 48000
            container.mux(a.encode(frame))
            container.mux(a.encode(None))
    return out.getvalue()


class NativeClientTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mp4 = fixture()

    def generate(self, payload, model='models/MiniMax-H3/FL2VA', **options):
        client = api_client.VLLMOmniClient('http://127.0.0.1:8091/v1')
        client._submit_video_job = AsyncMock(return_value=payload)
        with patch.object(api_client.aiohttp, 'ClientSession', side_effect=AssertionError('HTTP disabled')):
            result = asyncio.run(client.generate_video(
                model=model, prompt='test', width=1344, height=768,
                num_frames=124, fps=24, **options))
        client._submit_video_job.assert_awaited_once()
        self.assertIsInstance(result, VideoInput)
        self.assertEqual(result.h3_native_mp4, payload)
        return result

    def test_first_frame_and_tensor_fallback(self):
        expected = media.bytes_to_video(self.mp4)
        with patch.object(media, 'bytes_to_video', wraps=media.bytes_to_video) as decode:
            clip = self.generate(self.mp4, first_frame=torch.zeros(1, 768, 1344, 3))
            self.assertIsInstance(clip, media.H3NativeVideo)
            for field in ('dimensions', 'frame_rate', 'frame_count', 'duration', 'color_space',
                          'bit_depth', 'chroma_subsampling'):
                self.assertEqual(getattr(clip, 'get_'+field)(), getattr(expected, 'get_'+field)())
            decode.assert_not_called()
            actual, reference = clip.get_components(), expected.get_components()
            self.assertTrue(torch.equal(actual.images, reference.images))
            self.assertEqual(actual.audio['sample_rate'], reference.audio['sample_rate'])
            self.assertTrue(torch.equal(actual.audio['waveform'], reference.audio['waveform']))
            self.assertEqual(clip.get_components().images.data_ptr(), actual.images.data_ptr())
            self.assertEqual(clip.as_trimmed(start_time=0.0, duration=0.125).get_frame_count(), 3)
            output = BytesIO()
            clip.save_to(output)
            decode.assert_called_once_with(self.mp4)
        self.assertEqual(media.bytes_to_video(output.getvalue()).get_frame_count(), 6)

    def test_ref_alias_without_audio(self):
        clip = self.generate(fixture(audio=False), model='local-alias',
                             spec_model='models/MiniMax-H3/Ref2VA',
                             references={'image_1':torch.zeros(1, 32, 64, 3)})
        self.assertIsInstance(clip, media.H3NativeVideo)
        self.assertIsNone(clip.get_components().audio)

    def test_other_model_keeps_eager_path(self):
        with patch.object(api_client, 'bytes_to_video', wraps=media.bytes_to_video) as decode:
            clip = self.generate(self.mp4, model='models/OtherVideo')
            self.assertNotIsInstance(clip, media.H3NativeVideo)
            decode.assert_called_once_with(self.mp4)

    def test_reject_invalid_before_save(self):
        for case, payload in [('empty', b''), ('garbage', b'invalid'), ('truncated', self.mp4[:128]),
                              ('audio only', fixture(video=False))]:
            with self.subTest(case=case), self.assertRaisesRegex(RuntimeError, 'Failed to decode H3 video'):
                self.generate(payload)


if __name__ == '__main__':
    unittest.main()
