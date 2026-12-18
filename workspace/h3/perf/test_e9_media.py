"""Synthetic ffprobe, decoded PCM, frame-hash and SSIM fixtures. No GPUs or media files."""
import io
import json
from pathlib import Path
import struct
import unittest
from unittest.mock import patch

import e9_media as media


class TestMedia(unittest.TestCase):
    def setUp(self):
        self.video = dict(codec_type='video', codec_name='h264', width=832, height=480,
                          avg_frame_rate='24/1', pix_fmt='yuv420p', nb_read_frames='3', nb_frames='3',
                          start_time='0', duration='.125')
        self.audio = dict(codec_type='audio', codec_name='aac', channels=2, sample_rate='32000',
                          start_time='0', duration='.125')
        self.pcm = struct.pack('<f', .1) * 8000
        self.black = 1
        self.ssim = b'All:1.0\nAll:0.8\nAll:0.9\n'
        self.enterContext(patch.object(Path, 'open', lambda path, *args: io.BytesIO(path.name.encode())))
        self.enterContext(patch.object(Path, 'is_file', return_value=False))
        self.enterContext(patch.object(media.quality, 'run', side_effect=self.decode))

    def decode(self, *args):
        if args[0].name == 'ffprobe':
            return json.dumps(dict(format=dict(duration='.125'), streams=[self.video, self.audio])).encode()
        if '-filter_complex' in args:
            return self.ssim
        if 'f32le' in args:
            return self.pcm
        digest = 'a' if Path('a.mp4') in args else 'b'
        return (f'lavfi.blackframe.pblack={self.black}\n' * 3 + 'SHA256=' + digest * 64).encode()

    def test_actual_shape(self):
        row = media.inspect('a.mp4', 832, 480, 3)
        self.assertTrue(row['ok'], row['issues'])
        self.assertEqual(row['audio']['samples_per_channel'], 4000)
        self.assertEqual(row['video']['sha256'], 'a' * 64)
        for shape in [(832, 480, 2), (480, 832, 3), (832, 480, 3, 30)]:
            self.assertFalse(media.inspect('a.mp4', *shape)['ok'])

    def test_bad_media(self):
        for stream, changes in ((self.video, dict(nb_frames='4')), (self.video, dict(codec_name='hevc')),
                                (self.audio, dict(codec_name='opus')), (self.audio, dict(channels=1)),
                                (self.audio, dict(sample_rate='48000')), (self.audio, dict(start_time='.2'))):
            with self.subTest(changes=changes), patch.dict(stream, changes):
                self.assertFalse(media.inspect('a.mp4', 832, 480, 3)['ok'])
        self.black = 98
        self.assertFalse(media.inspect('a.mp4', 832, 480, 3)['ok'])
        self.black = 1
        self.pcm = bytes(len(self.pcm))
        self.assertFalse(media.inspect('a.mp4', 832, 480, 3)['ok'])
        with self.assertRaisesRegex(ValueError, 'silent'):
            media.compare('a.mp4', 'b.mp4', 3)

    def test_different_video_same_pcm(self):
        diff = media.compare('a.mp4', 'b.mp4', 3)
        self.assertEqual(diff, dict(file_equal=False, video_equal=False, audio_equal=True,
                                    ssim_mean=.9, ssim_min=.8, ssim_min_frame=1, ssim_frames=3))
        with self.assertRaisesRegex(ValueError, 'frame count'):
            media.compare('a.mp4', 'b.mp4', 2)
        self.ssim = b'All:1.0\n'
        with self.assertRaisesRegex(ValueError, 'incomplete SSIM'):
            media.compare('a.mp4', 'b.mp4', 3)


if __name__ == '__main__':
    unittest.main()
