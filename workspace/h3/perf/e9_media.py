"""CPU-only E9 checks against the completed job's actual shape and decoded frame count.

The caller matches request metadata. A valid pair may differ in MP4 bytes,
decoded frames or PCM. SSIM is measured at every corresponding frame index.
"""
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path

import quality


def _probe(path, row):
    data = json.loads(quality.run(
        quality.BIN / 'ffprobe', '-v', 'error', '-cpucount', '1',
        '-protocol_whitelist', 'file', '-threads', '1', '-count_frames',
        '-show_entries', 'format=duration:stream=codec_type,codec_name,width,height,'
        'pix_fmt,avg_frame_rate,nb_frames,nb_read_frames,start_time,duration,channels,sample_rate',
        '-of', 'json', path))
    v, = [s for s in data['streams'] if s['codec_type'] == 'video']
    a, = [s for s in data['streams'] if s['codec_type'] == 'audio']
    video = row['video'] = dict(codec=v['codec_name'], width=v['width'], height=v['height'],
                                fps=float(Fraction(v['avg_frame_rate'])), pix_fmt=v['pix_fmt'],
                                frames=int(v['nb_read_frames']), duration_s=float(v['duration']),
                                start_s=float(v['start_time']))
    audio = row['audio'] = dict(codec=a['codec_name'], channels=a['channels'],
                                sample_rate=int(a['sample_rate']), duration_s=float(a['duration']),
                                start_s=float(a['start_time']))
    row['duration_s'] = float(data['format']['duration'])
    if video['codec'] != 'h264' or (audio['codec'], audio['channels'], audio['sample_rate']) != ('aac', 2, 32000):
        raise ValueError('expected H.264 and stereo AAC at 32000 Hz')
    if (video['frames'] <= 0 or video['fps'] <= 0
            or int(v.get('nb_frames', video['frames'])) != video['frames']
            or not abs(video['duration_s'] - video['frames'] / video['fps']) <= .001):
        raise ValueError('inconsistent video frame count or duration')
    row['av_duration_delta_s'] = audio['duration_s'] - video['duration_s']
    if not all(abs(x) <= .08 for x in (row['av_duration_delta_s'], audio['start_s'] - video['start_s'],
                                       row['duration_s'] - video['duration_s'])):
        raise ValueError('audio/video or container timing difference > 80 ms')


def _decoded(path):
    path = Path(path)
    row = dict(issues=[])
    try:
        with path.open('rb') as stream:
            row['sha256'] = hashlib.file_digest(stream, 'sha256').hexdigest()
        timing = path.with_name('timing.json')
        if path.name == 'h3.mp4' and timing.is_file() and json.loads(timing.read_text())['sha256'] != row['sha256']:
            row['issues'].append('file differs from timing.json')
        _probe(path, row)
        quality.check_video(path, row['video'], row['issues'])
        quality.check_audio(path, row['audio'], row['issues'])
    except quality.ERRORS + (OverflowError,) as exc:
        row['issues'].append(f'{type(exc).__name__}: {exc}')
    row['ok'] = not row['issues']
    return row


def inspect(path, width, height, frames, fps=24):
    row = _decoded(path)
    if row['ok']:
        actual = tuple(row['video'][k] for k in ('width', 'height', 'frames', 'fps'))
        if actual != (width, height, frames, fps):
            row['issues'].append(f'expected {width}x{height}, {frames} frames at {fps} fps, got {actual}')
            row['ok'] = False
    return row


def compare(base_path, test_path, frames):
    base, test = _decoded(base_path), _decoded(test_path)
    for path, row in ((base_path, base), (test_path, test)):
        if not row['ok']:
            raise ValueError(row['issues'])
        if row['video']['frames'] != frames:
            raise ValueError('unexpected decoded frame count')
        row['path'] = str(path)
    if any(base['video'][k] != test['video'][k] for k in ('width', 'height', 'fps', 'pix_fmt')):
        raise ValueError('incompatible video formats')
    quality.compare(Path('.'), test, base)
    if not test['ok']:
        raise ValueError(test['issues'])
    fields = ('file_equal', 'video_equal', 'audio_equal', 'ssim_mean', 'ssim_min', 'ssim_frames', 'ssim_min_frame')
    result = {k: test['vs_default'][k] for k in fields}
    if not all(math.isfinite(result[k]) for k in ('ssim_mean', 'ssim_min')):
        raise ValueError('nonfinite SSIM')
    return result
