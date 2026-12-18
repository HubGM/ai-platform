"""Offline E2 page integrity, with synthetic bytes and no GPU or media dependency."""
import base64
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest

import gallery


class GalleryTest(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        base, test = 'A-default', 'A-buf1'
        self.data = dict(ok=True, order='0,3,1,4', base=base, test=test,
                         launch_order=[test,base], override={'NCCL_BUFFSIZE':'1048576'},
                         samples={}, summary={})
        self.clips = {}
        for name in (base,test):
            folder = self.root/name
            folder.mkdir()
            cfg = dict(order=self.data['order'],ready_s=75,variant=name)
            (folder/'config.json').write_text(json.dumps(cfg))
            self.data['summary'][name] = dict(medians=dict(api_s=34),totals=dict(api_s=103),
                                              peak_mib=50127,max_c=70)
            rows = self.data['samples'][name] = dict(warm1=dict(api_s=50),warm2=dict(api_s=34))
            for shot in gallery.SCENES:
                clip = (name+shot).encode()
                sha = hashlib.sha256(clip).hexdigest()
                self.clips[sha] = clip
                (folder/shot).mkdir()
                (folder/shot/'h3.mp4').write_bytes(clip)
                media = dict(sha256=sha,ok=True,audio=dict(rms_dbfs=-32.1))
                if name==test:
                    media['vs_default'] = dict(
                        request_equal=True,reference_sha256=self.data['samples'][base][shot]['sha256'],
                        ssim_frames=124,ssim_mean=.95,ssim_min=.9,ssim_min_frame=120,
                        audio_equal=False,video_equal=False)
                rows[shot] = dict(variant=name,shot=shot,warmup=False,seed=42,sha256=sha,media=media,
                                  api_s=34,engine_s=33,encode_s=.4,gpu_wh=10,peak_mib=50127,
                                  job='private-id',devices={'secret-uuid':{}})
        (self.root/'protocol.csv').write_text('shot\nbowl\n')

    def build(self):
        (self.root/'protocol.json').write_text(json.dumps(self.data))
        gallery.build_protocol(self.root)
        return (self.root/'compare.html').read_text()

    def test_render(self):
        page = self.build()
        self.assertNotIn('private-id',page)
        self.assertNotIn('secret-uuid',page)
        self.assertIn('NCCL_BUFFSIZE=1048576',page)
        self.assertIn('A-buf1 → A-default',page)
        clips = re.findall(r'id="clip-([0-9a-f]+)">([^<]+)</script>',page)
        self.assertEqual({k:base64.b64decode(v) for k,v in clips},self.clips)

    def test_compile_experiment(self):
        self.data.pop('override')
        self.data['summary']['A-default']['recompile_limit_hits'] = 4
        self.data['summary']['A-buf1']['recompile_limit_hits'] = 0
        (self.root/'A-buf1').rename(self.root/'A-guard')
        config = self.root/'A-guard/config.json'
        config.write_text(config.read_text().replace('A-buf1','A-guard'))
        (self.root/'compile.json').write_text(json.dumps(self.data).replace('A-buf1','A-guard'))
        (self.root/'compile.csv').write_text('shot\nbowl\n')
        gallery.build_protocol(self.root,compile_study=True)
        page = (self.root/'compare.html').read_text()
        self.assertIn('"series":"E3"',page)
        self.assertIn('从 4 变为 0',page)
        self.assertIn('download="compile.csv"',page)
        self.assertNotIn('NCCL_BUFFSIZE',page)

    def test_refuse_broken_pairs(self):
        self.data['samples']['A-buf1']['bowl']['media']['vs_default']['reference_sha256'] = 'stale'
        with self.assertRaises(ValueError):
            self.build()
        self.assertFalse((self.root/'compare.html').exists())

    def test_refuse_replaced_clip(self):
        (self.root/'A-default/aerial/h3.mp4').write_bytes(b'changed')
        with self.assertRaises(ValueError):
            self.build()
        self.assertFalse((self.root/'compare.html').exists())
