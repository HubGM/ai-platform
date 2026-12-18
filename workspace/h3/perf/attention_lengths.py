"""Reconstruct main-DiT lengths for the local E2 single-first-frame FL2VA runs.

Offline CPU only. These are derived lengths, not captured attention inputs.
The two text-refiner layers use their own (unpadded) sequence. No model
weights, archived command or inference service are used.
"""
import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[3]
MODEL = ROOT / 'models/MiniMax-H3/FL2VA'
SHOTS = ('bowl', 'aerial', 'keeper')
EXPECTED = dict(model=str(MODEL), width='1344', height='768', num_frames='120',
                fps='24', n='1', guidance_scale='1.0', true_cfg_scale='1.0',
                num_inference_steps='4')
EXTRA = dict(task='fl2va', frame_indices=[0], audio_flow_shift=3.0, latent_upscale=False)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def check_config(cmd):
    require(cmd[3:6] == ['vllm', 'serve', str(MODEL)], 'expected local FL2VA')
    for flag, value in [('--task-type', 'fl2va'), ('--num-gpus', '4'),
                        ('--tensor-parallel-size', '2'), ('--usp', '2'), ('--ring', '1'),
                        ('--diffusion-attention-backend', 'CUDNN_ATTN')]:
        require(cmd.count(flag) == 1 and cmd[cmd.index(flag)+1:cmd.index(flag)+2] == [value],
                'unexpected ' + flag)


def lengths(fields, count):
    """Follow time_request.py, preprocessing.py and packed_sequence.py in vllm-omni 0.34."""
    require(all(fields.get(k) == v for k, v in EXPECTED.items()), 'not an E2 first-frame request')
    require(json.loads(fields['extra_params']) == EXTRA and
            not set(fields) - (set(EXPECTED) | {'prompt', 'extra_params', 'lora', 'flow_shift',
                'vae_use_slicing', 'vae_use_tiling', 'return_stage_metrics', 'seed'}),
            'unexpected task, padding override or conditioning')
    prompt = fields['prompt']
    require(isinstance(prompt, str) and prompt.strip() and prompt == prompt.strip(), 'invalid prompt')
    frames = int(fields['num_frames'])
    frames += (5-frames) % 17
    video_t = (frames-5)//17 * 5 + 2
    audio_t = round(frames / int(fields['fps']) * 40)
    # Qwen3-VL: one 16x16 grid with merge_size=2, one <Picture 1>
    # label and two boundary tokens. H3: VAE stride 16 and patch 2x2.
    grid = (int(fields['height'])//32) * (int(fields['width'])//32)
    tokens = count(prompt)
    text = count('<Picture 1>: ') + grid + 2 + tokens
    used = text + (video_t+1)*grid + 2*audio_t
    padding = (-used) % 64
    return tokens, text, used, used+padding, padding


def requests(session):
    from PIL import Image

    plan = read(session/'plan.json')
    variants = plan['variants']
    require(len(variants) == 2 and len(set(variants)) == 2 and 'A-default' in variants
            and all(re.fullmatch(r'A-[a-zA-Z0-9_-]+', v) for v in variants)
            and plan['measured'] == 3, 'expected paired E2 run')
    for variant in variants:
        check_config(read(session/variant/'config.json')['cmd'])
    for shot in SHOTS:
        a, b = [read(session/v/shot/'request.json') for v in variants]
        require(a == b, shot + ' request differs between variants')
        image = session/'inputs'/Path(a['image']).name
        require(hashlib.sha256(image.read_bytes()).hexdigest() == a['sha256'], shot + ' image changed')
        with Image.open(image, formats=['PNG']) as frame:
            require(frame.size == (1344, 768) and not frame.is_animated, 'unexpected first frame')
        yield shot, a['fields']


def reconstruct(session):
    os.environ.update(CUDA_VISIBLE_DEVICES='', USE_TORCH='0', HF_HUB_OFFLINE='1',
                      TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    from transformers import Qwen2TokenizerFast

    versions = read(session/'versions.json')
    model = read(ROOT/'logs/setup/model-download-status.json')
    require(model['state'] == 'complete' and model['all_hashes_verified']
            and versions['model_revision'] == model['revision'], 'model revision not verified')
    require(versions['packages']['vllm-omni'] == version('vllm-omni') == '0.34.0',
            'recheck H3 packing formulas for this version')
    vision = read(MODEL/'processor/preprocessor_config.json')
    dit = read(MODEL/'transformer/config.json')
    require(vision['patch_size'] == 16 and vision['merge_size'] == 2
            and vision['size']['shortest_edge'] <= 1344*768 <= vision['size']['longest_edge']
            and dit['patch_size'] == [1, 2, 2] and dit['num_attention_heads'] == 56
            and dit['attention_head_dim'] == 128, 'unexpected encoder or DiT geometry')
    tokenizer = Qwen2TokenizerFast.from_pretrained(str(MODEL), subfolder='tokenizer', local_files_only=True)

    def count(text):
        return len(tokenizer(text, add_special_tokens=False)['input_ids'])

    return [(shot, *lengths(fields, count)) for shot, fields in requests(session)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', type=Path, help='paired E2 protocol-* directory')
    args = parser.parse_args()
    require(Path(sys.prefix).resolve() == ROOT/'envs/h3', 'use the isolated H3 interpreter')
    rows = reconstruct(args.session)
    print('Reconstructed single-request FL2VA main DiT (not runtime measurements)')
    print('shot     prompt_tokens  encoder_rows  valid_kv  packed  padding')
    for shot, tokens, text, used, packed, pad in rows:
        print(f'{shot:<8} {tokens:13} {text:13} {used:9} {packed:7} {pad:8}')


if __name__ == '__main__':
    main()
