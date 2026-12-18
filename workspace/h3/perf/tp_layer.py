"""TP2 slice of a BF16 H3 block, from local output projection through FFN.

Real FL2VA weights and FrameTurbo4 factors. Inputs, residual, combined indices
and the AdaLN lookup table are synthetic. Collectives belong to the scheduler.
"""
import json
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MODEL = ROOT/'models/MiniMax-H3/FL2VA/transformer'
TOKENS, HIDDEN, RANK, ALPHA = 19904, 5376, 128, 8
SEED = 1209
# Full (before TP) checkpoint output and input dimensions.
PROJECTIONS = {
    'attn.out_proj': ('attn.to_out.0', HIDDEN, 7168),
    'mlp.fc1': ('ff.net.0.proj', 28672, HIDDEN),
    'mlp.fc2': ('ff.net.2', HIDDEN, 14336),
}


def partition(w, a, b, tp_rank, packed):
    """Shard [out,in] base, [rank,in] A, [out,rank] B before copying to GPU."""
    if (tp_rank not in (0, 1) or w.ndim != 2 or a.ndim != 2 or b.ndim != 2
            or (b.shape[0], a.shape[1]) != w.shape or a.shape[0] != b.shape[1]
            or (w.shape[0] % 4 if packed else w.shape[1] % 2)):
        raise ValueError('invalid TP2 projection or LoRA dimensions')
    if packed:
        # FC1 rows are [all gate, all up]. Each rank gets half of BOTH.
        import torch
        def halves(t):
            return tuple(part.chunk(2, 0)[tp_rank] for part in t.chunk(2, 0))
        return torch.cat(halves(w)), a, halves(b)
    return w.chunk(2, 1)[tp_rank].contiguous(), a.chunk(2, 1)[tp_rank].contiguous(), (b,)


class Projection:
    def __init__(self, w, a, bs):
        self.w, self.a, self.bs = w, a, bs

    def __call__(self, x):
        import torch
        y = torch.nn.functional.linear(x, self.w)
        # Mirror OmniBaseLinearLayerWithLoRA._add_lora_delta at inference.
        # Runtime FC1 has two independently applied shrink/expand pairs.
        for target, b in zip(y.chunk(len(self.bs), -1), self.bs, strict=True):
            torch.addmm(target, x @ self.a.t(), b.t(), out=target)
        return y


def weights(device, tp_rank, layer):
    import torch
    from safetensors import safe_open
    index = json.loads((MODEL/'model.safetensors.index.json').read_text())['weight_map']
    adapter = runpy.run_path(str(HERE.parent/'turbo2/ready.py'))['check']('FrameTurbo4')

    def get(handle, key, shape):
        t = handle.get_tensor(key)
        if t.dtype != torch.bfloat16 or t.shape != shape:
            raise ValueError(f'unexpected BF16 tensor {key}')
        return t

    def base(name, shape):
        key = f'blocks.{layer}.{name}.weight'
        path = MODEL/index[key]
        if path.resolve().parent != MODEL.resolve():
            raise ValueError('unexpected checkpoint shard')
        with safe_open(path, framework='pt', device='cpu') as handle:
            return get(handle, key, shape)

    projections = {}
    with safe_open(adapter, framework='pt', device='cpu') as handle:
        meta = handle.metadata()
        if meta['key_format'] != 'minimax-h3-diffusers' or float(meta['alpha']) != ALPHA:
            raise ValueError('unexpected FrameTurbo4 adapter')
        for name, (target, out_dim, in_dim) in PROJECTIONS.items():
            prefix = f'transformer_blocks.{layer}.{target}.lora_'
            w, a, bs = partition(
                base(name, (out_dim, in_dim)),
                get(handle, prefix+'A.default.weight', (RANK, in_dim)),
                get(handle, prefix+'B.default.weight', (out_dim, RANK)),
                tp_rank, name == 'mlp.fc1')
            # At request scale 1, vLLM folds alpha/rank into each B once.
            projections[name] = Projection(w.to(device), a.to(device),
                                           tuple((b * (ALPHA/RANK)).to(device) for b in bs))
    return projections, base('norm2', (HIDDEN,)).to(device)


class Layer:
    def __init__(self, device, tp_rank, sp_rank, layer):
        import torch
        from vllm_omni.diffusion.layers.activation import SiluAndMul
        from vllm_omni.diffusion.layers.indexed_modulation import (
            indexed_gate, indexed_gate_rms_norm_scale_shift)

        if torch.device(device).type == 'cuda':
            from vllm.platforms import current_platform
            current_platform.import_kernels()  # Register torch.ops._C.silu_and_mul.
            self.act = SiluAndMul()
        else:
            self.act = SiluAndMul.forward_native
        self.gate_norm, self.gate = indexed_gate_rms_norm_scale_shift, indexed_gate
        projections, self.norm = weights(device, tp_rank, layer)
        self.fc1, self.fc2 = projections['mlp.fc1'], projections['mlp.fc2']

        def rand(seed, *shape):
            gen = torch.Generator(device=device).manual_seed(seed)
            return torch.randn(*shape, device=device, dtype=torch.bfloat16, generator=gen)

        # Preserve the stride of the six views returned by MiniMaxH3AdalnProj.
        # TP peers share residual, indices and table, but project different heads.
        table = rand(SEED, 3, 6*HIDDEN).mul_(0.1)
        _, _, self.gate_msa, self.shift_mlp, self.scale_mlp, self.gate_mlp = table.chunk(6, 1)
        self.indices = torch.arange(TOKENS, device=device).div(128, rounding_mode='floor').remainder(3)
        self.residual = rand(SEED+1+sp_rank, TOKENS, HIDDEN)
        heads = rand(SEED+3+2*sp_rank+tp_rank, TOKENS, 3584)
        self.a = projections['attn.out_proj'](heads)
        self.meta = dict(model='FL2VA', layer=layer, tokens=TOKENS, hidden=HIDDEN,
                         dtype='bfloat16', adapter='FrameTurbo4 v1.2', rank=RANK, alpha=ALPHA,
                         scale=1.0, synthetic_activations=True, synthetic_adaln=True, seed=SEED)

    def compute(self, a_reduced, residual, indices):
        new, h = self.gate_norm(residual, self.gate_msa, a_reduced, self.norm,
                                self.shift_mlp, self.scale_mlp, indices, 1e-5)
        return new, self.fc2(self.act(self.fc1(h)))

    def finish(self, residual_new, b_reduced, indices=None):
        return self.gate(residual_new, self.gate_mlp, b_reduced,
                         self.indices if indices is None else indices)


def build(device, tp_rank, sp_rank, layer=0):
    if tp_rank not in (0, 1) or sp_rank not in (0, 1) or not 0 <= layer < 50:
        raise ValueError('expected TP2, SP2 and block 0..49')
    return Layer(device, tp_rank, sp_rank, layer)
