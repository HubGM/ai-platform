"""E6 process-private imports for the pinned Ulysses2 FL2VA replay only."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import compile_patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LIB = ROOT/'envs/h3/lib/python3.12/site-packages'
BLOCK = compile_patch.MODULE
ULYSSES = 'vllm_omni.diffusion.attention.parallel.ulysses'
PINS = {
    BLOCK:compile_patch.PIN,
    ULYSSES:'247e6138968e0e2ebdd112a944cad90ee312fa896896bb2d43777379a61f7a26',
    'vllm_omni.diffusion.distributed.comm':'53afabcc07522efabb06d4174967c471f9fe956846ef65de0816f6868dbb1a9a',
    'vllm_omni.diffusion.layers.fused_qk_norm_rope':'a8abc96041f26625488ad79a69f0e1b1f6e0de12000b6ba485a8a4727df88b25',
}
LOADER = """import sys, importlib.util
from pathlib import Path
class E6Finder:
    def find_spec(self, fullname, path=None, target=None):
        if fullname in %r:
            filename = fullname.rsplit('.',1)[-1]+'.py'
            return importlib.util.spec_from_file_location(fullname, Path(__file__).with_name(filename))
sys.meta_path.insert(0,E6Finder())
""" % ((BLOCK, ULYSSES),)
RECEIPT = """
def _e6_receipt():
    import os, hashlib
    from pathlib import Path
    p = Path(__file__)
    (p.parent / f'{p.stem}.{os.getpid()}.sha256').write_text(hashlib.sha256(p.read_bytes()).hexdigest())
_e6_receipt()
"""

# Pass raw, strided Q/K and norm parameters to the eager attention boundary.
# A normal [T,28,128] view cannot represent the two disjoint head groups.
def replace(src, before, after):
    if src.count(before) != 1:
        raise ValueError('unexpected E6 source anchor')
    return src.replace(before, after)


def blocks(src):
    begin = src.index('        else:\n            q, k = fused_qk_norm_rope(')
    end = src.index('        return q, k, v, q_raw, k_raw', begin)
    src = src[:begin] + src[end:]
    src = replace(src,'        v: torch.Tensor,\n        *,\n        cu_seqlens: torch.Tensor,',
                  '        v: torch.Tensor,\n        *,\n        e6_table: torch.Tensor | None,\n        cu_seqlens: torch.Tensor,')
    src = replace(src,'        out = self._run_packed_attention(\n            q,\n            k,\n            v,',
                  '        out = self._run_packed_attention(\n            q, k, v, e6_table=rope_table,')
    src = replace(src,'        metadata = AttentionMetadata(','''        if e6_table is not None:
            if (num_requests != 1 or use_ring or gate_compress is not None or reference_kv_state is not None
                    or self.vdn is not None or q.shape not in ((19904,28,128),(19904,56,128)) or packed_total != 39808):
                raise RuntimeError("E6 only supports a single fixed FL2VA Ulysses request")
            extra["_e6"] = (self.q_norm.weight,self.k_norm.weight,e6_table,self.q_norm.variance_epsilon)
        metadata = AttentionMetadata(''')
    src = replace(src,'        return self.attention(\n            q.unsqueeze(0),',
                  '        result = self.attention(\n            q.unsqueeze(0),')
    return replace(src,'            metadata,\n        ).squeeze(0)', '''            metadata,
        ).squeeze(0)
        if "_e6" in extra:
            raise RuntimeError("E6 prepacked Q/K were not consumed")
        return result''')


EXCHANGE = '''
_e6_calls = 0
def _e6_exchange(pg, q, k, params, sync):
    import os
    import torch.distributed as dist
    from e6_pack import pack
    global _e6_calls
    def exchange(buf):
        out = torch.empty_like(buf)
        dist.all_to_all_single(out, buf, group=pg)
        if sync:
            current_omni_platform.synchronize()
        return out.view(1,39808,buf.shape[2],128)
    sends = pack(q.squeeze(0),k.squeeze(0),*params)
    result = exchange(sends[0]),exchange(sends[1])
    _e6_calls += 1
    if _e6_calls % 200 == 0:
        print(f"E6_QK pid={os.getpid()} calls={_e6_calls} tokens={q.shape[1]}",flush=True)
    return result
'''


def ulysses(src):
    start = src.index('                query = SeqAllToAll4D.apply(')
    end = src.index('                value = SeqAllToAll4D.apply(',start)
    original = ''.join('    '+line for line in src[start:end].splitlines(keepends=True))
    return src[:start]+'''                params = attn_metadata.extra.pop("_e6",None) if attn_metadata is not None else None
                if params is not None:
                    if is_joint or (ulysses_world_size,self._scatter_idx,self._gather_idx) != (2,2,1):
                        raise RuntimeError("E6 requires strict SP2")
                    query,key = _e6_exchange(self._ulysses_pg,query,key,params,self._use_sync)
                else:
'''+original+src[end:]+EXCHANGE


def files(variant):
    if variant not in ('A-qk','A-default'):
        raise ValueError('unknown Q/K experiment')
    payload = {'sitecustomize.py':LOADER.encode(),'e6_pack.py':(HERE/'qk_pack.py').read_bytes()}
    for name, expected in PINS.items():
        raw = (LIB/(name.replace('.','/')+'.py')).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError('unverified E6 source '+name)
        if name in (BLOCK,ULYSSES):
            text = raw.decode()
            if variant == 'A-qk':
                text = (blocks if name==BLOCK else ulysses)(text)
            payload[name.split('.')[-1]+'.py'] = (text+RECEIPT).encode()
    for key, data in payload.items():
        compile(data,key,'exec')
    return payload


def require_research():
    env = ROOT/'envs/h3-research'
    if (os.environ.get('H3_RESEARCH')!='1' or Path(sys.prefix)!=env
            or shutil.which('vllm')!=str(env/'bin/vllm')):
        raise RuntimeError('use bin/with-h3-research envs/h3-research/bin/python')


def configure(folder, env):
    require_research()
    path = folder/'qk-overlay'
    path.mkdir(mode=0o700)
    for name,data in files(folder.name).items():
        (path/name).write_bytes(data)
    env.update(PYTHONPATH=str(path),PYTHONDONTWRITEBYTECODE='1')


def verify(folder):
    path = folder/'qk-overlay'
    pids = {w['pid'] for w in json.loads((folder/'rank.json').read_text())['workers']}
    digest = hashlib.sha256()
    for name,data in files(folder.name).items():
        digest.update(data)
        if len(pids) not in (2,4) or (path/name).read_bytes()!=data:
            raise ValueError('invalid E6 rank count or overlay source')
        if name in ('ulysses.py','minimax_h3_blocks.py'):
            for pid in pids:
                receipt = path/f'{Path(name).stem}.{pid}.sha256'
                if not receipt.exists() or receipt.read_text()!=hashlib.sha256(data).hexdigest():
                    raise ValueError(f'missing or invalid E6 receipt {receipt}')
    return digest.hexdigest()
