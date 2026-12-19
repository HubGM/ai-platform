"""CPU-only E15.1 local TP2 arithmetic check. Never exports a GPU policy or timing."""
import csv
import os
from pathlib import Path
import sys

if __name__ == '__main__':
    os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from e15_shapes import NEW, full_layer


def simulate(torch, peers, chunks):
    """Sum both TP shards explicitly on CPU. Keep one chunk's intermediates at a time."""
    left, right = peers
    if chunks not in (1, 2, 4, 8) or len(left.a) % chunks:
        raise ValueError('unsupported TP split')
    output = torch.empty_like(left.a)
    size = len(output)//chunks
    for start in range(0, len(output), size):
        part = slice(start, start+size)
        a = left.a[part] + right.a[part]
        (skip, b0), (other, b1) = (x.compute(a, x.residual[part], x.indices[part]) for x in peers)
        if not torch.equal(skip.view(torch.int16), other.view(torch.int16)):
            raise ValueError('TP residual mismatch')
        output[part] = left.finish(skip, b0+b1, left.indices[part])
    if not torch.isfinite(output).all():
        raise ValueError('nonfinite CPU output')
    return output


def probe(torch, build, layer, sp):
    peers = [build('cpu', rank, sp, layer=layer) for rank in (0, 1)]
    reference = simulate(torch, peers, 1)
    for chunks in (2, 4, 8):
        candidate = simulate(torch, peers, chunks)
        mask = reference.view(torch.int16) != candidate.view(torch.int16)
        yield dict(device='cpu', layer=layer, sp=sp, rows=len(reference), chunks=chunks,
                   rows_per_chunk=len(reference)//chunks, elements=reference.numel(),
                   differing=int(mask.sum()), differing_rows=int(mask.any(dim=1).sum()))


def main():
    if os.environ.get('H3_RESEARCH') != '1':
        raise RuntimeError('use bin/with-h3-research')
    import torch
    with torch.inference_mode(), full_layer(NEW) as build:
        writer = None
        for layer in (0, 24, 49):
            for sp in (0, 1):
                for row in probe(torch, build, layer, sp):
                    if writer is None:
                        writer = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator='\n')
                        writer.writeheader()
                    writer.writerow(row)
                    sys.stdout.flush()


if __name__ == '__main__':
    main()
