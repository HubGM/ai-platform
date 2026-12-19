"""E15 CPU round-trip of full-sized SP2 Q/K/V slots, with identity attention."""
import csv
from math import prod
import os
from pathlib import Path
import sys

if __name__ == '__main__':
    os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2')
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import e12_sp
import e15_ce
from e15_shapes import ROWS, SPLITS, shape


def roundtrip(torch, buffers, rows, first, seed):
    active = 4*prod(shape(rows))
    tails = [buf[active:].clone() for buf in buffers]
    slots = [e15_ce.views(buf, rows, first) for buf in buffers]
    gen = torch.Generator().manual_seed(seed)
    # Each int16 holds an arbitrary 16-bit payload, including sign bits.
    # Check destination/source order independently of the inverse operation.
    expected = None
    for j in range(3):
        inputs = [torch.randint(-32768, 32768, shape(rows), generator=gen, dtype=torch.int16)
                  for _ in range(2)]
        for src, x in enumerate(inputs):
            for i, (offset, n) in enumerate(((0, first), (first, 14-first))):
                packed = e12_sp.pack(x, offset, n)
                for dst in range(2):
                    slots[dst][i][j, src].copy_(packed[dst])
                    start = dst*14+offset
                    if not torch.equal(slots[dst][i][j, src], x[0, :, start:start+n]):
                        raise ValueError('misdirected SP input')
        if j == 0:
            expected = inputs
    for src in range(2):
        for dst in range(2):
            for i in range(2):
                slots[dst][i][3, src].copy_(slots[src][i][0, dst])
    for dst in range(2):
        actual = e12_sp.restore([x[3] for x in slots[dst]])
        if not torch.equal(actual, expected[dst]) or not torch.equal(buffers[dst][active:], tails[dst]):
            raise ValueError('SP2 round-trip or workspace tail mismatch')
    return dict(device='cpu', rows=rows, first=first, second=14-first, peers=2,
                capacity_mib=e15_ce.WORKSPACE_MIB, active_mib=active*2/2**20,
                output_elements=2*prod(shape(rows)), exact=True, tail_intact=True)


def main():
    import torch
    buffers = [torch.full((e15_ce.CAPACITY,), -1, dtype=torch.int16) for _ in range(2)]
    writer = None
    for i, first in enumerate(SPLITS):
        for j, rows in enumerate(ROWS if i%2 else ROWS[::-1]):
            row = roundtrip(torch, buffers, rows, first, 1209+2*i+j)
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator='\n')
                writer.writeheader()
            writer.writerow(row)
            sys.stdout.flush()


if __name__ == '__main__':
    main()
