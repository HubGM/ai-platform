"""Render the E12 rank-0 timeline from two private E12.3 run directories.

python3 -I -B workspace/h3/perf/e12_figure.py "$nccl" "$ce" > docs/h3/E12-timeline.svg
Only selected event intervals and aggregated trial statistics appear in the SVG.
"""
import argparse
import csv
from decimal import Decimal
import json
from math import isfinite
from pathlib import Path
from statistics import median
from xml.sax.saxutils import escape


def read(folder, mode, ce):
    trace = folder/'traces'/f'39777-{mode}_7-rank0.json'
    events = json.loads(trace.read_text(), parse_float=Decimal)['traceEvents']
    exchange, compute = [], []
    for event in events:
        if event['ph'] != 'X':
            continue
        name, cat = event['name'].lower(), event.get('cat')
        args = event.get('args', {})
        if cat == 'kernel' and 'cudnn' in name and 'sdpa' in name:
            lane = compute
        elif ce and cat == 'gpu_memcpy' and name.startswith('memcpy ptop'):
            if (args['fromDevice'], args['inDevice'], args['toDevice'], args['bytes']) != (0, 0, 2, 35667968):
                raise ValueError('Unexpected peer copy route or size')
            lane = exchange
        elif not ce and cat == 'kernel' and 'nccldevkernel_sendrecv' in name:
            lane = exchange
        else:
            continue
        if cat == 'kernel' and args['device'] != 0:
            raise ValueError('Unexpected GPU')
        lane.append((event['ts'], event['ts'] + event['dur']))

    # Q0 K0 V0 Q1 K1 V1 O0 O1. Exclude local copies, barriers and layout kernels.
    for lane, count in [(exchange, 8), (compute, 2)]:
        lane.sort()
        if len(lane) != count or any(a >= b for a, b in lane) or any(
                a[1] > b[0] for a, b in zip(lane, lane[1:])):
            raise ValueError('Expected disjoint intervals on each lane')
    zero = exchange[0][0]
    tx, sd = [[(float(a-zero)/1000, float(b-zero)/1000) for a, b in lane] for lane in (exchange, compute)]
    shared = sum(max(0, min(b,d)-max(a,c)) for a,b in tx for c,d in sd)
    if any(not 0 <= a < b <= 80 for a,b in tx+sd):
        raise ValueError('Trace outside chart window')
    with (folder/'trials.csv').open() as src:
        trials = [r for r in csv.DictReader(src) if r['valid']=='39777' and r['name']==mode+'_7']
    if sorted((int(r['layer']), int(r['step'])) for r in trials) != [
            (layer, step) for layer in (0,24,49) for step in range(30)]:
        raise ValueError('Expected three sets of 30 trials')
    times = [float(r['slowest_ms']) for r in trials]
    if not all(isfinite(v) and v > 0 for v in times):
        raise ValueError('Invalid timing')
    return tx, sd, shared, median(times)


BG, PANEL, WHITE, TEXT = '#0d192c', '#15263e', '#f4f8ff', '#c1d2ec'
INPUT, OUTPUT, SDPA = '#65dbce', '#ffbd76', '#a6baff'


def render(folders):
    print('<svg xmlns="http://www.w3.org/2000/svg" width="1140" height="782" viewBox="0 0 1140 782" '
          'role="img" aria-labelledby="title desc">')
    print('<title id="title">H3 Ulysses attention on two groups of seven heads</title>')
    print('<desc id="desc">Rank 0 serial and overlapped traces. NCCL bars measure kernel lifetime. '
          'Copy engine bars measure peer DMA. Separate four-GPU medians are below.</desc>')
    print('<g font-family="Inter,Segoe UI,Arial,DejaVu Sans,sans-serif" style="font-variant-numeric:tabular-nums">')

    def text(x, y, label, size=16, color=TEXT, bold=False, anchor='start'):
        print(f'<text x="{x:g}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}" '
              f'font-weight="{700 if bold else 400}">{escape(label)}</text>')

    def rect(x, y, w, h, color, r=0, title=''):
        note = f'<title>{escape(title)}</title>' if title else ''
        print(f'<rect x="{x:.3f}" y="{y}" width="{w:.3f}" height="{h}" rx="{r}" fill="{color}">{note}</rect>')

    rect(0, 0, 1140, 782, BG, 16)
    text(28, 43, 'H3  /  Ulysses communication and attention', 28, WHITE, True)
    text(1112, 41, 'E12   ·   BF16   /   7 + 7 heads', 18, TEXT, True, 'end')
    text(29, 79, 'Rank 0   ·   39,777 valid K/V rows   ·   Synthetic inputs', 17)
    for x, label, color in [(580,'Q, K, V input',INPUT), (755,'Output',OUTPUT), (892,'cuDNN SDPA',SDPA)]:
        rect(x, 65, 17, 16, color, 3)
        text(x+25, 79, label, 17, WHITE)
    times = []
    for j, folder in enumerate(folders):
        y = 103 + j*235
        rect(18, y, 1104, 222, PANEL, 12)
        label = 'Copy engine  /  Memcpy PtoP events' if j else 'NCCL  /  SendRecv kernel duration'
        note = 'Peer DMA only. Local copies and barriers excluded.' if j else 'A running kernel can spend time waiting for its peer.'
        text(36, y+31, label, 20, WHITE, True)
        text(1101, y+30, note, 16, TEXT, False, 'end')
        text(36, y+62, 'Time (ms)', 15)
        text(1050, y+62, 'Shared time', 15, TEXT, True, 'middle')
        for tick in range(0, 81, 10):
            x = 158 + tick*10
            text(x, y+62, str(tick), 15, TEXT, False, 'middle')
            rect(x, y+70, 1, 137, '#354965')
        pair = []
        for i, mode in enumerate(('serial', 'overlap')):
            tx, sd, shared, elapsed = read(folder, mode, bool(j))
            pair.append(elapsed)
            row = y + 75 + 75*i
            text(36, row+31, ('Serial', 'Overlap')[i], 17, WHITE, True)
            text(1050, row+31, f'{shared:.2f} ms', 17, WHITE, True, 'middle')
            for k, (a,b) in enumerate(tx):
                x, width = 158+a*10, (b-a)*10
                label = 'QKVQKVOO'[k]
                group = (k//3 if k < 6 else k-6) + 1
                rect(x, row, width, 23, INPUT if k<6 else OUTPUT, 2,
                     f'{label} group {group} · {a:.3f}–{b:.3f} ms')
                text(x+width/2, row+16, label, 12, BG, True, 'middle')
            for k, (a,b) in enumerate(sd,1):
                rect(158+a*10, row+27, (b-a)*10, 25, SDPA, 3)
                text(158+(a+b)*5, row+45, f'SDPA {k}   ·   {b-a:.2f} ms', 15, BG, True, 'middle')
        times.append(pair)
    text(30, 601, 'Four-GPU timings with profiling off', 21, WHITE, True)
    text(1110, 600, 'Median of 90 trials, using the slowest rank in each trial', 16, TEXT, False, 'end')
    for j, (a,b) in enumerate(times):
        x = 18 + 560*j
        rect(x, 620, 544, 85, PANEL, 10)
        text(x+19, 647, ('NCCL', 'Copy engine')[j], 17, WHITE, True)
        text(x+19, 683, f'{a:.3f} → {b:.3f} ms', 25, WHITE, True)
        text(x+522, 681, f'{a-b:.3f} ms saved', 19, INPUT, True, 'end')
    text(30, 737, 'Each trace starts at its first displayed exchange. Overlap measures time shared with SDPA.', 16)
    text(30, 762, 'Profiler traces illustrate scheduling. The timing comparison uses serial and overlapped runs of the same split.', 16)
    print('</g></svg>')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('nccl', type=Path)
    parser.add_argument('ce', type=Path)
    args = parser.parse_args()
    render((args.nccl, args.ce))
