"""Join per-device nvidia-smi samples to wall time for each request, UTC."""
import csv
import datetime as dt
from statistics import mean


def read(path, expected=(5,6,8,9)):
    devices = {}
    with path.open() as f:
        lines = csv.reader(f, skipinitialspace=True)
        header = next(lines)
        if [key.split()[0] for key in header] != ['timestamp', 'index', 'memory.used', 'utilization.gpu',
                'power.draw', 'temperature.gpu', 'clocks.current.sm', 'pcie.link.gen.current',
                'pcie.link.width.current']:
            raise ValueError(header)
        for row in lines:
            if not row:
                continue
            if len(row) != 9:
                raise ValueError(row)
            stamp = dt.datetime.strptime(row[0], '%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=dt.timezone.utc)
            values = (stamp.timestamp(), *map(float, row[2:]))
            series = devices.setdefault(int(row[1]), [])
            if series and series[-1][0] >= values[0]:
                raise ValueError('non-monotonic sampling')
            series.append(values)
    if len(expected) not in (2, 4) or len(set(expected)) != len(expected) or set(devices) != set(expected):
        raise ValueError('incomplete device set')
    return devices


def measure(series, start, end):
    """Estimate power with trapezoids, interpolating both request boundaries."""
    if not series[0][0] <= start < end <= series[-1][0]:
        raise ValueError('request window not covered')
    n, joules, gap = 0, 0., 0.
    for before, after in zip(series, series[1:]):
        a, b = before[0], after[0]
        lo, hi = max(a, start), min(b, end)
        if hi <= lo:
            continue
        n += 1
        gap = max(gap, b-a)
        avg = before[3] + (after[3]-before[3]) * ((lo-a)+(hi-a))/(2*(b-a))
        joules += (hi-lo)*avg
    if n < 2 or gap > 2.0:
        raise ValueError(f'telemetry gap {gap:.3f}s')
    rows = [r for r in series if start <= r[0] <= end]
    busy = [r for r in rows if r[2] >= 50]
    return dict(samples=len(rows), busy=len(busy), max_gap_s=round(gap,3),
                peak_mib=int(max(r[1] for r in rows)),
                mean_util_pct=round(mean(r[2] for r in rows),2),
                mean_w=round(joules/(end-start),2), wh=round(joules/3600,5),
                max_c=int(max(r[4] for r in rows)),
                busy_sm_mhz=round(mean(r[5] for r in busy)) if busy else None,
                gen5x16_busy=sum(r[6:] == (5,16) for r in busy),
                other_links=','.join(sorted({f'{int(r[6])}x{int(r[7])}' for r in busy if r[6:]!=(5,16)})))


def summarize(devices, timing):
    stats = {gpu:measure(s, timing['start_epoch'], timing['end_epoch']) for gpu,s in devices.items()}
    rows = list(stats.values())
    return stats, dict(peak_mib=max(r['peak_mib'] for r in rows), gpu_wh=round(sum(r['wh'] for r in rows),4),
                       avg_util_pct=round(mean(r['mean_util_pct'] for r in rows),1),
                       max_c=max(r['max_c'] for r in rows),busy_samples=sum(r['busy'] for r in rows),
                       gen5x16_busy=sum(r['gen5x16_busy'] for r in rows))
