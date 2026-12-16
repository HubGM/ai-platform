"""Run NUMA-local STREAM-like tests, with all artifacts stored on the data disk.

This is a custom STREAM-like benchmark, not the upstream STREAM program.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import statistics
import subprocess
import time

ROOT = Path(__file__).resolve().parent
DEFAULT_LOGS = ROOT.parents[2] / 'logs/cpu-memory'


def command(node, elements, target=None):
    cmd = ['numactl', f'--physcpubind={node * 32}-{node * 32 + 31}',
           f'--membind={node}', str(ROOT / 'stream_local'), str(elements)]
    if target is not None:
        cmd.append(str(target))
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS='32', OMP_PROC_BIND='true', OMP_WAIT_POLICY='PASSIVE',
               OMP_PLACES=','.join('{' + str(cpu) + '}' for cpu in range(node * 32, node * 32 + 32)))
    return cmd, env


def collect(proc, cmd, env, node, mode, trial, output):
    stdout, stderr = proc.communicate(timeout=60)
    prefix = f'{mode}-node{node}-r{trial}'
    (output / (prefix + '.stdout')).write_text(stdout)
    (output / (prefix + '.stderr')).write_text(stderr)
    if proc.returncode:
        raise RuntimeError(f'{cmd}: {stderr}')
    result = json.loads(stdout)
    if result['bad_elements']:
        raise RuntimeError(f'Data check failed in {prefix}')
    return {'trial': trial, 'mode': mode, 'node': node, 'command': cmd,
            'environment': {k: v for k, v in env.items() if k.startswith('OMP_')},
            'exit_code': proc.returncode, 'result': result}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--elements', type=int, default=1 << 27)
    args = parser.parse_args()
    if args.repeats < 1 or args.elements < 1:
        parser.error('Positive counts are required')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output = DEFAULT_LOGS / ('repeat-' + stamp)
    output.mkdir(parents=True)
    build = ['gcc', '-O3', '-march=native', '-fopenmp', str(ROOT / 'stream_local.c'),
             '-lm', '-o', str(ROOT / 'stream_local')]
    subprocess.run(build, check=True)
    (output / 'build.json').write_text(json.dumps(build, indent=2))
    records = []
    for trial in range(1, args.repeats + 1):
        for node in [0, 1]:
            cmd, env = command(node, args.elements)
            proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            records.append(collect(proc, cmd, env, node, f'numa{node}', trial, output))
        target = time.time() + 3
        launched = []
        for node in [0, 1]:
            cmd, env = command(node, args.elements, target)
            proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            launched.append((proc, cmd, env, node))
        for proc, cmd, env, node in launched:
            records.append(collect(proc, cmd, env, node, 'dual_concurrent', trial, output))
        (output / 'runs.json').write_text(json.dumps(records, indent=2))
    print(output)
    print('All data checks passed')


if __name__ == '__main__':
    main()
