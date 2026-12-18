"""Private, serial, request-scoped H3 API. No workers read the test client plan."""
import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import random
import re
import signal
import sys
import time

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import client
import e9_overlay
import e11_cache
import e11_tune
import e13_overlay
import provenance
import run
from report import ensure, load

CASES = {
    'standard': (1344, 768, 120, ('bowl','aerial','keeper')),
    'medium': (1120, 640, 96, ('bowl','aerial')),
    'small': (896, 512, 120, ('bowl','aerial')),
    'miss': (896, 512, 96, ('bowl',)),
}
HOLDOUT = 7840


def plan(rounds):
    """A deterministic, shuffled client workload, independent of worker scheduling."""
    ensure(type(rounds) is int and 1 <= rounds <= 50, 'invalid number of replay rounds')
    rng = random.Random(1209)
    specs = []
    for i in range(rounds+1):
        cases = list(CASES)
        if i:
            rng.shuffle(cases)
        for case in cases:
            w,h,f,shots = CASES[case]
            shot = 'warm1' if i==0 else shots[(i-1)%len(shots)]
            specs.append(dict(case=case, shot=shot, name=f'{shot}-{case}-{i:02}', width=w,
                              height=h, num_frames=f, warmup=i==0, cycle=i,
                              seed_offset=0 if case=='small' else 4096))
    return specs


def snapshot(key, mixed):
    table = e11_cache.load(e11_tune.CACHE/(key+'.json'), key)
    if mixed:
        ensure({19904,12128,8992} <= table.keys(), 'run the E11 calibrator first')
        table.pop(HOLDOUT, None)
    return table


def serve(folder, session, base, meta, server):
    """Provide credentials only for a manually requested, foreground localhost instance."""
    key = folder/'api.key'
    try:
        with key.open('x') as out:
            os.fchmod(out.fileno(), 0o600)
            out.write(session.headers['Authorization'].removeprefix('Bearer '))
        run.note('listening', base, 'credentials file', key)
        while not (folder.parent/'STOP').exists():
            ensure(server.poll() is None, 'server stopped')
            time.sleep(1)
    finally:
        key.unlink(missing_ok=True)


def cancel_probe(folder, session, base, payload, image):
    """Cancel only this probe's new job, after its first rank consensus, then wait for cleanup."""
    log = folder/'server.log'
    offset = log.stat().st_size
    job = client.checked(session.post(base+'/videos', data=payload, files={
        'input_reference': ('first_frame.png', image, 'image/png')}, timeout=90)).json()['id']
    ensure(re.fullmatch(r'[a-zA-Z0-9_-]+',job), 'invalid probe job')
    def block():
        with log.open('rb') as stream:
            stream.seek(offset)
            return stream.read().decode(errors='replace')
    deadline = time.monotonic()+120
    while block().count('E13_PICK') < 4 and time.monotonic() < deadline:
        time.sleep(.1)
    ensure(block().count('E13_PICK')==4 and 'E13_END' not in block(), 'cancel probe did not reach active state')
    start = time.monotonic()
    url = base+'/videos/'+job
    response = session.delete(url, timeout=90)
    if response.status_code==409:
        response = session.delete(url, timeout=90)
    client.checked(response)
    while block().count('E13_END') < 4 and time.monotonic() < deadline:
        time.sleep(.2)
    ensure(block().count('E13_END')==4, 'cancelled workers did not drain')
    status = session.get(url,timeout=10).status_code
    ensure(status==404,'cancelled job still present')
    run.write(folder/'cancel.json',dict(elapsed_s=time.monotonic()-start, status=status, job=job))
    run.note('cancel probe complete', status)


def mixed_client(specs, rows):
    inputs = {name:(path,image,prompt,seed) for name,path,image,prompt,seed in rows}
    def exercise(folder, session, base, meta, server):
        jobs = []
        for s in specs:
            path,image,prompt,seed = inputs[s['shot']]
            jobs.append((s['name'],path,image,prompt,seed+s['seed_offset']))
        # The server is already running. Only the client receives the benchmark sequence.
        log = folder/'server.log'
        pids = [r['pid'] for r in load(folder/'rank.json')['workers']]
        for i, (spec, job) in enumerate(zip(specs,jobs,strict=True)):
            if (folder.parent/'STOP').exists():
                break
            ensure(server.poll() is None, 'server stopped')
            offset = log.stat().st_size
            client.measure(folder,session,base,dict(meta,e9=[spec]),[job])
            with log.open('rb') as stream:
                stream.seek(offset)
                receipt = e13_overlay.receipts(stream.read().decode(errors='replace'),pids)
            path = folder/spec['name']
            req = load(path/'request.json')
            run.write(path/'receipt.json',receipt)
            run.note('receipt', i+1, receipt['tokens_per_rank'], receipt['chunks'], receipt['hit'])
            if i==0:
                cancel_probe(folder, session, base, dict(req['fields'], seed=str(job[-1]+8192)), job[2])
        time.sleep(.8)  # a final telemetry sample after the last download
    return exercise


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu-group', choices=('numa0',), required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--serve', action='store_true')
    mode.add_argument('--replay', type=Path)
    parser.add_argument('--sp-validation',type=Path,help='directory of the verified second E12 replay')
    parser.add_argument('--rounds', type=int, default=5)
    args = parser.parse_args()
    rows = client.replay(args.replay) if args.replay else []
    specs = plan(args.rounds) if rows else []
    with ExitStack() as stack:
        e11_tune.locked(stack)
        key = e11_tune.identity()[0]
        table = snapshot(key, bool(rows))
        sp = None
        if args.sp_validation:
            from e12_compare import sp_policy
            ensure(table.get(19904,{}).get('chunks')==4 and table[19904]['reuse'],
                   'need the E11 four-chunk policy')
            verify_dir=args.sp_validation.resolve()
            ensure(verify_dir.parent==e11_tune.OUTPUT and verify_dir.name.startswith('e12-'),
                   'expected local E12 record')
            sp=sp_policy(load(verify_dir/'e12-verified.json'),key)
        session = e11_tune.OUTPUT/('e13-'+run.stamp())
        folder = session/'A-service'
        folder.mkdir(parents=True)
        orders = run.GROUPS[args.gpu_group]
        provenance.save(session, rows, orders['B'])
        run.write(session/'plan.json',dict(variants=[folder.name],orders=orders,gpu_group=args.gpu_group,
                                           key=key, specs=specs, sp=sp, holdout=HOLDOUT if rows else None))
        run.write(folder/'policy.json',table)
        if sp:
            run.write(folder/'sp.json',sp)
        e9_overlay.files(folder)
        (run.ROOT/'logs/h3/perf/e13-latest').write_text(session.name)
        run.note('service',session,'cached lengths',sorted(table))
        run.run(folder,folder.name,[],False,False,group=args.gpu_group,
                service=mixed_client(specs,rows) if rows else serve)


if __name__=='__main__':
    signal.signal(signal.SIGTERM,lambda *_: sys.exit(143))
    main()
