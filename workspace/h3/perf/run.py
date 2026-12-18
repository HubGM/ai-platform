"""H3 E1 and single hot CUDA trace. Run via bin/h3-perf."""
from pathlib import Path
import argparse, datetime, fcntl, json, os, secrets, shlex, signal, socket, subprocess, sys, time
import requests

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PORT=18091
BASE=f'http://127.0.0.1:{PORT}/v1'
DEVICES='5,6,8,9'
ORDERS={'A':'5,8,6,9','B':DEVICES}
GROUPS={'numa1':ORDERS, 'numa0':{'A':'0,3,1,4','B':'0,1,3,4'}}
DEFAULT=['A-default','B-default','B-LOC','A-LOC']

sys.path.insert(0,str(HERE))
import audit, client, provenance, rank_check, trace_capture

def stamp():
    return datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')

def note(*args):
    print(stamp(),*args,flush=True)

def write(file,obj):
    tmp=file.with_suffix('.partial')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2))
    tmp.replace(file)

def smi(query,devices):
    return subprocess.check_output(['nvidia-smi','-i',devices,'--query-'+query,'--format=csv,noheader,nounits'],text=True,timeout=10)

def lock_names(group):
    if group=='numa0':
        return ['h3-perf','h3-0,1,3,4','h3-0,1,2,3']
    return ['h3-perf','h3-5,6,8,9','storyboard-8','h3-8,9']

def stop(proc):
    if proc.poll() is None:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=75)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid,signal.SIGTERM)
            proc.wait(timeout=45)

def run(folder,variant,data,diagnose,eager,trace=False,group='numa1'):
    order,policy=variant.split('-')
    order=GROUPS[group][order]
    devices=GROUPS[group]['B']
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(('127.0.0.1',PORT))
    log=folder/'server.log'
    env=dict(os.environ,H3_PARTITION='FrameTurbo4',H3_GPU_GROUP=group,CUDA_DEVICE_ORDER='PCI_BUS_ID',
             H3_FRAME4_MODE='eager' if eager else 'default',
             H3_NCCL_PROFILE='default',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',VLLM_NO_USAGE_STATS='1',
             VLLM_API_KEY=secrets.token_hex(24),VLLM_OMNI_SERVER_STORAGE__PATH=str(folder/'storage'),
             VLLM_WORKER_MULTIPROC_METHOD='spawn',VLLM_OMNI_VIDEO_SYNC_TIMEOUT='1800',PYTHONUNBUFFERED='1')
    for key in list(env):
        if key.startswith('NCCL_') or key.lower() in ('http_proxy','https_proxy','all_proxy'):
            del env[key]
    env['CUDA_VISIBLE_DEVICES']=order
    if policy=='LOC':
        env['NCCL_P2P_LEVEL']='LOC'
    cmd=shlex.split(subprocess.check_output([ROOT/'workspace/h3/serve_fl2va_4gpu.sh'],env=env,text=True).splitlines()[-1])
    cmd[cmd.index('--port')+1]=str(PORT)
    if trace:
        node=group[-1]
        if cmd[1:3]!=['--cpunodebind='+node,'--membind='+node]:
            raise RuntimeError('incorrect NUMA binding')
        trace_capture.configure(folder,cmd,env)
    if diagnose:
        cmd.append('--enable-diffusion-pipeline-profiler')
        env.update(NCCL_DEBUG='INFO',NCCL_DEBUG_SUBSYS='INIT,GRAPH,P2P,SHM',
                   NCCL_DEBUG_FILE=str(folder/'nccl.%h.%p.log'))
    if cmd.count('--enforce-eager') != int(eager):
        raise RuntimeError('unexpected compiler mode')
    if cmd[cmd.index('--host')+1]!='127.0.0.1' or '--omni' not in cmd:
        raise RuntimeError('unexpected launch configuration')
    with (folder/'preflight.json').open('w') as preflight:
        subprocess.run([sys.executable,'-I','-B',ROOT/'workspace/h3/preflight.py','--require-model','--gpus',devices],
                       check=True,stdout=preflight)
    (folder/'devices.csv').write_text(smi('gpu=index,uuid,pci.bus_id',devices))
    with requests.Session() as session,log.open('wb') as fp,(folder/'telemetry.csv').open('w') as tele:
        session.trust_env=False
        session.headers['Authorization']='Bearer '+env['VLLM_API_KEY']
        meta={'variant':variant,'order':order,'policy':policy,'cmd':cmd,'started':stamp(),
              'diagnose':diagnose,'eager':eager,'trace':trace,'gpu_group':group,'start_epoch':time.time()}
        write(folder/'config.json',meta)
        note('starting',variant,folder)
        fields='timestamp,index,memory.used,utilization.gpu,power.draw,temperature.gpu,clocks.current.sm,pcie.link.gen.current,pcie.link.width.current'
        monitor=subprocess.Popen(['nvidia-smi','-i',devices,'--query-gpu='+fields,'--format=csv,nounits','-lms','500'],stdout=tele)
        server=None
        try:
            start=time.monotonic()
            server=subprocess.Popen(cmd,env=env,stdout=fp,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
            while time.monotonic()-start<2100:
                if server.poll() is not None:
                    raise RuntimeError(f'startup failed, see {log}')
                try:
                    r=session.get(BASE+'/models',timeout=2)
                    if r.ok and any(x['id']==cmd[5] for x in r.json()['data']):
                        break
                except requests.RequestException:
                    pass
                time.sleep(.5)
            else:
                raise TimeoutError('model readiness')
            meta.update(ready_epoch=time.time(),ready_s=round(time.monotonic()-start,3),pid=server.pid)
            write(folder/'config.json',meta)
            note('ready',variant,meta['ready_s'])
            (folder/'pids.csv').write_text(smi('compute-apps=gpu_uuid,pid',devices))
            write(folder/'rank.json',rank_check.check_directory(folder,order))
            audit.capture(folder)
            client.measure(folder,session,BASE,meta,data)
        finally:
            try:
                if server is not None:
                    stop(server)
            finally:
                monitor.terminate()
                monitor.wait(timeout=15)
    for _ in range(60):
        if not smi('compute-apps=gpu_uuid,pid',devices).strip() and all(int(x)<100 for x in smi('gpu=memory.used',devices).splitlines()):
            note('released',variant)
            if trace and ((folder/'trace_control.json').exists() or not (folder.parent/'STOP').exists()):
                trace_capture.verify(folder)
            return
        time.sleep(1)
    raise RuntimeError('devices not idle after exit')

def main():
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--diagnose',action='store_true',help='collect NCCL routes and stage profiling, separate from timing')
    mode.add_argument('--eager',action='store_true',help='measure --enforce-eager without profiling (default A-default only)')
    mode.add_argument('--trace',action='store_true',help='trace one hot A-default bowl request after warmup')
    mode.add_argument('--control',action='store_true',help='same warmup and bowl as --trace, without profiler')
    parser.add_argument('--gpu-group',choices=sorted(GROUPS),help='trace or control only, default numa1')
    source=parser.add_mutually_exclusive_group()
    source.add_argument('--replay',type=Path,help='use archived inputs and prompt seeds from a previous E1 directory')
    source.add_argument('--first-frame',type=Path,help='trace or control only, absolute path to a 1344x768 PNG')
    parser.add_argument('variants',nargs='*',help=', '.join(DEFAULT))
    args=parser.parse_args()
    pair=args.trace or args.control
    if not pair and (args.gpu_group or args.first_frame):
        parser.error('--gpu-group and --first-frame require --trace or --control')
    group=args.gpu_group or 'numa1'
    variants=args.variants or (['A-default','A-LOC'] if args.diagnose else ['A-default'] if args.eager or pair else DEFAULT)
    if pair and variants!=['A-default']:
        parser.error('--trace and --control only support A-default')
    if any(v not in DEFAULT for v in variants) or len(set(variants))!=len(variants):
        parser.error('use one or more of '+str(DEFAULT))
    if ROOT.stat().st_dev==Path('/').stat().st_dev or ROOT!=Path.cwd():
        raise RuntimeError('check data disk')
    if args.replay is not None:
        data=client.replay(args.replay)
        if pair:
            data=[r for r in data if r[0] in ('warm1','bowl')]
    else:
        data=client.trace_inputs(args.first_frame) if pair else client.fixtures()
    if pair and [r[0] for r in data]!=['warm1','bowl']:
        parser.error('expected warm1 followed by bowl')
    locks=[]
    for name in lock_names(group):
        lock=(ROOT/'locks'/(name+'.lock')).open('a')
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        locks.append(lock)
    kind='trace' if args.trace else 'control' if args.control else 'profile' if args.diagnose else 'eager' if args.eager else 'perf'
    session=ROOT/'outputs/h3/experiments'/(kind+'-'+stamp())
    session.mkdir()
    provenance.save(session,data,GROUPS[group]['B'])
    logdir=ROOT/'logs/h3/perf'
    logdir.mkdir(parents=True,exist_ok=True)
    (logdir/('latest' if kind=='perf' else kind+'-latest')).write_text(session.name)
    write(session/'plan.json',dict(variants=variants,orders=GROUPS[group],diagnose=args.diagnose,eager=args.eager,
          trace=args.trace,control=args.control,gpu_group=group,warmups=1 if args.diagnose or pair else 2,
          measured=1 if args.control else 0 if args.diagnose or args.trace else 3))
    for variant in variants:
        if (session/'STOP').exists():
            break
        path=session/variant
        path.mkdir()
        run(path,variant,data,args.diagnose,args.eager,args.trace,group)
    if (session/'STOP').exists():
        note('stopped',session)
        return
    note('complete',session)

if __name__=='__main__':
    signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
    main()
