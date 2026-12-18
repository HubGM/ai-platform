"""CPU-only timeline invariants. No dependency on a live capture."""
import hashlib
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest

import telemetry
import trace_stats as stats


def kernel(name, ts, dur, device=0):
    return dict(ph='X', cat='kernel', ts=ts, dur=dur, name=name, args=dict(device=device))


class TestTraceStats(unittest.TestCase):
    def test_nested_and_unsorted(self):
        comm = [(3000,8000),(1000,4000),(1000,1500),(8000,9000)]
        other = [(0,2500),(3000,3500),(10000,12000)]
        self.assertEqual(stats.merged(comm), [(1000,9000)])
        self.assertEqual(stats.overlap(comm,other),
                         dict(span_ms=12, busy_ms=11, gap_ms=1, nccl_ms=8,
                              non_nccl_ms=5, shared_ms=2, nccl_only_ms=6, overlap_pct=25))
        self.assertIsNone(stats.overlap([],other)['overlap_pct'])

    def test_clipping_and_exclusions(self):
        events = [kernel('ncclDevKernel_SendRecv', 500, 1000), kernel('foo', 0, 1000),
                  dict(kernel('copy', 0, 9000), cat='gpu_memcpy'),
                  dict(kernel('nccl:all_to_all', 0, 5000), cat='cpu_op'),
                  kernel('ncclDevKernel_AllReduce', 2000, 500),
                  kernel('ncclDevKernel_SendRecv', 2500, 1000), kernel('bar', 2900, 5000)]
        row = stats.summarize(events,0)
        self.assertEqual(row['kernels'],5)
        self.assertEqual(row['host_calls']['nccl:all_to_all'],1)
        self.assertEqual(row['full']['span_ms'],7.9)
        self.assertEqual(row['first_to_last_sendrecv']['span_ms'],3)
        self.assertEqual(row['first_to_last_sendrecv']['shared_ms'],1.1)
        self.assertEqual(row['full']['overlap_pct'],44)

    def test_incomplete(self):
        for event in [kernel('foo',0,-1), kernel('foo',0,float('nan')), kernel('foo',0,1,1)]:
            with self.assertRaises(ValueError):
                stats.summarize([event,kernel('nccl',2,5)],0)
        with self.assertRaisesRegex(ValueError,'expected both'):
            stats.summarize([kernel('foo',1,5)],0)

    def test_graph_ids_and_streams(self):
        a,b,c = kernel('ncclFoo',0,1),kernel('bar',1,1),kernel('baz',2,1)
        a['args'].update({'graph id':0,'stream':28})
        b['args'].update({'graph id':3,'stream':7})
        launches = [dict(ph='X',cat=category,name=fn) for category,fn in
                    [('cuda_runtime','cudaGraphLaunch'),('cuda_driver','cuGraphLaunch_ptsz'),
                     ('cpu_op','cudaGraphLaunch'),('cuda_runtime','cudaGraphCreate')]]
        row = stats.summarize([a,b,c,*launches],0)
        self.assertEqual(row['cuda_graph']['kernel_ids'],dict(zero=1,nonzero=1,unknown=1))
        self.assertEqual(row['cuda_graph']['launch_api_calls'],dict(cudaGraphLaunch=1,cuGraphLaunch_ptsz=1))
        self.assertEqual(row['kernel_streams'],{'nccl':{'28':1},'other':{'7':1,'unknown':1}})

    def test_metadata_and_clock(self):
        event = kernel('ncclDevKernel_SendRecv',1000,1000)
        event['args'].update({'Collective name':'all_to_allv','Process Group Ranks':'[0, 2]','Group size':2})
        events = [event, kernel('cudnn_sdpa', 2000, 2000)]
        row = stats.summarize(events,0,[0,3,1,4],(10,10,11))
        self.assertEqual(row['collectives'][0]['gpus'],[0,1])
        self.assertEqual(row['last_kernel_to_download_ms'],996)
        self.assertEqual(row['cudnn_sdpa']['union_ms'],2)
        with self.assertRaisesRegex(ValueError,'outside'):
            stats.summarize(events,0,[0,3,1,4],(10,11,12))

    def test_telemetry_tracks_selected_group(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)/'telemetry.csv'
            order = [0,3,1,4]
            path.write_text('timestamp,index,memory.used,utilization.gpu,power.draw,temperature.gpu,'
                            'clocks.current.sm,pcie.link.gen.current,pcie.link.width.current\n' +
                            ''.join(f'2026/12/18 07:00:00.001,{gpu},100,77,220,45,2000,5,16\n'
                                    for gpu in sorted(order)))
            self.assertEqual(set(telemetry.read(path,order)),set(order))
            with self.assertRaisesRegex(ValueError,'device set'):
                telemetry.read(path)

    @unittest.skipUnless(find_spec('ijson'),'run with envs/h3 for streaming checks')
    def test_manifest(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            (folder/'traces').mkdir()
            order = [0,3,1,4]
            entries = []
            for i,gpu in enumerate(order):
                path = folder/'traces'/f'trace_rank{i}.json'
                data = json.dumps(dict(baseTimeNanoseconds=10**9,
                                       traceEvents=[kernel('a',0,100,i),kernel('nccl',50,100,i)])).encode()
                path.write_bytes(data)
                entries.append(dict(file=str(path.relative_to(folder)), gpu=gpu, rank=i,
                                    size_bytes=len(data), sha256=hashlib.sha256(data).hexdigest()))
            (folder/'bowl').mkdir()
            (folder/'bowl/timing.json').write_text(json.dumps(dict(start_epoch=1,end_epoch=2,job='v')))
            (folder/'capture.json').write_text(json.dumps(dict(ok=True,shot='bowl',job='v',traces=entries)))
            (folder/'rank.json').write_text(json.dumps(dict(ok=True,order=order)))
            self.assertEqual(stats.analyze(folder)['ranks'][1]['gpu'],3)
            path.write_bytes(data.replace(b'nccl',b'xxxx'))
            with self.assertRaisesRegex(ValueError,'integrity'):
                stats.analyze(folder)
            (folder/'rank.json').write_text(json.dumps(dict(ok=True,order=sorted(order))))
            with self.assertRaisesRegex(ValueError,'mapping'):
                stats.analyze(folder)


if __name__ == '__main__':
    unittest.main()
