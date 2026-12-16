import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOG = Path('/lfs1/users/chyan/ai-platform/logs/gpu-comprehensive/20261210T173514Z')
summary = json.loads((LOG / 'summary.json').read_text())
status = json.loads((LOG / 'status.json').read_text())
sequential = [r for r in summary['measurements'] if r['mode'] == 'sequential']
strict = [r for r in summary['measurements'] if r['mode'] == 'concurrent_strict']
lines = [
    'GPU 综合性能与30分钟稳定性测试结果', '',
    '硬件：10×NVIDIA RTX PRO 5000 72GB Blackwell（CC12.0）；驱动595.91.07；CUDA Toolkit12.8；CUBLAS12.8.3.14。',
    '全部代码、二进制、CUDA缓存及日志位于/lfs1数据盘。',
    'GPU0–4进程CPU affinity为NUMA0，GPU5–9为NUMA1；未修改驱动、ECC、功率、时钟或BIOS。', '',
    'GPU | 单卡FP32 TFLOPs | 10卡近同步FP32 | 单卡BF16 TFLOPs | 10卡近同步BF16 | 近同步D2D读写GB/s | H2D GB/s | D2H GB/s',
]
for a, b in zip(sequential, strict):
    lines.append(f"{a['gpu']} | {a['fp32_pedantic_TFLOPs']:.2f} | {b['fp32_pedantic_TFLOPs']:.2f} | {a['bf16_TensorCore_TFLOPs']:.2f} | {b['bf16_TensorCore_TFLOPs']:.2f} | {b['d2d_read_plus_write_GB_s']:.2f} | {b['h2d_GB_s']:.2f} | {b['d2h_GB_s']:.2f}")
lines += [
    '', '基准口径：',
    'FP32为8192×8192 SGEMM、CUBLAS_COMPUTE_32F_PEDANTIC，排除TF32；预热5次、计时20次。',
    'BF16输入、FP32累加、Tensor-op eligible GEMM，8192×8192；预热5次、计时50次。吞吐按2N^3 FLOPs计算。',
    'D2D为4GiB复制，源/目标合计8GiB，远大于L2；预热5次、计时20次。读写合计=2×复制字节/time，单向有效载荷约553GB/s。',
    'PCIe为256MiB pinned主存缓冲，计时20次；H2D预热3次，D2H紧随H2D。接收数据校验全部字节。',
    '初始concurrent仅10进程并行执行suite，内部阶段可能错开，不作为严格同时上限；原始结果保留。',
    'concurrent_strict在每个计时阶段前等待全部10进程就绪，以1ms host文件barrier近同步释放；随后CUDA event计时，不是纳秒级设备共同触发。',
    'strict版D2D计时后检查目标4GiB全部uint64内容，10卡wrong均0；旧逐卡/初始concurrent的D2D未单独校验内容。',
    '基准属于单轮进程、多次迭代；不是多轮独立置信区间，也不等于模型吞吐。', '',
    '并发解释：3卡组0/1/2与5/6/7的H2D约18.5GB/s/卡；2卡组3/4与8/9约27.7GB/s/卡，各组合计均约55.4GB/s，与共享交换机上行限制吻合。',
    '不能将单卡55GB/s直接乘10来估算CPU offload带宽。', '',
    '30分钟稳定性测试：',
    f"调度开始 {status['stress_start_utc']}，完成 {status['stress_end_utc']}。",
    '每批20次BF16 GEMM加1次FP32 GEMM并同步；每卡额外分配50GiB图样区，活跃时显存约52836MiB。',
    '约每20秒检查两类GEMM全部输出：常量可精确表达输入，期望每元素256，检查有限值和绝对误差<=0.001。',
    '50GiB区域存储64位index+seed混合伪随机图样，周期全量读验、换seed重写，结束再全量校验。',
    '覆盖50GiB测试分配区，不是整卡全部显存的穷尽诊断。',
    'GPU | 实际持续秒数 | 50GiB完整校验轮数 | 最高温C | 热降频样本数',
]
for gpu in range(10):
    telemetry = summary['telemetry'][str(gpu)]
    last = telemetry['stress_last_record']
    assert telemetry['stress_completed']
    lines.append(f"{gpu} | {last['elapsed_s']:.3f} | {last['full_pattern_checks']} | {telemetry['temp_C']['max']:.0f} | {telemetry['thermal_throttle_samples']}")
lines += [
    '全部10卡实际持续>=1800秒、退出码0；GEMM、图样及已校验传输错误均0。',
    '活跃时每卡利用率100%、约300W默认限制；软件停止阈值85C，实测最高75C。',
    '遥测约5秒采样，不是连续无间隔记录。', '',
    '硬件诊断：与logs/setup/gpu-before.txt比较，ECC/页退役/行重映射/热累计计数/默认功率字段均未变化。',
    'ECC Current和Pending均Disabled；ECC错误计数N/A，不能称硬件ECC错误计数为0。',
    '可读Remapped Rows correctable/uncorrectable均0、Pending/Failure均No；热降频累计计数未新增。',
    'SW Power Cap触发是默认300W功率限制，不是热降频。',
    '收尾测试进程全部退出，10卡均0%利用率、2MiB显存；后续部署smoke可能改变该瞬时状态。', '',
    '复现：', f'cd {ROOT}',
    '编译：/usr/local/cuda-12.8/bin/nvcc -O3 -std=c++17 -arch=sm_120 gpu_suite.cu -lcublas -o gpu_suite',
    '严格版编译：/usr/local/cuda-12.8/bin/nvcc -O3 -std=c++17 -arch=sm_120 gpu_suite_barrier.cu -lcublas -o gpu_suite_barrier',
    '全套逐卡/并发/30分钟：python3 run_suite.py（生成新LOG_DIR，发现其他GPU任务或温度>=85C则停止本测试）',
    '严格近同步补测：python3 run_strict_after.py <LOG_DIR>（可等待长测完成；拒绝覆盖已有strict结果）',
    '汇总：python3 summarize.py <LOG_DIR>',
    '诊断比较：python3 diagnostics_compare.py <LOG_DIR>',
    '原始执行runner快照和源/二进制SHA256已保留在manifest.json及*-executed.py。',
]
(LOG / 'results.txt').write_text('\n'.join(lines) + '\n')
print('Report saved:', LOG / 'results.txt')
print('Strict aggregate TFLOPs:', sum(r['fp32_pedantic_TFLOPs'] for r in strict), sum(r['bf16_TensorCore_TFLOPs'] for r in strict))
