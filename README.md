# MiniMax H3 多卡推理优化

AI Platform 基于 **vLLM-Omni** 提供双卡和四卡视频生成服务。项目用 CUDA 时间线分析推理瓶颈，针对算子、通信和编译开销做对照实验，并用相同的首帧、提示词和种子回放请求，验证音画一致性。

[Triton 内核](workspace/h3/perf/qk_pack.py) · [性能分析](docs/h3/E5.md) · [实验复现](workspace/h3/perf/README.md) · [工作流](docs/h3/COMFYUI.md) · [硬件拓扑](docs/server-hardware.md)

## 性能实测

四张 RTX PRO 5000 72 GB 通过 PCIe 互联，采用两路张量并行（TP）和两路 Ulysses 序列并行（SP）。使用 FrameTurbo4 四步 BF16 推理生成 **1344 × 768、124 帧** 的有声视频。

[最新 E15 四卡对照](docs/h3/E15.md)中，20 条未参与校准的新提示词平均耗时从原生 **35.22 秒降至 32.37 秒（−8.09%）**。相比上一版 E13 再降 **3.23%**。新增每卡 19,936 行的 TP 四分块和 10 种有效长度的 SP 重叠后，原先两项都回退的 9 条文本全部命中，平均只需 31.03 秒。含预热的 35 组三方对照中，MP4 字节、解码画面和音频均一致。

![新文本与已见文本在原生、E13 和 E15 下的整片 API 耗时](docs/h3/E15-latency.svg)

本轮联合校准花费 285.94 秒。按新文本的实测平均收益估算，相比沿用 E13 约需 265 次请求回本。[E14 的标准镜头与混合负载](docs/h3/E14.md)使用不同的输入组合，表中各项均与各自的同期基线比较。

| 优化项 | 测量指标 | 基线 → 优化后 | 降幅 |
| --- | --- | ---: | ---: |
| [动态长度联合调优](docs/h3/E15.md) | 同期原生框架对照，20 条新文本，含两条越界 | 35.22 → 32.37 s | **8.09%** |
| [动态长度混合负载](docs/h3/E15.md) | 同期原生框架对照，13 条已见与 20 条新文本 | 35.18 → 31.85 s | **9.46%** |
| [完整 TP + SP 研究服务](docs/h3/E14.md) | 同期原生框架对照，12 个标准热请求均值 | 35.07 → 30.92 s | **11.84%** |
| [完整服务的混合负载](docs/h3/E14.md) | 上述 12 对与 13 对新提示词合并，含回退 | 35.05 → 32.62 s | **6.93%** |
| [Ulysses 交换与 Attention 重叠](docs/h3/E12.md) | 相对 E11，两轮六个热请求均值，16 对成片逐字节一致 | 32.27 → 31.07 s | **3.72%** |
| [复用注意力输出缓冲区](docs/h3/E11.md) | 19,904 行四分块，单层新增分配峰值 | 816.38 → 612.28 MiB | **25.00%** |
| [按行数选择分块和整块回退](docs/h3/E10.md) | 三种规格，七条热请求合计，11 对成片逐字节一致 | 192.38 → 180.22 s | **6.32%** |
| [分离等待位置的影响](docs/h3/E9.md) | 同一实例四分块串行 → 双侧重叠，三个热请求均值 | 34.81 → 32.47 s | **6.71%** |
| [双侧 AllReduce 与 FFN 重叠](docs/h3/E78.md) | 四卡整片 API，两轮共六个热请求的均值 | 35.05 → 32.33 s | **7.76%** |
| [Triton 算子融合](docs/h3/E6.md) | Q/K 本地微基准中位数 | 1.166 → 0.608 ms | **47.86%** |
| [减少重复编译](docs/h3/E3.md) | 服务就绪后首请求平均耗时 | 52.24 → 47.12 s | **9.81%** |
| [按需构造张量](docs/h3/PERF-20261218.md#保存和有声预览) | 客户端 Python 进程峰值内存 | 5,028 → 646 MiB | **87.2%** |

## GPU 时间分布

[四卡时间线](docs/h3/PERF-20261218.md)记录了一次热请求的 388,773 次 GPU 内核调用。GEMM、Attention 和 NCCL 合计占内核累计时间的 **92.47%**。下图按[每张卡的统计结果](docs/h3/E5-families.csv)取平均，完整请求的延迟另在关闭 profiler 后测量。

![GPU 内核累计时间的四卡均值为 33.36 秒，其中 GEMM 占 33.49%，Attention 占 30.16%，NCCL 占 28.81%，其他占 7.53%](docs/h3/kernel-time.svg)

## 张量并行与通信重叠

[将 19,904 个 token 切成四块](workspace/h3/perf/tp_pipeline.py)，让两次 AllReduce 与中间的 FFN 按块流水执行。真实权重、合成激活的单层基准中，所测区间的耗时中位数降低 **31.35%**。[交互式 GPU 时间线](docs/h3/E78-timeline.html)可下载到本地查看。整片实验交换了服务启动和镜头顺序，六次正式请求均更快，含预热的十对 MP4 逐字节一致。

[多形状验证](docs/h3/E9.md)发现，固定四分块会让部分规格的 LoRA 乘法出现位差。[后续试验](docs/h3/E10.md)按每卡实际行数选择四分块、二分块或整块，四个进程在首层同步决策。短片改为二分块后恢复音画一致，正式请求平均耗时降低 6.10%。这些优化仅用于隔离研究回放，常规服务配置保持原样。

[离线调优与缓冲区复用](docs/h3/E11.md)筛选了 9 种行数的 63 项配置。六个正式镜头包含一个未命中策略表的短片，完整请求合计从 155.17 秒降至 143.77 秒，16 对 MP4 全部逐字节一致。固定分块数后，直接写回让 1344 × 768 镜头的模型阶段平均再缩短 225 毫秒。整片显存采样峰值保持不变。

[Ulysses 注意力实验](docs/h3/E12.md)将 14 个头均分成两组，在独立的 CUDA 流上向对端显存提交连续复制，同时计算已就绪的头。两轮六组正式对照全部更快。固定分组与传输方式，仅延后等待就让完整请求平均缩短 0.877 秒。下图对照 NCCL 内核运行区间和复制引擎的实际跨卡传输区间。

![7+7 分头的串行和重叠时间线](docs/h3/E12-timeline.svg)

[常驻研究服务](docs/h3/E13.md)按实际请求和输入长度选择 TP 分块与 SP 交换策略。同一实例连续完成四种规格的 24 条视频，全部与原始基准逐字节一致。额外取消一条正在去噪的请求后，四个进程都在第一步结束时停止，随后的中等规格请求正常完成。20 个正式请求中，标准规格的 API 延迟中位数为 **30.99 秒**，混合规格 P95 为 **31.14 秒**。测试采用单请求串行提交。

## Triton 算子融合

Ulysses 需要把 Q、K 按目标 GPU 分组发送。[Triton 内核](workspace/h3/perf/qk_pack.py) 直接读取 QKV 投影视图，完成 RMSNorm 和 RoPE 后将结果写入连续的发送缓冲区。它保留了旋转前的 BF16 舍入步骤，将每层的本地内核启动从 **4 次合并为 1 次**。

- **微基准**用合成输入复现模型的张量步长，交替执行 [40 轮](docs/h3/E6-micro2.csv)，每轮取最慢卡耗时。计入两次 All-to-All 后，耗时中位数从 8.571 ms 降至 8.021 ms，降低 **6.41%**。
- **整片回放**中，5 对 MP4（含预热）逐字节一致。融合前，这段本地计算只占内核累计时间的 0.65%。[三个正式镜头](docs/h3/E6-pairs.csv)的模型总耗时降低 0.124%，尚未观察到稳定的整片加速，融合内核保留为实验选项。

## 首次请求与客户端内存

- **TorchDynamo** 根据 DiT 层号生成的条件会触发重复编译。单首帧请求未启用参考 KV 缓存时，[跳过层号读取](workspace/h3/perf/compile_patch.py)。两轮对照中，触及重编译上限的警告从 8 次降至 0 次，10 对 MP4 逐字节一致。
- **ComfyUI 客户端**保留原始 MP4 并逐帧验证。只有下游编辑节点需要像素时才[构造并缓存浮点张量](workspace/comfy/ComfyUI-0.48.0/custom_nodes/ComfyUI-vLLM-Omni/comfyui_vllm_omni/utils/format.py)。[9 对 CPU 回放](docs/h3/PERF-20261218.md#保存和有声预览)中，视频对象构造及保存预览的耗时中位数从 1.219 s 降至 0.394 s，预览文件哈希一致。

## 复现与验证

在仓库根目录运行[离线测试](workspace/h3/perf/test_ops_profile.py)，用合成 CUDA 事件验证算子识别、时间区间统计和异常输入处理。只需 Python 3.12 标准库，无需 GPU 或模型权重。

```bash
python3 -B workspace/h3/perf/test_ops_profile.py -v
```

复核 [E12 与 E13](workspace/h3/perf/test_e12_e13_reports.py)、[E14](workspace/h3/perf/test_e14_reports.py) 和 [E15](workspace/h3/perf/test_e15_reports.py) 也只需标准库。脚本直接读取仓库内的 CSV，复算四卡分组选择、成片耗时降幅、服务分位数和串行吞吐。原片、模型中间值和工作进程日志留在本机，完整校验需要这些原始记录。

```bash
python3 -I -B workspace/h3/perf/test_e12_e13_reports.py -v
python3 -I -B workspace/h3/perf/test_e14_reports.py -v
python3 -I -B workspace/h3/perf/test_e15_reports.py -v
```

[GPU 实验指南](workspace/h3/perf/README.md)列出了环境配置、基准测试和结果校验命令。实测环境使用 PyTorch 2.14.0、vLLM-Omni 0.34.0、Triton 3.8.0 和 NCCL 2.30.7。仓库包含代码、工作流和汇总 CSV。运行完整实验需另备权重、适配器、依赖环境和素材，并根据本机路径及显卡拓扑调整[启动配置](workspace/h3/serve_fl2va_4gpu.sh)。

| 实验 | 实现 | 报告 |
| --- | --- | --- |
| 多卡通信 | [NCCL 基准](workspace/h3/perf/pair_screen.py) | [E1 卡序与编译](docs/h3/PERFORMANCE.md) · [E2 通信与注意力](docs/h3/E2.md) |
| 编译与量化 | [编译对照](workspace/h3/perf/compile_compare.py) · [FP8 基准](workspace/h3/perf/fp8_probe.py) | [E3 重编译](docs/h3/E3.md) · [E4 双卡 FP8](docs/h3/E4.md) |
| 算子融合 | [时间线分析](workspace/h3/perf/ops_profile.py) · [配对回放](workspace/h3/perf/qk_compare.py) | [E5 算子分析](docs/h3/E5.md) · [E6 Triton 融合](docs/h3/E6.md) |
| 张量并行 | [分块调度](workspace/h3/perf/tp_pipeline.py) · [单层基准](workspace/h3/perf/tp_bench.py) | [E7/E8 通信与计算重叠](docs/h3/E78.md) |
| 调度与复用 | [按长度调优](workspace/h3/perf/e11_tune.py) | [E9 消融](docs/h3/E9.md) · [E10 自适应](docs/h3/E10.md) · [E11 缓冲区复用](docs/h3/E11.md) |
| 序列并行 | [跨卡复制](workspace/h3/perf/e12_ce.py) · [整片校验](workspace/h3/perf/e12_compare.py) | [E12 Ulysses 与 Attention 重叠](docs/h3/E12.md) |
| 常驻研究服务 | [请求级调度](workspace/h3/perf/e13_runtime.py) · [启动入口](workspace/h3/perf/e13_service.py) | [E13 混合规格与取消恢复](docs/h3/E13.md) |
| 端到端验证 | [两轮对照](workspace/h3/perf/e14_run.py) · [策略覆盖](workspace/h3/perf/e14_coverage.py) | [E14 原生与完整优化对照](docs/h3/E14.md) |
| 动态输入 | [TP 与 SP 联合调优](workspace/h3/perf/e15_bench.py) · [整片对照](workspace/h3/perf/e15_replay.py) | [E15 动态调优、三组整片对照与回本分析](docs/h3/E15.md) |

## 视频生成服务

[ComfyUI 使用指南](docs/h3/COMFYUI.md)介绍双卡与四卡服务的启动、模型切换和显存回收。[40 套工作流](workspace/comfy/user/default/workflows/)覆盖文生视频、首尾帧控制、参考音视频、分镜生成和局部重拍。上述四卡实验使用[工作流 18](workspace/comfy/user/default/workflows/18%20Turbo%204步首帧有声视频.json) 的首帧生成配置。
