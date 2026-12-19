# H3 推理实验

在 `/lfs1/users/chyan/ai-platform` 执行。测试专用实例绑定本机 18091，使用独立的随机密钥、作业目录与进程组。模型与缓存复用数据盘上的隔离环境。E1 默认使用 GPU 5、6、8、9。时间线采集、无采集对照和 E2 通信实验可显式选择 GPU 0、1、3、4。运行前确认该组的使用权，运行中避免在 ComfyUI 中提交同卡作业。脚本通过项目锁和逐组预检检查冲突，不会抢占其他任务。项目锁无法替代实验室调度器。

## 复测方式

先完成一轮四组筛选，或者直接指定 `d=outputs/h3/experiments/perf-20261216T131231Z` 离线分析现有数据。完整筛选由四个独立启动的实例顺次执行，每次只有一个实例。每组默认两次预热、三次正式生成。只有第一行会启动 GPU 服务。

```bash
bin/h3-perf
d="outputs/h3/experiments/$(cat logs/h3/perf/latest)"
python3 -B workspace/h3/perf/report.py "$d"
python3 -B workspace/h3/perf/quality.py "$d"
python3 -B workspace/h3/perf/gallery.py "$d"
```

运行中用 `python3 -B workspace/h3/perf/report.py "$d" --partial` 查看已完成的组。需要提前结束时，在这轮目录中执行 `touch "$d/STOP"`，当前请求结束后服务自动退出。输出根目录由终端的 starting 行和日志指针标明。中断后重测整组，避免把不同进程的预热混在一起。

| 变体 | 物理顺序 | 同 PCIe 交换机的两对卡 | NCCL 环境变量 |
| --- | --- | --- | --- |
| A-default | 5,8,6,9 | SP 5/6、8/9 | 清除 |
| B-default | 5,6,8,9 | TP 5/6、8/9 | 清除 |
| B-LOC | 5,6,8,9 | TP 5/6、8/9 | 仅 NCCL_P2P_LEVEL=LOC |
| A-LOC | 5,8,6,9 | SP 5/6、8/9 | 仅 NCCL_P2P_LEVEL=LOC |

默认输入取工作流 18 和《雾散时》分镜。建议用 `--replay "$d"` 固定旧输入图、提示词和种子。重放会校验首帧 SHA256，启动配置取本地脚本，复现实验前核对 versions.json、inputs 与旧版请求记录。单组可指定 `bin/h3-perf --replay "$d" B-default`。仅完整四组支持生成离线对比页。

### 另测关闭编译

首条命令实际占用四卡。固定 A-default 和镜头顺序，唯一新增的服务参数是 `--enforce-eager`。对比首请求和预热后耗时，并检查正式片音画差异。模型加载时间每组只有一个样本，另行报告。

```bash
bin/h3-perf --eager --replay "$d" A-default
e="outputs/h3/experiments/$(cat logs/h3/perf/eager-latest)"
python3 -B workspace/h3/perf/report.py "$e"
python3 -B workspace/h3/perf/quality.py "$e"
python3 -B workspace/h3/perf/compare_eager.py "$d" "$e"
python3 -B workspace/h3/perf/gallery.py "$d" --eager "$e"
```

### 独立采集通信与阶段日志

首条命令实际占用四卡，默认只测 A-default 和 A-LOC，依次各生成一个预热镜头和一个庭院镜头。阶段计时引入同步，诊断样本单独保存。NCCL 的通道记录用于确认建链路径，无法直接推算传输字节或通信阻塞时间。

```bash
bin/h3-perf --diagnose --replay "$d"
p="outputs/h3/experiments/$(cat logs/h3/perf/profile-latest)"
python3 -B workspace/h3/perf/profile_report.py "$p"
```

### 单独采集热请求的 CUDA 时间线

下面以 NUMA 0 为例。两条 `bin/h3-perf` 命令各自占用四张 GPU，前一次释放后再运行下一次。按 0、3、1、4 排列，保持 A-default。NUMA 1 使用 `--gpu-group numa1`。在稳定终端或个人 tmux 会话运行，避免权重加载时因断线丢失监控。时间线及其对照模式接受分组参数。若没有旧实验，可把两条命令的 `--replay "$d"` 都换为 `--first-frame /绝对路径/首帧.png`，使用本机 1344 × 768 静态 PNG 和工作流 18 的提示词。

```bash
bin/h3-perf --trace --gpu-group numa0 --replay "$d"
t="outputs/h3/experiments/$(cat logs/h3/perf/trace-latest)/A-default"
bin/h3-perf --control --gpu-group numa0 --replay "$d"
c="outputs/h3/experiments/$(cat logs/h3/perf/control-latest)/A-default"
CUDA_VISIBLE_DEVICES="" bin/with-platform-env envs/h3/bin/python -I -B workspace/h3/perf/trace_stats.py "$t" --control "$c"
```

先预热一次，再用内置 PyTorch profiler 记录一条庭院请求。服务只接受带临时凭据的本机请求，未授权的采集接口应返回 401。服务退出后检查四份文件及请求边界，生成 `capture.json`。缺少 GPU 事件、校验失败或时间窗口不完整时，检查 `server.log`，不要将残缺样本作为有效数据。

离线分析使用 H3 环境的 ijson 逐事件读取，核对哈希、逻辑设备与物理卡序，复用视频与遥测检查，生成 `overlap.json`。使用 `--telemetry 文件路径` 可以指定涵盖两次请求的另一份完整采样文件。原始记录包含机器相关信息，保留在本机。

对照组完全关闭 profiler，用相同次序重放预热和正式镜头。比较前检查设备、启动命令、权重版本、主要依赖和请求哈希，核对音画和逐帧 SSIM。只分析时间线时可省略启动对照组的两行和最后一行的 `--control "$c"`。

- 每卡单独按时间区间合并同类 kernel，然后求 NCCL 与其他 GPU kernel 的交集。统计不包含 CPU、独立 memcpy 和 memset 事件。重叠比例的分母是该卡 NCCL 区间并集。各卡并发执行，不能将四卡时间相加当作请求延迟。
- `collectives` 只汇总带有 PyTorch 集合通信元数据的内核，使用进程组成员映射回物理 GPU。输入元素数不代表物理链路的传输量。`cudnn_sdpa` 按内核名同时包含 cudnn、sdpa 筛选。
- `last_kernel_to_download_ms` 使用采集时钟基准与客户端墙钟对齐。`last_busy_to_download_s` 用四卡中最后一次利用率达到 50% 的采样点粗估到下载完成的时长，受采样频率和利用率统计窗口影响。
- `full` 从首个 GPU kernel 开始至最后一个结束。`gap_ms` 仅表示没有观察到 kernel。若有 `first_to_last_sendrecv`，它仅按内核名截取首尾边界，未按模型阶段切分。核函数排行按持续时间求和，可能重复计入并发区间。
- 采集开销会影响延迟。单凭 NCCL 独占区间无法推算可节省时间、传输带宽或关键路径。性能收益需在同一组卡关闭采集后另做配对实验。

### E2　先筛选双组通信，再测完整推理

这一轮沿用 [CUDA 时间线](../../../docs/h3/PERF-20261218.md) 的两种 BF16 大消息。两对卡并发做 AllReduce，然后更换进程组，两对卡并发做 All-to-All。每个配置重新启动四个进程，保留 NCCL 调优日志。支持的单项设置见 [protocols.py](protocols.py)。仅在分配给自己的组上运行。下例为 NUMA 0 的四张卡，使用项目 H3 环境。

```bash
bin/with-platform-env envs/h3/bin/python -I -B -u workspace/h3/perf/pair_screen.py \
  --gpu-group numa0 default buf1 buf512k buf256k buf2 buf1 default
s="outputs/h3/experiments/$(cat logs/h3/perf/screen-latest)"
cat "$s/results.json"
```

每种操作先预热 10 次，再正式测试 5 轮。各进程用 CUDA 事件测量每轮 20 次操作的平均时间。每轮取最慢进程的时间，再取 5 轮中位数。每轮结束后按元素校验输出。两类操作分开计时，不能直接外推为整段视频的加速比。通信日志保留在每组的 `nccl.*.log` 中。

在相同卡组启动两次独立 H3 服务。第一组默认，第二组仅设置 `NCCL_BUFFSIZE=1048576`。固定卡序、启动命令、输入、种子和前两条预热，第二组倒序拍摄三个正式镜头。以下示例从已完成的 E1 重放。省略 `--replay` 时使用本地默认素材。

```bash
d=outputs/h3/experiments/perf-20261216T131231Z
bin/h3-perf --protocol buf1 --gpu-group numa0 --replay "$d"
e="outputs/h3/experiments/$(cat logs/h3/perf/protocol-latest)"
CUDA_VISIBLE_DEVICES="" bin/with-platform-env envs/h3/bin/python -I -B \
  workspace/h3/perf/protocol_compare.py "$e"
```

第二轮仍重放同一份 E1 输入，交换两种配置的启动先后顺序。运行期间可在本轮根目录创建 `STOP`，控制器会在下一条请求或下一组启动前停止。完整性校验要求同轮两组均跑完。

```bash
bin/h3-perf --protocol buf1 --gpu-group numa0 --reverse-groups --replay "$d"
f="outputs/h3/experiments/$(cat logs/h3/perf/protocol-latest)"
CUDA_VISIBLE_DEVICES="" bin/with-platform-env envs/h3/bin/python -I -B \
  workspace/h3/perf/protocol_compare.py "$f"
```

本机已完成的两轮也可直接离线合并。以下命令均不占用 GPU。复测时将前两行换成刚才得到的两轮目录。

```bash
e=outputs/h3/experiments/protocol-20261218T080041Z
f=outputs/h3/experiments/protocol-20261218T081303Z
CUDA_VISIBLE_DEVICES="" bin/with-platform-env envs/h3/bin/python -I -B \
  workspace/h3/perf/protocol_repeat.py "$e" "$f"
python3 -I -B workspace/h3/perf/gallery.py --protocol "$e"
python3 -I -B workspace/h3/perf/gallery.py --protocol "$f"
```

- `protocol.json` 记录所有预热和正式请求的音画、设备、计时与采样信息。只有正式请求进入统计。每个进程按白名单检查实际环境变量，并以 GPU UUID、PCI 地址和日志确认物理映射。
- `protocol.csv` 按镜头匹配，正的 `saved` 表示候选值更低。检查引擎时间与提交到下载时间，结合逐帧 SSIM、解码画面和音频哈希判断输出是否变化。
- `repeat.json` 和 `repeat.csv` 位于第二轮目录。合并前核验物理卡、启动命令、模型与适配器、依赖、作业唯一性、请求和原片哈希以及反向顺序。两轮总节省比例按耗时之和计算。
- 各自的 `compare.html` 内嵌正式片，可离线切换音轨、对照耗时和定位最低 SSIM 帧。不要将生成页提交到仓库。
- 这些设置只传给对应的测试进程。不会改动 ComfyUI 服务、NCCL 全局配置或生产环境。

### E2　重建序列长度并独立测试注意力

第一条命令在 CPU 上用本地分词器和 vLLM-Omni 0.34.0 的打包规则推算上述首帧请求的长度。第二条只使用物理 GPU 0，不加载模型权重。预检、项目锁和 GPU UUID 检查通过后，才运行合成 BF16 输入的注意力测试。

```bash
CUDA_VISIBLE_DEVICES="" bin/with-platform-env envs/h3/bin/python -I -B \
  workspace/h3/perf/attention_lengths.py "$e"
bin/with-platform-env envs/h3/bin/python -I -B -u workspace/h3/perf/attention_probe.py \
  --gpu 0 --padding 31 4 --warmup 3 --iters 24 --timeout 300
```

探针额外测量无填充的对照。通过独立的 CUDA 内核采集核对 cuDNN、FA2 及 FA2 掩码模式。只在验证通过后导出 `trials.csv`。相对误差仅统计有效行，`peak_extra_mib` 采用 PyTorch 已分配内存相对调用前的峰值增量。两种 FA2 路径使用独立实例，避免复用掩码状态。前缀裁剪仅用于模拟单请求右侧填充，不能直接替代其他注意力掩码。

每次结果存放在 `outputs/h3/experiments/attention-时间戳/`。首次运行会在 `cache/flashinfer-probe` 编译扩展。若隔离环境仅提供带版本号的 CUDA 13 运行库，探针在该缓存中创建链接，仅为子进程设置 `LIBRARY_PATH`。不改变已安装的库。失败时检查 `workers.log` 与 `summary.json`，未验证的样本不用于比较。[实测报告](../../../docs/h3/E2.md)。

### E3　验证层号与编译行为

日常使用可在项目根目录执行 `bin/h3-frame4-mode guard`。只对下次 NUMA 0 四卡、默认 NCCL 的 FrameTurbo4 启动生效。`bin/h3-frame4-mode status` 显示保存的偏好，`bin/h3-frame4-mode default` 恢复默认。服务的私有模块与回执保存在 `logs/h3/frame4-guard-*/A-guard/`，与实验目录隔离。

[实验报告](../../../docs/h3/E3.md) 包含两轮实测和适用范围。以下两次 `bin/h3-perf` 各自顺次启动两个独立的四卡服务。保持默认 NCCL、cuDNN、FrameTurbo4、原编译策略与相同输入。两组均从当前安装读取 SHA-256 已锁定的 H3 模块，创建本次实验独享的模块副本。仅 `A-guard` 在没有参考 KV 状态时跳过读取层号。

```bash
d=outputs/h3/experiments/perf-20261216T131231Z
bin/h3-perf --compile-study --gpu-group numa0 --replay "$d"
ab="outputs/h3/experiments/$(cat logs/h3/perf/compile-latest)"
bin/h3-perf --compile-study --gpu-group numa0 --reverse-groups --replay "$d"
ba="outputs/h3/experiments/$(cat logs/h3/perf/compile-latest)"
```

两次启动使用不同的组顺序。每次两组各预热两条、正式生成三条，第二组倒序生成。只在私有服务子进程中设置 `PYTHONPATH`，`sitecustomize.py` 限定到一个模块。启动器核对四个 GPU 工作进程各自写出的模块哈希，缺少回执时停止测试。不会修改已安装的库、常用启动项或全局重编译上限。更换 vLLM-Omni 版本后需重新核对 H3 的参考 KV 分支、源文件和日志格式。

使用本机已有记录时可从下列步骤开始，全部在 CPU 上运行。重新测量后保留上一段生成的 `ab` 和 `ba` 变量，跳过前两行。

```bash
ab=outputs/h3/experiments/compile-20261218T084037Z
ba=outputs/h3/experiments/compile-20261218T085141Z
CUDA_VISIBLE_DEVICES="" bin/with-platform-env envs/h3/bin/python -I -B \
  workspace/h3/perf/compile_compare.py "$ab"
CUDA_VISIBLE_DEVICES="" bin/with-platform-env envs/h3/bin/python -I -B \
  workspace/h3/perf/compile_compare.py "$ba" --first "$ab"
python3 -I -B workspace/h3/perf/gallery.py --compile-study "$ab"
python3 -I -B workspace/h3/perf/gallery.py --compile-study "$ba"
```

- 各轮 `compile.json` 保存进程级编译警告、预热和正式请求，`compile.csv` 与 `compare.html` 只展示正式镜头。触及重编译上限的次数不等于编译次数。
- `--first` 会重新检查第一轮原始文件，在第二轮目录写入 `repeat.json`、`repeat.csv` 与 `startup.csv`。合并前核对实际卡序、依赖、适配器、模块哈希、启动命令、逆序、请求与作业唯一性。
- 旧时间线可用前文的 `trace_stats.py` 重新分析。逐卡 `cuda_graph` 分别统计 graph id 为零、非零和缺失的内核，以及驱动和运行库的图启动 API 事件。`kernel_streams` 区分 NCCL 和其他计算内核的流分布。多个流不保证时间重叠。

### E3　单独测量 Ulysses 的数据交换

以下命令会短时占用 NUMA 0 的四卡，在两个 SP 组同时执行合成 Q/K/V 正向交换和一次反向交换，无需权重。用相同的 BF16 输入对照现有 NCCL 与本机 vLLM-Omni 的分组复制引擎实现。两种实现交替先后顺序，按每轮四个进程中耗时最长的值取中位数。

```bash
bin/with-platform-env envs/h3/bin/python -I -B -u workspace/h3/perf/ulysses_probe.py \
  --gpu-group numa0 --warmup 5 --iters 30 --timeout 150
```

计时前后各用一组随机输入逐元素验证两种路径，并核对反向交换复原本地 Q。脚本只终止本轮子进程组。检查 `outputs/h3/experiments/ulysses-时间戳/summary.json` 中状态为 `verified` 后再使用 `trials.csv`。显存列只覆盖单次调用的 PyTorch 分配器增量，常驻对称内存工作区单列。

### E4　双卡首帧推理与在线 FP8

[本轮结果](../../../docs/h3/E4.md) 使用物理 GPU 3、4。以下第一条服务命令会占用这两张卡。它要求显式选择卡组，先跑在线 FP8，再释放显存并独立启动 BF16。去掉 `--reverse-groups` 可交换顺序。每组预热两条，再按相反顺序生成三个正式镜头。两组均使用默认 NCCL、默认编译、TP2、Ulysses 1、文本编码器 TP2 逐层卸载、双卡 VAE 和同一份 FrameTurbo4 适配器。

```bash
d=outputs/h3/experiments/perf-20261216T131231Z
bin/h3-perf --precision --gpu-group pair34 --reverse-groups --replay "$d"
e="outputs/h3/experiments/$(cat logs/h3/perf/precision-latest)"
CUDA_VISIBLE_DEVICES="" bin/with-platform-env envs/h3/bin/python -I -B \
  workspace/h3/perf/precision_compare.py "$e"
```

- `pair34` 在此脚本中仅供 E4 和 E6 实验使用。普通服务不读取这个实验的量化配置。卡组为 `numa0` 或 `numa1` 时会启用原四卡并行方式，需重新测两组，不能跨卡组配对。
- `A-fp8` 只向启动命令追加 `--diffusion-quantization-config '{"transformer":{"method":"fp8","activation_scheme":"dynamic"}}'`。当前框架随之改变 AdaLN 权重的驻留位置。原始 BF16 权重不变。独立实验期间不要在同组提交其他任务。
- 最后一条命令仅用 CPU，重新核对卡序、设备身份、通信环境、量化与适配器日志、逐镜请求、媒体、功率和显存。输出 `precision.json`、`precision.csv`、`startup.csv` 与内嵌六条视频的 `compare.html`。本地页面包含私人视频，请留在项目数据盘。表中正的耗时节省量表示 FP8 更快，音量差使用 FP8 减 BF16。

以下微基准每次只占用一张物理卡，等整片实验结束后再执行。`--sp` 决定每个进程的合成输入行数。1 对应双卡的 39,808 行，2 对应四卡的 19,904 行。程序切出真实权重的 TP 第 0 份，比较 BF16、提前量化输入的 FP8 和计入动态量化的 FP8。每种路径预热 4 次，正式测试 18 次，轮换三种路径的执行顺序。单独采集内核名，核验通过后导出 `outputs/h3/experiments/fp8-*/trials.csv`。

```bash
for sp in 1 2; do
  bin/with-platform-env envs/h3/bin/python -I -B -u workspace/h3/perf/fp8_probe.py \
    --gpu 1 --backend cutlass --sp "$sp" || break
done
```

`cutlass` 路径调用本机 vLLM 的在线 FP8 线性层实现，使用跨 TP 权重尺度和逐 token 激活尺度。`--backend torch` 另测本地权重分片与激活分别使用单一尺度的 PyTorch 路径。两者均省略 LoRA、偏置、通信和完整网络。内核名称和日志验证针对本机安装版本，更换依赖后需要重新核对。

### E5、E6

[E5 算子统计](../../../docs/h3/E5.md) 使用 CPU 处理四卡时间线。首次运行 `bin/with-h3-research` 时会离线创建独立的 Python 3.12 环境，导入本项目已有的 H3 依赖，编译缓存写入 `cache/h3-research`。需要本机版本匹配的 vLLM-Omni、Triton、PyTorch、ijson 和既有实验输入。以下命令在项目根目录依次执行。

```bash
research=(bin/with-h3-research envs/h3-research/bin/python -I -B -u)
CUDA_VISIBLE_DEVICES="" "${research[@]}" workspace/h3/perf/ops_profile.py \
  outputs/h3/experiments/trace-20261218T065123Z/A-default
```

[E6 融合 Q/K](../../../docs/h3/E6.md) 的前两条 Python 命令会依次占用 GPU 0、1、3、4。第一条运行合成数据微基准，检查输出目录 `summary.json` 的状态为 `verified` 后再运行整片。第二条使用旧请求启动两个独立的实验实例，先融合再原生，去掉 `--reverse-groups` 可交换顺序。最后一条只用 CPU。

```bash
"${research[@]}" workspace/h3/perf/qk_bench.py --gpu-group numa0 --warmup 5 --iters 40
d=outputs/h3/experiments/perf-20261216T131231Z
"${research[@]}" workspace/h3/perf/run.py --qk-study --gpu-group numa0 --reverse-groups --replay "$d"
e="outputs/h3/experiments/$(cat logs/h3/perf/qk-study-latest)"
CUDA_VISIBLE_DEVICES="" "${research[@]}" workspace/h3/perf/qk_compare.py "$e"
```

- E6 限单请求、固定尺寸、BF16、FrameTurbo4、Ulysses2。四卡使用 TP2。实验性双卡 `pair34` 使用 TP1 和文本编码器逐层卸载，尚未做整片验证。不要与 E4 的 TP2 双卡成绩配对。
- `qk_overlay.py` 在实验目录生成临时模块，严格核对上游文件与工作进程的导入回执。复核旧实验需使用当时的源码和依赖。普通启动不启用这些模块。
- `qk_compare.py` 重新验证卡序、请求、每个进程每条视频的调用计数、音画、逐镜计时与文件哈希。结果在实验目录的 `qk.json`、`qk.csv` 和 `compare.html`。页面内嵌视频，仅保存在数据盘。CSV 的耗时节省量为原生减融合。

### E7、E8

[实验结果](../../../docs/h3/E78.md) 和 [离线时间线](../../../docs/h3/E78-timeline.html) 使用物理卡序 0、3、1、4。以下命令在项目根目录执行。单层计时、数值诊断、整片回放都会占用这四张卡，依次执行。若某次启动失败，先检查日志和卡组占用。不要用旧的 `tp-study-latest` 代替失败的运行。

**单层与精度诊断**　前三次启动分别装载第 0、24、49 层的真实权重。每次测试 13 种调度，预热后轮换顺序计时，另采集独立的 GPU 时间线。`--locate` 逐步核对三个层的计算过程，并直接比较同分块数下的串行与异步结果。

```bash
research=(bin/with-h3-research envs/h3-research/bin/python -I -B -u)
for layer in 0 24 49; do
  "${research[@]}" workspace/h3/perf/tp_bench.py --gpu-group numa0 --layer "$layer" || break
done
"${research[@]}" workspace/h3/perf/tp_bench.py --gpu-group numa0 --locate
```

查看各次启动打印的 `tp-时间戳` 目录。检查 `summary.json` 状态，计时应为 `measured`，诊断应为 `diagnosed`。候选条件包括四卡均观测到 GEMM 与 NCCL 重叠、相对整块逐位一致、配对耗时差中位数至少 9 ms。用 `summary.csv` 中的 `vs_chunked_ms` 排除仅由改变矩阵尺寸带来的收益。独立诊断结果位于 `tp-locate-时间戳/diagnosis.csv`。

**整片回放**　以下每一轮都启动两个独立实例，分别跑两次预热和三个正式镜头。第一轮双侧先行，第二轮原生先行。实验加载器要求已有的上游模块与校验值匹配，严格限定 FrameTurbo4 固定形状、默认编译与默认 NCCL，使用实验端口 18091。需要验证单侧时，两轮同时换成 `single4`。常规服务不加载研究模块。

```bash
replay=outputs/h3/experiments/perf-20261216T131231Z
args=(workspace/h3/perf/run.py --tp-study dual4 --gpu-group numa0 --replay "$replay")
"${research[@]}" "${args[@]}" --reverse-groups &&
  first="outputs/h3/experiments/$(cat logs/h3/perf/tp-study-latest)" &&
  "${research[@]}" "${args[@]}" &&
  second="outputs/h3/experiments/$(cat logs/h3/perf/tp-study-latest)" &&
  CUDA_VISIBLE_DEVICES="" "${research[@]}" workspace/h3/perf/tp_compare.py "$second" --first "$first"
```

单轮可直接运行 `tp_compare.py "$first"`。合并复核时重新读取两轮素材、进程回执、时间、卡序、版本、作业与遥测，要求相反的启动顺序和相同的输入。每轮 `compare.html` 内嵌私人视频，仅留本机。合并结果保存在第二轮目录的 `tp-repeat.json` 和 `tp-repeat.csv`，正节省量表示流水线耗时较短。

**离线复核**　下列命令只使用 CPU。按层顺序将三个实验目录传给 `tp_results.py` 可重新计算统计表。时间线脚本默认读取本次公开报告对应的三个本机目录。重测后用 `--folders "$layer0" "$layer24" "$layer49"` 指定新目录。

```bash
CUDA_VISIBLE_DEVICES="" "${research[@]}" workspace/h3/perf/tp_results.py \
  outputs/h3/experiments/tp-20261218T{111914,111957,112043}Z --output tmp/h3-research/e78
CUDA_VISIBLE_DEVICES="" "${research[@]}" workspace/h3/perf/tp_timeline.py \
  --output tmp/h3-research/e78/timeline.html
```

### E9

[整片消融与多形状结果](../../../docs/h3/E9.md)使用独立的离线研究环境。下列回放在项目根目录执行，物理卡序为 0、3、1、4。需有该卡组的实验时段、已校验的 FrameTurbo4 适配器，以及五条输入完整的 E1 回放目录。脚本在每次启动前核对 GPU 占用、源码指纹与 NUMA 绑定。仅实验子进程加载替换模块。

```bash
research=(bin/with-h3-research envs/h3-research/bin/python -I -B -u)
replay=outputs/h3/experiments/perf-20261216T131231Z
"${research[@]}" workspace/h3/perf/e9_run.py --gpu-group numa0 --replay "$replay" &&
  e9="outputs/h3/experiments/$(cat logs/h3/perf/e9-latest)" &&
  CUDA_VISIBLE_DEVICES="" "${research[@]}" workspace/h3/perf/e9_compare.py "$e9"
```

- 整轮 42 条请求，按 A、B、C 至 G 分三次启动。C 至 G 的调度表在加载模块时固定。每卡执行 4 步 × 50 层后切换到下一项，要求单请求串行。实验服务只监听本机 18091。需要提前结束时，在当前实验目录创建 `STOP` 文件。中断的数据不参与完整统计。
- [实验计划](e9_run.py)保留原图、提示词和种子。C 至 G 共用同一进程组，每个模式先预热一次，正式镜头按 CDEFG、GFEDC、EFGCD 顺序交替。短片和低分辨率仅比较 A 与 G，每个规格先预热一条，再测两条。动态输入以每卡回执和成片解码尺寸为准。
- [离线分析](e9_compare.py)复查三次启动、卡序、通信环境、进程加载凭证、每层调用计数、逐请求耗时、遥测及 MP4。输出 `e9.json`、`e9-samples.csv`、`e9-pairs.csv`。音画差异保留在数据中，统计成功仅代表证据完整。正式配对按同一镜头核对，节省比例以对照组总时间为分母。原版无插桩，token 列留空。

**独立 BF16 诊断**也会占用四卡。先从核验后的样本获取实际每卡行数，使用 E7/E8 的真实权重和合成激活做独立检查。诊断仅接受 32 的倍数且不超过 19,904 行。复现其他实验时，按实际的 `tokens_per_rank` 列调整以下参数。

```bash
"${research[@]}" workspace/h3/perf/tp_bench.py --gpu-group numa0 --e9-tokens 8992 17344 17376 19904
```

输出目录以 `e9-check-` 开头。`precision.csv` 中的 `first_N` 和 `different_N` 分别表示 N 分块在归约 A 之后首次出现位差的局部计算阶段及该阶段差异元素数。`split_*` 表示整块同步与四分块串行的差异元素数。单侧和双侧分别与相同四分块串行结果比对，涵盖 A、残差、B、末尾门控四个张量。

**仅用仓库内的 CSV 复核候选资格**　这一步可在没有模型和 GPU 的电脑上用 Python 标准库运行。相同分辨率、帧数与实际行数合并成一组。要求该组有预热、至少两条正式样本，每条的 API 和模型耗时都低于原版，所有音画比较相同，且三个层、四个进程的四分块检查均无位差。`next_trial` 只供下一轮研究筛选，未写入线上策略。

```bash
python3 -I -B workspace/h3/perf/e9_review.py docs/h3/E9-samples.csv docs/h3/E9-precision.csv
```

### E10 自适应试验

[试验结果](../../../docs/h3/E10.md)使用通过完整核验的 E9 目录和独立的四卡分层诊断。以下命令会重新启动一个四卡研究服务，串行处理 11 个请求，再退出和回收显存。参数替换成本机对应的目录。第一份目录必须有 `e9.json`，第二份须有三层四卡的 48 条检查。

```bash
research=(bin/with-h3-research envs/h3-research/bin/python -I -B -u)
e9=outputs/h3/experiments/e9-20261218T122422Z
diagnostic=outputs/h3/experiments/e9-check-20261218T125130Z
"${research[@]}" workspace/h3/perf/e10_run.py --gpu-group numa0 --e9 "$e9" --diagnostic "$diagnostic" &&
  trial="outputs/h3/experiments/$(cat logs/h3/perf/e10-latest)" &&
  CUDA_VISIBLE_DEVICES="" "${research[@]}" workspace/h3/perf/e10_compare.py "$trial" "$e9"
```

- [筛选与调度](e10_policy.py)只对这次的 BF16、TP2 × SP2、FL2VA 和 FrameTurbo4 组合生效。试验锁定 E9 观察到的行数与候选表，二分块属于待验证路径。普通服务不读取试验表。
- 首层通过全局进程组交换行数和分块建议。相同行数的策略分歧统一使用整块，行数冲突、拓扑不符或同一请求内形状改变会中止实验。已提交归约后不会重试当前请求。四个工作进程记录的决策必须一致。
- [离线复核](e10_compare.py)检查 E9、E10 的启动参数、物理卡、软件包、模型版本、适配器、进程凭证、输入、时序和媒体，输出 `e10.json` 与 `e10-samples.csv`。CSV 中 `chunks=1` 表示将两处整块归约移至投影外执行，与 E9 的 C 组相同。

### E10.2 和 E11

[结果及局限](../../../docs/h3/E11.md) · [同分块数对照图](../../../docs/h3/E11-layers.svg)

**离线标定**使用独立的研究环境、已校验的 FL2VA 权重和 FrameTurbo4 适配器。在项目根执行，需获分配物理卡 0、1、3、4。缺少标定结果时才启动四个进程，卡序 0、3、1、4，NUMA 0。可用 `--refresh` 强制重测列出的行数。单次最多 16 个不同长度，范围为 32 至 19,904、步长 32，取同一组合成激活的前缀。

```bash
research=(bin/with-h3-research envs/h3-research/bin/python -I -B -u)
perf=workspace/h3/perf
lengths=(8992 12128 13888 13920 16992 17344 17376 17408 19904)
"${research[@]}" "$perf/e11_tune.py" --gpu-group numa0 --tokens "${lengths[@]}" --refresh &&
  tune="outputs/h3/experiments/$(cat logs/h3/perf/tune-latest)"
"${research[@]}" "$perf/e11_tune.py" --gpu-group numa0 --tokens "${lengths[@]}"
```

第一条标定命令打印私有目录并生成芯片与版本记录、每卡原始值和汇总。第二条在全部命中时不会启动 GPU 工作进程，也不会更新 `tune-latest`。增量运行只对未命中的行数做标定，因此要保留用于比较的完整一轮目录。缓存保存在数据盘 `cache/h3-research/h3-tp`，内容为私有 JSON，记录分块数、复用开关、模型层计时和基线计时。改变标定协议或需要复查性能漂移时重新测量。

**整片复验**要求完整的 E1 输入归档，并要求当前环境的标定记录对 19,904 和 12,128 行都选中了分块。使用比 E1 大 4096 的新种子。两次启动共 25 条请求，服务只监听本机 18091。在本轮目录创建 `STOP` 可在当前请求结束后停止，未完成的实验不进入比较。

```bash
replay=outputs/h3/experiments/perf-20261216T131231Z
"${research[@]}" "$perf/e11_run.py" --gpu-group numa0 --replay "$replay" &&
  trial="outputs/h3/experiments/$(cat logs/h3/perf/e11-latest)" &&
  CUDA_VISIBLE_DEVICES="" "${research[@]}" "$perf/e11_compare.py" "$trial" &&
  CUDA_VISIBLE_DEVICES="" "${research[@]}" "$perf/e11_audit.py" "$trial" --tune "$tune" --replay "$replay"
```

比较脚本核对进程、模块导入凭证、请求、决策、耗时、显存与成片。审计脚本从原始计时重建标定决策，检查候选表、种子与原图，导出 `e11-layers.csv`、`e11-trials.csv` 和 `e11-reuse.csv`。这些命令只读取本地材料。对照表中 `tuned` 使用缓存选择，`toggle` 保持同一分块数，仅切换末端的拼接或分块写回路径。对额外保留的 896 × 512 短片，两张量归约均使用整块框架调用。

**补标定未知行数**在已完成的回放退出后执行。第一条在缺少缓存时会使用四卡，第二条用来确认命中。脚本读取四进程的真实决策，校验软硬件指纹后只标定此前未见过的行数。它不修改已生成的实验快照或日常推理服务。重新运行固定对照实验时，候选表仍只包含两个配对规格，以保留未命中对照。

```bash
"${research[@]}" "$perf/e11_tune.py" --gpu-group numa0 --from-replay "$trial"
"${research[@]}" "$perf/e11_tune.py" --gpu-group numa0 --from-replay "$trial"
```

首次补测实际写入新记录时，保留命令打印的标定目录。用下面的命令对照当时的环境指纹和缺失行数，导出 `e11-miss.csv` 与 `e11-miss-trials.csv`。如两次都命中已有缓存，需将 `fill` 设置为之前对应的补测目录，不能用其他轮次代替。审计要求所有配对的成片字节、解码音画和逐帧 SSIM 一致。

```bash
fill="outputs/h3/experiments/$(cat logs/h3/perf/tune-latest)"
CUDA_VISIBLE_DEVICES="" "${research[@]}" "$perf/e11_audit.py" "$trial" \
  --tune "$tune" --replay "$replay" --fill "$fill"
```

### E12 注意力与通信重叠

[结果与选择依据](../../../docs/h3/E12.md) · [GPU 时间线](../../../docs/h3/E12-timeline.svg)

以下命令从项目根运行，使用离线研究环境。仅在已获分配 0、1、3、4 四张卡时运行 GPU 命令。四卡任务会检查占用并获取研究锁。沿用 E11 的 FL2VA BF16、FrameTurbo4、NUMA 0、默认 NCCL 与 0、3、1、4 卡序。需要 E1 的回放素材、E5 的原始对照和当前环境下 E11 的 19,904 行四分块写回策略。命令中的运行目录指本机示例，复现时用对应的本地记录替换。

先用 E5 的庭院镜头采集 E11 注意力路径。选用原始录制的 4 个进程、同一帧和种子，逐层读取每卡 200 个注意力片段，核对快照、输入、工作进程、四分块决策和原片哈希。首轮会导出约 1.5 GiB 时间线，留在数据盘。字段 `ms_saved_slowdown_10` 表示按头数线性分摊通信和计算、总计算耗时增加 10% 时的单层估算省时。

```bash
set -e
research=(bin/with-h3-research envs/h3-research/bin/python -I -B -u)
perf=workspace/h3/perf
out=outputs/h3/experiments
replay="$out/perf-20261216T131231Z"
"${research[@]}" "$perf/e12_trace.py" --gpu-group numa0 --replay "$replay"
trace="$out/$(cat logs/h3/perf/e12trace-latest)"
CUDA_VISIBLE_DEVICES="" "${research[@]}" "$perf/e12_profile.py" "$trace" \
  --baseline "$out/trace-20261218T065123Z/A-default"
"${research[@]}" "$perf/e12_single.py" --gpu 0
```

单卡结果在命令打印的目录中。确认两种长度下候选切分均无位差，再运行四卡测试。输入以相同种子构造。每次确认完整退出后再启动下一次。复制引擎需要双向可访问的同节点对等显存，进程内借用本机 vLLM-Omni 的对称内存分配接口。任意进程或输入存在位差就不计该切分的性能。

```bash
"${research[@]}" "$perf/e12_bench.py" --gpu-group numa0 --transport nccl --valid 39777 39804
nccl="$out/$(cat logs/h3/perf/e12sp-latest)"
"${research[@]}" "$perf/e12_bench.py" --gpu-group numa0 --transport ce --valid 39777 39804
ce="$out/$(cat logs/h3/perf/e12sp-latest)"
python3 -I -B "$perf/e12_figure.py" "$nccl" "$ce" >"$ce/timeline.svg"
```

`e12_run.py` 从两种有效长度和三个输入的四进程记录重建选择，核对源码与环境指纹。没有合格候选时会中止。启动两次相互独立的服务，在同一实例中交替安排原路径、分组串行与重叠三种模式，第二轮反转次序并更换种子。进程加载的临时模块、所有生成物与逐次证据均在当前轮次目录，服务只监听 127.0.0.1 的 18091 端口。创建该轮目录下的 `STOP` 可在当前请求后停止。

```bash
"${research[@]}" "$perf/e12_run.py" --gpu-group numa0 --bench "$ce" --order forward --replay "$replay"
forward="$out/$(cat logs/h3/perf/e12-forward-latest)"
CUDA_VISIBLE_DEVICES="" "${research[@]}" "$perf/e12_compare.py" "$forward" --bench "$ce" --replay "$replay"
"${research[@]}" "$perf/e12_run.py" --gpu-group numa0 --bench "$ce" --order reverse --replay "$replay"
reverse="$out/$(cat logs/h3/perf/e12-reverse-latest)"
CUDA_VISIBLE_DEVICES="" "${research[@]}" "$perf/e12_compare.py" "$forward" "$reverse" --bench "$ce" --replay "$replay"
```

结果写入第二轮的 `e12-pairs.csv` 和 `e12-summary.csv`。完整核验要求输出文件、解码音画、每一帧均一致。复制引擎路径要求两轮正式请求都覆盖两种有效长度，完整请求均值不超过 31.46 秒，完整请求和模型阶段均比原生路径缩短至少 2%，且均比同分组串行更快。通过后生成 `e12-verified.json`，服务启动时复核版本、形状和收益门槛。

### E13 请求级服务

[服务机制和验证](../../../docs/h3/E13.md)。实验只覆盖单请求、四卡、首帧 FL2VA BF16、FrameTurbo4 四步、一个输出，不支持混合批处理、参考模型、续写或二次放大。工作进程从真实请求建立上下文，无需测试序列。性能测试端会从 E1 归档读取输入，使用 E9 和 E11 的同镜头原生输出校验。每轮都包含 4 种规格，首轮预热后按固定随机种子打乱顺序。额外提交一条同一实例自己的请求，在开始去噪后主动取消，检查进程回执与后续恢复。吞吐量按正式请求的完整墙钟时间折算。

新终端先在项目根目录准备这些变量。下例指向本次已通过验收的 E12 第二轮归档。重做实验时替换为新路径。仅在 GPU 0、1、3、4 分配给自己时运行回放或手动服务，两种模式共用研究锁和端口。

```bash
research=(bin/with-h3-research envs/h3-research/bin/python -I -B -u)
perf=workspace/h3/perf
out=outputs/h3/experiments
replay="$out/perf-20261216T131231Z"
reverse="$out/e12-20261218T150601Z"
```

混合回放与离线分析可依次运行。

```bash
"${research[@]}" "$perf/e13_service.py" --gpu-group numa0 --replay "$replay" --rounds 5 \
  --sp-validation "$reverse"
mixed="$out/$(cat logs/h3/perf/e13-latest)"
CUDA_VISIBLE_DEVICES="" "${research[@]}" "$perf/e13_analyze.py" "$mixed" \
  --e9 "$out/e9-20261218T122422Z" --e11 "$out/e11-20261218T135113Z"
```

单独启动研究服务时运行以下命令。它沿用原版视频接口，保持在前台运行，普通 ComfyUI 仍连接自己的服务。临时访问密钥保存在输出提示的 `A-service/api.key`（权限 0600），进程正常退出时移除。不要把密钥写进工作流、终端历史或仓库。待请求完成后在另一终端创建本次会话的 `STOP` 文件，或在前台按 Ctrl+C 关闭研究服务并释放设备。

```bash
"${research[@]}" "$perf/e13_service.py" --gpu-group numa0 --serve --sp-validation "$reverse"
```

省略 `--sp-validation` 即保留原生注意力，仍可使用已有 E11 的 TP 策略。手动服务不会移除 7,840 行的缓存记录。已验证的分组策略只信任本机同一研究环境的实验材料。程序不修改 vLLM-Omni 安装文件，不在服务运行期间增量训练或标定。

### E14 同期对照与复制顺序

[实验设计与结果](../../../docs/h3/E14.md)。仅在 GPU 0、1、3、4 已分配给当前用户时启动 GPU 任务。两个实验共用研究锁，每次启动前检查空闲状态。全部命令在项目根目录执行。以下路径来自本机数据盘，其他机器需要重新生成对应的标定和验证记录。

#### E14.1 原生框架与 E13

```bash
research=(bin/with-h3-research envs/h3-research/bin/python -I -B -u)
perf=workspace/h3/perf
out=outputs/h3/experiments
replay="$out/perf-20261216T131231Z"
proof="$out/e12-20261218T150601Z"
ab=("$perf/e14_run.py" --gpu-group numa0 --replay "$replay" --sp-validation "$proof")
"${research[@]}" "${ab[@]}" --stories outputs/h3/comfyui --dry-run
```

`--dry-run` 仅在 CPU 上检查输入。程序从个人归档的独立首帧分镜中提取四步、124 帧、24 fps 的提示词，去重后排除 E1 已用文本。本次计划固定为 13 条，以文本摘要排序并按奇偶序号分配到两轮。运行时将原始提示词保存在本轮私有目录。后续即使分镜归档有变化，也可以把 `--stories outputs/h3/comfyui` 换为 `--prompts "$previous/prompts.json"`，以之前的私有实验目录为准。

```bash
"${research[@]}" "${ab[@]}" --stories outputs/h3/comfyui
trial="$out/$(cat logs/h3/perf/e14-latest)"
CUDA_VISIBLE_DEVICES="" "${research[@]}" "$perf/e14_analyze.py" "$trial" --replay "$replay"
CUDA_VISIBLE_DEVICES="" "${research[@]}" "$perf/e14_coverage.py" "$trial"
python3 -I -B "$perf/e14_figure.py" "$trial/e14-pairs.csv" >"$trial/latency.svg"
```

首条命令顺次启动四个独立服务，依次为原生、E13、E13、原生。目录名 `A-default` 和 `A-service` 的 A 都指同一种物理卡序。工作进程从请求输入决定策略，测试序列仅由客户端持有。两轮分别使用新的种子，标准组有三个镜头、每镜头每轮两个种子。新提示词组固定同一张首帧。若需中止，向本轮目录下的 `forward` 或 `reverse` 当前子目录写入 `STOP`，当前请求结束后退出。向最外层实验目录写入 `STOP` 在当前服务结束后停止下一次启动。中断的结果不能作为完整对照。

两条离线命令先核对顺序、环境、四进程决策、GPU 遥测和音画，再使用本地分词器从标准组估计固定行数，按实测路径统计未参与标定的提示词。第一条生成 `e14-pairs.csv`、`e14-starts.csv`、`e14-summary.csv`，第二条生成 `e14-lengths.csv`、`e14-coverage.csv`。正式汇总保留回退和变慢样本，以同组两端总耗时算降幅。原始请求、日志、视频和密钥不进入版本库。

#### E14.2 四卡复制顺序消融

```bash
"${research[@]}" "$perf/e14_copy.py" --gpu-group numa0
copy="$out/$(cat logs/h3/perf/e14copy-latest)"
CUDA_VISIBLE_DEVICES="" "${research[@]}" "$perf/e14_copy.py" --audit "$copy"
```

第一条命令实际使用四卡，最后一条仅在 CPU 上读取时间线和进程记录，校验源码、传输顺序、数据大小、依赖和最慢卡耗时。A7 复用 E12 的交替提交，B7 先连续提交第二组的全部跨卡复制，C7 把该组本地写入提前到第一次就绪信号之前。A6 与 A8 分别按 6 + 8 和 8 + 6 分头。保持初始屏障及输出回传依赖。每个方案测试两种长度、三个合成输入、每个输入 30 轮，计时前后检查 BF16 位模式。每次单独采集的轨迹不参与计时。

若 B7 或 C7 在两种长度下均通过门槛，可在 GPU 命令后追加 `--follow-up B` 或 `--follow-up C`，复测对应调度的 7、3、4、6、8 头首组，另有原生和 A7 对照。每轮目录分别保留四份 CSV 和各进程原始证据。额外的 GPU 测试不会替换已通过 E12 验收的日常研究策略。

### E15 动态长度与联合调优

[长度预算、四卡校准和三组验收](../../../docs/h3/E15.md)。项目根目录下运行。仅使用本机数据盘的隔离研究环境。E15 独立保存候选表，原 E11 缓存和普通服务继续使用原配置。

#### CPU 验证

下列命令隐藏所有 GPU。第一项用本机真实权重模拟 19,936 行的 TP2 计算，第二项用两块主存检查 SP2 打包和回传，第三项读取 E14 的原始回执和本地分词器，输出长度预测。归档路径对应本机 E1、E14 两次运行，公开仓库不包含原片、原始分镜和权重。

```bash
research=(bin/with-h3-research envs/h3-research/bin/python -I -B -u)
perf=workspace/h3/perf
out=outputs/h3/experiments
comparison=("$perf/e15_replay.py" --replay "$out/perf-20261216T131231Z" --e14 "$out/e14-20261218T172246Z")
CUDA_VISIBLE_DEVICES="" "${research[@]}" "$perf/e15_cpu.py"
CUDA_VISIBLE_DEVICES="" "${research[@]}" "$perf/e15_layout.py"
CUDA_VISIBLE_DEVICES="" "${research[@]}" "${comparison[@]}" --dry-run
CUDA_VISIBLE_DEVICES="" "${research[@]}" -m unittest discover -s "$perf" -p 'test_e15*.py'
```

#### 四卡校准和整片对照

以下命令使用前面定义的变量。仅在实验室分配了 0、1、3、4 时运行。卡序固定为 0、3、1、4。每次启动会检查空闲状态、现有进程和磁盘路径。以下命令先校准新的 TP 行数，再按 520 次假设请求、300 秒预计 SP 开销选择 10 个有效长度，只测 7 + 7 的串行、重叠和原生三条路径。预算约束只用于选择，实际耗时见 `cost.json`。去掉 `--adaptive 520 300` 将为 10 种长度分别比较 6 + 8、7 + 7、8 + 6。将这三个参数替换为 `--grid` 则在全面比较后追加 116 个长度的 7 + 7 校准。

```bash
"${research[@]}" "$perf/e15_bench.py" --gpu-group numa0 --adaptive 520 300
```

校准成功后会写入目录名。核对输出目录后再进行整片测试。失败或中止不会更新最近一次成功的指针。`--audit` 仅在 CPU 上从四卡原始记录和轨迹重算，不会启动服务。

```bash
calibration="$out/$(cat logs/h3/perf/e15-calibrate-latest)"
CUDA_VISIBLE_DEVICES="" "${research[@]}" "$perf/e15_bench.py" --audit "$calibration"
"${research[@]}" "${comparison[@]}" --calibration "$calibration" --gpu-group numa0
```

整片测试在本机 18091 端口串行运行六个独立实例，顺序为原生、E13、E15、E15、E13、原生。只给 E15 实例注入扩展策略。每次启动前检查固定的 E14 环境指纹。输出包含 `starts.csv`、`pairs.csv` 和 `summary.csv`。汇总仅统计正式请求，包含越界和回退样本。可在实验根目录创建 `STOP` 文件阻止启动下一阶段或下一实例。若需在当前视频结束后停止，在当前实例的 `A-default` 或 `A-service` 上一级目录创建 `STOP` 文件。中断记录不能作为完整验收结果。

```bash
trial="$out/$(cat logs/h3/perf/e15-replay-latest)"
CUDA_VISIBLE_DEVICES="" "${research[@]}" "${comparison[@]}" --calibration "$calibration" --audit "$trial"
python3 -I -B "$perf/e15_cost.py" "$calibration" --replay "$trial"
```

最后一条只对本次选齐 10 种长度的自适应校准计算增量回本点。脚本要求两轮 E15 使用同一校准快照，输出 `calibration.csv`、`planning.csv` 和回放目录下的 `amortization.csv`。只传校准目录时可复核不同预算下的规划与校准开销。本机四卡校准与回放归档分别为 `e15-calibrate-20261219T134810Z` 和 `e15-replay-20261219T135300Z`，均在 `$out` 下。

仓库内的脱敏 CSV 可单独复核。第一条命令只用标准库，检查逐轮计时、精度、覆盖率、音画比对结果、降幅、回本点和图表。第二条将新的路径对照图写入本地回放目录。

```bash
python3 -I -B "$perf/test_e15_reports.py" -v
python3 -I -B "$perf/e15_figure.py" "$trial/pairs.csv" >"$trial/latency.svg"
```

### 离线验证 ComfyUI 保存路径

以下只使用 CPU。第一条测试用小视频模拟客户端返回，覆盖有声和无声、读取元数据、按需转换、坏包拒绝与非 H3 路径。第二条从已生成的三个 MP4 开始计时，分别运行原有和按需转换流程，调用相同的保存节点。路径也可直接换成本机其他 H3 原片。对照组会把整个视频转成浮点张量，首次建议使用 5 秒样片。

```bash
bin/with-platform-env envs/comfyui/bin/python -I -B workspace/h3/perf/check_native_api.py
bin/with-platform-env nice -n 10 numactl --cpunodebind=0 --membind=0 \
  envs/comfyui/bin/python -I -B -u workspace/h3/perf/bench_native.py \
  "$d"/A-default/{bowl,aerial,keeper}/h3.mp4
```

逐次耗时和内存统计写入 `outputs/h3/experiments/save-时间戳/summary.json`，只在原片、预览和组件校验全部通过后生成。[本机结果](../../../docs/h3/PERF-20261218.md)。

## 指标与检查

- `samples.csv` 保留所有请求。`summary.csv` 取每组 3 个热请求中位数，峰值显存和最高温度取最大值。`pairs.csv` 按镜头配对，saved 为原值减测试值，正值表示节省。理论每小时连续出片量按三镜实测总时长折算，未包含进程启动、剪辑和人工操作。
- `api_s` 覆盖本地上传、服务端排队与执行、MP4 编码、约 200 ms 间隔的状态轮询和下载。未包含客户端落盘、ComfyUI 排队和预览。引擎耗时从 OmniTiming 提取，与服务端作业记录交叉核对。
- `devices.csv` 是根目录的逐卡逐镜统计。按 UTC 在请求边界线性插值，对约 500 ms 一次的功率读数做梯形积分。单卡峰值显存取 nvidia-smi 显存占用采样，包含缓存，短时峰值可能遗漏。PCIe 活跃样本采用 GPU 利用率 ≥ 50% 的读数。各变体目录内的同名文件记录 UUID 和 PCI 地址。
- `quality.json` 通过全片解码、声画时长、黑帧和音量检查。SSIM 只比较已编码原片的对应帧。PCM 哈希不一致只能说明样本有差异，不能据此判断音质变差。
- `rank.json` 由日志里的并行组、进程号、GPU UUID 与 PCI 地址核对得到。`audit.json` 只采集本次工作进程的 GPU 和通信配置白名单。`load_at_audit.csv` 是单次整机 GPU 快照。
- `CUDA_VISIBLE_DEVICES="" bin/with-platform-env envs/h3/bin/python -I -B -m unittest discover -s workspace/h3/perf -p 'test*.py'` 离线验证请求格式、显卡映射、配对、遥测积分、采集与区间统计。
