# H3 四卡推理实验

在 `/lfs1/users/chyan/ai-platform` 执行。测试专用实例绑定本机 18091，使用独立的随机密钥、作业目录与进程组。模型与缓存复用数据盘上的隔离环境。运行前确认有 GPU 5、6、8、9 的使用权，运行中避免在 ComfyUI 中提交同卡作业。脚本通过项目锁和逐组预检检查冲突，不会抢占其他任务。项目锁无法替代实验室调度器。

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
- `bin/with-platform-env python3 -B workspace/h3/perf/test_perf.py` 可离线运行请求格式、反向排序、显卡映射、配对和遥测积分测试。
