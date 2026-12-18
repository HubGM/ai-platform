#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ "${AI_PLATFORM_ROOT:-}" != "$root" ]]; then
  exec "$root/bin/with-platform-env" "$0" "$@"
fi
# Use NUMA1 by default after this host's CPU-memory bandwidth measurements.
# Both choices use two PIX pairs and the validated TP2 x Ulysses2 ordering.
case "${H3_GPU_GROUP:-numa1}" in
  numa0) selected=0,1,3,4; ordered=0,3,1,4; node=0 ;;
  numa1) selected=5,6,8,9; ordered=5,8,6,9; node=1 ;;
  pair34)
    # Command preparation only. h3-perf holds the overlapping NUMA0 locks.
    [[ "${1:-}" != --run && "${H3_PARTITION:-}" == FrameTurbo4 ]] || exit 2
    selected=3,4; ordered=3,4; node=0 ;;
  pair89) selected=8,9; ordered=8,9; node=1 ;;
  *) printf 'H3_GPU_GROUP must be numa0, numa1 or pair89\n' >&2; exit 2 ;;
esac
export CUDA_VISIBLE_DEVICES="$ordered"
case "${H3_NCCL_PROFILE:-default}" in
  default) unset NCCL_P2P_LEVEL ;;
  throughput) export NCCL_P2P_LEVEL=LOC ;;
  *) printf 'H3_NCCL_PROFILE must be default or throughput\n' >&2; exit 2 ;;
esac
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_OMNI_VIDEO_SYNC_TIMEOUT=1800
extra=()
case "${H3_PARTITION:-FL2VA}" in
  FL2VA|Ref2VA) model="$root/models/MiniMax-H3/${H3_PARTITION:-FL2VA}" ;;
  RefTurbo4|RefTurbo8|FrameTurbo4)
    if [[ "$H3_PARTITION" == RefTurbo* ]]; then
      model="$root/models/MiniMax-H3/Ref2VA"
      task=ref2va
      # A 12-window H3 job can exceed the default 600 s executor deadline.
      if [[ "$H3_PARTITION" == RefTurbo4 ]]; then
        export VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=2400
        export VLLM_OMNI_VIDEO_SYNC_TIMEOUT=2700
      fi
      python -B "$root/workspace/h3/ref2va_ready.py"
    else
      model="$root/models/MiniMax-H3/FL2VA"
      task=fl2va
    fi
    adapter=$(python -B "$root/workspace/h3/turbo2/ready.py" "$H3_PARTITION" --full)
    extra=(--task-type "$task" --lora-backend peft --lora-path "$adapter") ;;
  Turbo8)
    model="$root/models/MiniMax-H3/FL2VA"
    adapter=$(python -B "$root/workspace/h3/turbo/ready.py" --full)
    extra=(--task-type fl2va --lora-backend peft --lora-path "$adapter") ;;
  FastH3)
    model="$root/models/MiniMax-H3/FL2VA"
    adapter=$(python -B "$root/workspace/h3/fast/ready.py" --full)
    extra=(--task-type fl2va --served-model-name FastH3 --lora-path "$adapter") ;;
  *) printf 'Unknown H3 partition\n' >&2; exit 2 ;;
esac
# With two GPUs distribute the DiT via TP, stream only the text encoder.
parallel=(--num-gpus 4 --tensor-parallel-size 2 --usp 2 --ring 1
  --text-encoder-tp-size 4 --vae-patch-parallel-size 4)
if [[ "${H3_GPU_GROUP:-}" == pair89 || "${H3_GPU_GROUP:-}" == pair34 ]];then
  parallel=(--num-gpus 2 --tensor-parallel-size 2 --usp 1 --ring 1
    --text-encoder-tp-size 2 --vae-patch-parallel-size 2
    --diffusion-offload-config '{"mode":"layer","components":["text_encoder"]}')
fi
cmd=(numactl "--cpunodebind=$node" "--membind=$node" vllm serve "$model"
  --omni --host 127.0.0.1 --port 8091 --trust-remote-code
  --init-timeout 2100 --stage-init-timeout 1950
  "${parallel[@]}"
  --vae-parallel-mode tile --vae-use-tiling
  --diffusion-attention-backend CUDNN_ATTN "${extra[@]}")
# Keep the measured modes tied to their original four-card groups. A saved
# preference for the other group leaves this launch at its normal defaults.
if [[ "${H3_PARTITION:-}" == FrameTurbo4 && "${H3_GPU_GROUP:-numa1}" != pair* &&
      "${H3_NCCL_PROFILE:-default}" == default ]]; then
  frame_mode="${H3_FRAME4_MODE:-}"
  if [[ -z "$frame_mode" ]]; then
    frame_mode=$("$root/bin/h3-frame4-mode" status)
  fi
  case "${H3_GPU_GROUP:-numa1}:$frame_mode" in
    *:default|numa0:eager|numa1:guard) ;;
    numa1:eager) cmd+=(--enforce-eager) ;;
    numa0:guard)
      cmd=("$root/envs/h3/bin/python" -I -B "$root/workspace/h3/perf/compile_patch.py" "${cmd[@]}") ;;
    *) printf 'Expected default, eager or guard for FrameTurbo4\n' >&2; exit 2 ;;
  esac
fi
if [[ "${1:-}" != --run ]]; then
  printf 'Prepared launch command (use --run after model and GPU checks):\n'
  printf '%q ' "${cmd[@]}"
  printf '\n'
  exit 0
fi
if [[ "${H3_PARTITION:-FL2VA}" == Ref2VA ]]; then
  python -B "$root/workspace/h3/ref2va_ready.py"
fi
python "$root/workspace/h3/preflight.py" --require-model --gpus "$selected"
exec 9>"$root/locks/h3-$selected.lock"
flock -n 9 || { printf 'H3 GPU group already reserved by this project.\n' >&2; exit 1; }
exec "${cmd[@]}"
