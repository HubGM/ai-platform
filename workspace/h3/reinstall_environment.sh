#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
# Explicitly recreate an absent environment; never replace an existing one.
if [[ -e "$root/envs/h3/pyvenv.cfg" ]]; then
  printf 'Existing H3 environment found. Use its saved lock and inspect changes before replacing it.\n' >&2
  exit 1
fi
"$root/bin/with-platform-env" uv venv --python /usr/bin/python3 "$root/envs/h3"
"$root/bin/with-platform-env" uv pip install --python "$root/envs/h3/bin/python" \
  --torch-backend=cu130 -r "$root/logs/setup/requirements.lock.txt"
cuda_prefix="$root/envs/h3/lib/python3.12/site-packages/nvidia/cu13"
if [[ ! -e "$cuda_prefix/lib64" ]]; then
  ln -s lib "$cuda_prefix/lib64"
fi
# Keep the H3-only legacy -vsync 0 compatibility layer on rebuild.
if [[ ! -e "$root/envs/h3/bin/ffmpeg" && ! -L "$root/envs/h3/bin/ffmpeg" ]]; then
  ln -s ../../../workspace/h3/ffmpeg-compat "$root/envs/h3/bin/ffmpeg"
fi
"$root/bin/with-platform-env" uv pip check --python "$root/envs/h3/bin/python"
printf 'Python header and FFmpeg source/version checks are recorded in logs/setup and workspace/h3/reference.\n'
