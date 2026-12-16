set -euo pipefail
o=outputs/h3/experiments/angles-20261215
clip=$(python3 -B -c "import json;print(json.load(open('logs/comfy/accept-h3/31.acceptance.json'))['folder'])")
old=outputs/h3/comfyui/20261215T161710Z-fface6d3
bin/ffmpeg -v error -n -nostdin -threads 3 -ss 15 -t 15 -i "$old/h3.mp4" -threads 3 -i "$clip/h3.mp4" -filter_complex_threads 2 -filter_complex '[0:v]scale=672:384,setsar=1[a];[1:v]scale=672:384,setsar=1[b];[a][b]hstack=inputs=2:shortest=1[v]' -map '[v]' -map 1:a -c:v libx264 -threads 5 -preset veryfast -crf 16 -pix_fmt yuv420p -c:a copy -movflags +faststart "$o/comparison.mp4"
bin/ffmpeg -v error -xerror -i "$o/comparison.mp4" -f null -
bin/ffprobe -v error -show_entries stream=codec_name,duration,width,height,nb_frames -of compact "$o/comparison.mp4"
bin/ffmpeg -v error -n -i "$clip/h3.mp4" -vf 'fps=1,scale=256:146,tile=5x3:padding=2' -q:v 2 -frames:v 1 "$o/new.jpg"
