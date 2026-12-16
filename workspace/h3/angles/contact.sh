set -eu
for k in "$@";do
 folder=$(python3 -B -c "import json;print(json.load(open('logs/comfy/accept-h3/$k.history.json'))['outputs']['2']['images'][0]['subfolder'])")
 bin/ffmpeg -v error -y -i "outputs/h3/comfyui/$folder/frame-%02d.png" -vf "scale=448:256,tile=3x1" -q:v 2 -frames:v 1 "outputs/h3/experiments/angles-20261215/$k.jpg"
 echo "$folder"
done
