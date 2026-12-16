set -eu
d=workspace/h3/repair
n=workspace/comfy/ComfyUI-0.48.0/custom_nodes/h3_storyboard
cmp "$n/__init__.py" "$d/before/__init__.py"
test -z "$(ss -ltnH 'sport = :8091')"
bin/h3-comfy status |grep 'H3 numa1'
python3 -B -c "import sys;sys.path.insert(0,'tmp/comfy');from check import call;assert not any(call('/api/queue').values())"
bin/h3-comfy stop
cp "$d"/{vision_node.py,repair_node.py,__init__.py} "$n/"
if ! bin/h3-comfy start numa1 || ! python3 -B -c "import sys;sys.path.insert(0,'tmp/comfy');from check import call;print(call('/api/object_info/H3SmartRepair')['H3SmartRepair']['input'])";then
 bin/h3-comfy stop;cp "$d/before/"{vision_node,__init__}.py "$n/";bin/h3-comfy start numa1;exit 1
fi
