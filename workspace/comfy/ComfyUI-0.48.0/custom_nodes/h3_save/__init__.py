"""Keep the native H3 response, plus a VS Code preview and a replayable prompt."""
import datetime
import json
import os
from pathlib import Path
import subprocess
import uuid

import folder_paths
from h3_local import ROOT


class SaveH3:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"video":("VIDEO",)},
                "hidden":{"prompt":"PROMPT","extra_pnginfo":"EXTRA_PNGINFO"}}

    RETURN_TYPES=()
    OUTPUT_NODE=True
    FUNCTION="save"
    CATEGORY="vLLM-Omni"

    def save(self, video, prompt=None, extra_pnginfo=None):
        root=Path(folder_paths.get_output_directory()).resolve()
        if root.stat().st_dev==os.stat('/').st_dev:
            raise RuntimeError("H3 output must be on a data disk.")
        name=datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"-"+uuid.uuid4().hex[:8]
        folder=root/name
        folder.mkdir(mode=0o700)
        original=folder/'h3.mp4'
        preview=folder/'h3-vscode.mp4'
        if hasattr(video,"h3_native_mp4"):
            original.write_bytes(video.h3_native_mp4)
        else:
            video.save_to(str(original))
        metadata={"prompt":prompt,"extra_data":{"extra_pnginfo":extra_pnginfo or {}}}
        (folder/"api.json").write_text(json.dumps(metadata,ensure_ascii=False,indent=2))
        if (extra_pnginfo or {}).get('workflow'):
            (folder/"workflow.json").write_text(json.dumps(extra_pnginfo["workflow"],ensure_ascii=False,indent=2))
        if hasattr(video,'h3_shots'):
            (folder/'shots.json').write_text(json.dumps(video.h3_shots,ensure_ascii=False,indent=2))
        if hasattr(video,'h3_continuation'):
            trim_longform(original,video.h3_continuation)
        subprocess.run([ROOT/"bin/ffmpeg","-nostdin","-n","-v","error","-xerror","-i",original,
                        "-map","0:v:0","-map","0:a:0","-c:v","copy","-af","loudnorm=I=-18:TP=-2:LRA=7,aresample=48000",
                        "-c:a","libmp3lame","-b:a","192k","-movflags","+faststart",preview],check=True)
        return {"ui":{"images":[{"filename":preview.name,"subfolder":name,"type":"output"}],"animated":[True]}}

NODE_CLASS_MAPPINGS={"H3SaveClip":SaveH3}
NODE_DISPLAY_NAME_MAPPINGS={"H3SaveClip":"保存 H3 原片和有声预览"}

def trim_longform(original,meta):
    """Keep the aligned source, encode the exact cut and prevent a click at the end."""
    folder=original.parent
    raw=folder/'h3-native.mp4'
    original.rename(raw)
    manifest=folder/'continuation.json'
    manifest.write_text(json.dumps(meta,ensure_ascii=False,indent=2))
    duration=meta['duration']
    def probe(file):
        streams=json.loads(subprocess.check_output([ROOT/'bin/ffprobe','-v','error','-show_streams','-of','json',file]))['streams']
        v=next(x for x in streams if x['codec_type']=='video')
        a=next(x for x in streams if x['codec_type']=='audio')
        if (v['width'],v['height'],v['r_frame_rate'])!=(1344,768,'24/1') or float(a['duration'])<duration-.025:
            raise ValueError('长片长度或格式异常，已保留原片')
        return int(v['nb_frames'])
    count=probe(raw)
    if count<meta['frames']:raise ValueError('原片长度不足，已保留原片')
    subprocess.run([ROOT/'bin/ffmpeg','-nostdin','-n','-v','error','-xerror','-i',raw,
        '-map','0:v:0','-map','0:a:0','-t',str(duration),'-vf',f"trim=end_frame={meta['frames']},setsar=1",
        '-c:v','libx264','-preset','veryfast','-threads','5','-crf','15','-pix_fmt','yuv420p',
        '-af',f'aresample=48000,atrim=end_sample={duration*48000},afade=t=out:st={duration-.15}:d=0.15',
        '-c:a','aac','-b:a','192k','-movflags','+faststart',original],check=True,timeout=600)
    if probe(original)!=meta['frames']:raise ValueError('成片帧数异常')
    meta['native_frames']=count
    manifest.write_text(json.dumps(meta,ensure_ascii=False,indent=2))
