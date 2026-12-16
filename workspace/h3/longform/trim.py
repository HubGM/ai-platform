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
