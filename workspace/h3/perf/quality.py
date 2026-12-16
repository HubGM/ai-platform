"""Offline, CPU-only validation of raw FrameTurbo4 E1 outputs.

python3 -B workspace/h3/perf/quality.py outputs/h3/experiments/perf-...Z [--variant B-LOC]

quality.json -> variants[group][shot].  ok covers integrity, not subjective
quality. vs_default compares measured shots at matching frame indices. SSIM
is the mean of ffmpeg's full-resolution All values. Audio equality means
the same sample rate, channels and bit-exact decoded interleaved float32 PCM.
Missing request metadata gives request_equal=null. Different request hashes
invalidate comparisons. Single-group runs retain previously checked groups.
Frame indices are zero-based. pending lists uninspected groups. Top-level
ok requires a full pass. Exit status is for the selected group(s) only.
"""
import argparse
import array
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
from fractions import Fraction


BIN = Path(__file__).resolve().parents[3] / "bin"
BASE = "A-default"
SHOTS = ("warm1", "warm2", "bowl", "aerial", "keeper")
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
           OPENBLAS_NUM_THREADS="1", LC_ALL="C")
FF = [BIN / "ffmpeg", "-nostdin", "-hide_banner", "-v", "error", "-xerror",
      "-cpucount", "1", "-filter_threads", "1", "-filter_complex_threads", "1"]
INPUT = ["-protocol_whitelist", "file", "-threads", "1", "-hwaccel", "none", "-i"]
ERRORS = (OSError, ValueError, KeyError, IndexError, TypeError, ZeroDivisionError,
          subprocess.SubprocessError)


def run(*args):
    proc = subprocess.run(args, capture_output=True, env=ENV, timeout=90)
    if proc.returncode or proc.stderr:
        raise ValueError(proc.stderr.decode(errors="replace")[-400:] or f"exit {proc.returncode}")
    return proc.stdout


def probe(path, row):
    info = json.loads(run(BIN / "ffprobe", "-v", "error", "-cpucount", "1",
                          "-protocol_whitelist", "file", "-threads", "1", "-count_frames",
                          "-show_entries", "format=duration:stream=codec_name,codec_type,"
                          "width,height,avg_frame_rate,nb_frames,nb_read_frames,pix_fmt,"
                          "duration,start_time,sample_rate,channels", "-of", "json", path))
    row["duration_s"] = float(info["format"]["duration"])
    videos = [s for s in info["streams"] if s["codec_type"] == "video"]
    audios = [s for s in info["streams"] if s["codec_type"] == "audio"]
    issues = row["issues"]
    if len(videos) != 1 or len(audios) != 1:
        issues.append(f"expected one video and audio stream, got {len(videos)} and {len(audios)}")
    if videos:
        v = videos[0]
        frames = int(v["nb_read_frames"])
        fps = float(Fraction(v["avg_frame_rate"]))
        row["video"] = dict(width=v["width"], height=v["height"], codec=v["codec_name"],
                            pix_fmt=v["pix_fmt"], fps=fps, frames=frames,
                            duration_s=float(v["duration"]), start_s=float(v["start_time"]))
        if (v["width"], v["height"], fps, frames) != (1344, 768, 24, 124):
            issues.append("expected 1344x768, 24 fps, 124 decoded frames")
        if int(v.get("nb_frames", frames)) != frames or abs(float(v["duration"]) - frames / fps) > .001:
            issues.append("inconsistent video frame count or duration")
        if abs(row["duration_s"] - float(v["duration"])) > .08:
            issues.append("container/video duration mismatch")
    if audios:
        a = audios[0]
        audio = row["audio"] = dict(codec=a["codec_name"], channels=a["channels"],
                                    sample_rate=int(a["sample_rate"]),
                                    duration_s=float(a["duration"]), start_s=float(a["start_time"]))
        if (audio["channels"], audio["sample_rate"]) != (2, 32000):
            issues.append("expected stereo 32000 Hz audio")
        if videos:
            video = row["video"]
            row["av_duration_delta_s"] = round(audio["duration_s"] - video["duration_s"], 6)
            if abs(row["av_duration_delta_s"]) > .08 or abs(audio["start_s"] - video["start_s"]) > .08:
                issues.append("audio/video timing difference > 80 ms")


def check_video(path, video, issues):
    # Print the percentage of dark pixels on every frame, including zero.
    out = run(*FF, *INPUT, path, "-map", "0:v:0", "-vf",
              "blackframe=amount=0:threshold=32,metadata=mode=print:key=lavfi.blackframe.pblack:file=-",
              "-threads", "1", "-fps_mode", "passthrough", "-f", "hash", "-hash", "sha256", "-")
    black = [int(x) for x in re.findall(rb"lavfi.blackframe.pblack=(\d+)", out)]
    video["sha256"] = re.findall(rb"SHA256=([a-f0-9]{64})", out)[0].decode()
    video["black_frames"] = [i for i, x in enumerate(black) if x >= 98]
    video["max_dark_pct"] = max(black)
    if len(black) != video["frames"]:
        issues.append("incomplete frame brightness check")
    if video["black_frames"]:
        issues.append("near-black frame(s): >=98% pixels with luma <32")


def check_audio(path, audio, issues):
    pcm = run(*FF, *INPUT, path, "-map", "0:a:0", "-threads", "1", "-f", "f32le", "-")
    samples = array.array("f", pcm)
    if sys.byteorder != "little":
        samples.byteswap()
    if not samples or not all(map(math.isfinite, samples)):
        raise ValueError("empty or nonfinite decoded audio")
    peak = max(map(abs, samples))
    rms = math.sqrt(math.fsum(s*s for s in samples) / len(samples))
    audio.update(sha256=hashlib.sha256(pcm).hexdigest(), samples_per_channel=len(samples)//audio["channels"],
                 peak_dbfs=round(20*math.log10(peak), 3) if peak else None,
                 rms_dbfs=round(20*math.log10(rms), 3) if rms else None)
    if abs(audio["samples_per_channel"]/audio["sample_rate"] - audio["duration_s"]) > .08:
        issues.append("decoded PCM duration mismatch")
    if rms <= 10**(-70/20):
        issues.append("silent or near-silent audio (RMS <= -70 dBFS)")


def inspect(root, group, shot):
    path = root / group / shot / "h3.mp4"
    row = dict(path=str(path.relative_to(root)), issues=[], warmup=shot in SHOTS[:2])
    try:
        with path.open("rb") as stream:
            row["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        timing = path.with_name("timing.json")
        if timing.is_file() and json.loads(timing.read_text())["sha256"] != row["sha256"]:
            row["issues"].append("file differs from timing.json")
        request = path.with_name("request.json")
        if request.is_file():
            canonical = json.dumps(json.loads(request.read_text()), sort_keys=True).encode()
            row["request_sha256"] = hashlib.sha256(canonical).hexdigest()
        probe(path, row)
        if "video" in row:
            check_video(path, row["video"], row["issues"])
        if "audio" in row:
            check_audio(path, row["audio"], row["issues"])
    except ERRORS as exc:
        row["issues"].append(f"{type(exc).__name__}: {exc}")
    row["ok"] = not row["issues"]
    return row


def compare(root, row, ref):
    if not ref["ok"]:
        row["issues"].append("invalid or missing A-default reference")
        row["ok"] = False
        return
    if not row["ok"]:
        return
    req = None
    if "request_sha256" in row and "request_sha256" in ref:
        req = row["request_sha256"] == ref["request_sha256"]
    diff = row["vs_default"] = dict(
        request_equal=req, reference_sha256=ref["sha256"], file_equal=row["sha256"] == ref["sha256"],
        video_equal=all(row["video"][k] == ref["video"][k] for k in ("pix_fmt", "sha256")),
        audio_equal=all(row["audio"][k] == ref["audio"][k] for k in ("sample_rate", "channels", "sha256")))
    try:
        if req is False:
            raise ValueError("different request from A-default")
        out = run(*FF, *INPUT, root / row["path"], *INPUT, root / ref["path"], "-filter_complex",
                  "[0:v:0]settb=1/24,setpts=N[a];[1:v:0]settb=1/24,setpts=N[b];"
                  "[a][b]ssim=stats_file=-:shortest=1[v]", "-map", "[v]", "-threads", "1", "-f", "null", "-")
        values = [float(s) for s in re.findall(rb"All:([0-9.-]+)", out)]
        if len(values) != row["video"]["frames"]:
            raise ValueError("incomplete SSIM comparison")
        diff.update(ssim_frames=len(values), ssim_mean=round(statistics.mean(values), 7),
                    ssim_min=min(values), ssim_min_frame=values.index(min(values)))
    except ERRORS as exc:
        row["issues"].append(f"{type(exc).__name__}: {exc}")
        row["ok"] = False


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path)
    parser.add_argument("--variant", help="check only this group plus any required reference shots")
    args = parser.parse_args()
    root = args.root.resolve()
    target = root / "quality.json"
    plan = root / "plan.json"
    groups = (json.loads(plan.read_text())["variants"] if plan.exists()
              else sorted({f.parent.parent.name for f in root.glob("*/*/h3.mp4")}))
    if not groups or any(not re.fullmatch(r"[\w-]+", g) for g in groups):
        parser.error("no valid variants in plan.json or */*/h3.mp4")
    if args.variant and args.variant not in groups:
        parser.error("unknown group")
    selected = [args.variant] if args.variant else groups
    variants = json.loads(target.read_text())["variants"] if args.variant and target.exists() else {}
    old_reference = variants.get(BASE)
    for group in selected:
        variants[group] = {s: inspect(root, group, s) for s in SHOTS}
    refs = (variants[BASE] if BASE in selected else
            {s: inspect(root, BASE, s) for s in SHOTS[2:]} if BASE in groups else {})
    # A changed reference invalidates comparisons retained from earlier calls.
    if old_reference and refs:
        if any(not refs[s]["ok"] or refs[s].get(k) != old_reference[s].get(k)
               for s in SHOTS[2:] for k in ("sha256", "request_sha256")):
            variants = {args.variant: variants[args.variant]}
    for group in selected:
        if group != BASE and refs:
            for shot in SHOTS[2:]:
                compare(root, variants[group][shot], refs[shot])
        for shot, row in variants[group].items():
            print(group, shot, "OK" if row["ok"] else row["issues"])
    pending = [g for g in groups if g not in variants]
    passed = all(row["ok"] for group in variants.values() for row in group.values())
    report = dict(ok=passed and not pending, pending=pending, reference=BASE if refs else None, variants=variants)
    with tempfile.NamedTemporaryFile("w", dir=root, delete=False, prefix=".quality-") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    Path(stream.name).replace(target)
    return 0 if all(r["ok"] for g in selected for r in variants[g].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
