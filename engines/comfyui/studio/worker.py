#!/usr/bin/env python3
"""Composite a recorded person over a still studio plate. One JSON request per adapter worker."""
import hashlib
import itertools
import json
import os
import signal
import subprocess
import sys
import tempfile
import traceback
from contextlib import ExitStack, contextmanager
from fractions import Fraction
from pathlib import Path

CLOCK = Fraction(1, 90000)
MAX_PIXELS = 4096 * 2160
CHUNK = 240
MODEL = "rvm-mobilenetv3"
# Restrict FFmpeg to local camera containers, even when the uploaded file has a misleading name.
INPUT = ["-protocol_whitelist", "file,pipe", "-format_whitelist", "mov,matroska,webm,avi"]
GRADES = {"neutral": (1, 1, 1), "warm": (1.026, 1, .972), "cool": (.976, 1, 1.026)}


OPAQUE = [max(0, min(255, round(255 * (i - 204) / 46))) for i in range(256)]


def probe(path):
    raw = subprocess.check_output(["ffprobe", "-v", "error", *INPUT, "-show_streams",
                                   "-of", "json", str(path)], timeout=30)
    streams = json.loads(raw)["streams"]
    video = next((s for s in streams if s["codec_type"] == "video" and
                  not s.get("disposition", {}).get("attached_pic")), None)
    if not video:
        raise ValueError("recording contains no video track")
    w, h = video["width"], video["height"]
    if w <= 0 or h <= 0 or w * h > MAX_PIXELS or max(w, h) > 4096:
        raise ValueError("studio video supports camera recordings up to 4096 × 2160 (either orientation)")
    if video.get("sample_aspect_ratio", "1:1") not in ("0:1", "1:1", "N/A"):
        raise ValueError("export a square-pixel camera recording")
    return video, next((s for s in streams if s["codec_type"] == "audio"), None)


def rgb_filter(video):
    # Convert tagged HDR phone footage into a 100-nit BT.709 working space before inference or grading.
    transfer = video.get("color_transfer")
    if transfer in ("arib-std-b67", "smpte2084"):
        matrix = {"bt2020nc": "2020_ncl", "bt2020c": "2020_cl", "bt709": "709"}.get(
            video.get("color_space"), "2020_ncl")
        primaries = "709" if video.get("color_primaries") == "bt709" else "2020"
        return (f"zscale=pin={primaries}:min={matrix}:tin={transfer}:t=linear:npl=100,"
                "format=gbrpf32le,zscale=p=709,tonemap=tonemap=mobius:desat=2,"
                "zscale=t=709:m=709:r=limited,format=yuv444p,format=rgb24")
    if video.get("color_primaries") in ("bt2020", "smpte432"):
        raise ValueError("export wide-gamut SDR footage as Rec.709 or tagged HDR (HLG/PQ)")
    return "format=rgb24"


@contextmanager
def decoded(path, video):
    import av
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-copyts", "-filter_threads", "2",
           "-threads", "2", *INPUT, "-i", str(path), "-map", f"0:{video['index']}",
           "-vf", rgb_filter(video), "-fps_mode", "passthrough", "-enc_time_base", "demux",
           "-c:v", "rawvideo", "-threads:v", "1", "-avoid_negative_ts", "disabled", "-f", "nut", "pipe:1"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        try:
            with av.open(proc.stdout, format="nut") as inp:
                def frames():
                    yield from inp.decode(video=0)
                    if proc.wait():
                        raise ValueError("FFmpeg failed to decode the complete camera recording")
                yield frames()
        finally:
            proc.stdout.close()
            if proc.poll() is None:
                proc.terminate()


def studio_plate(path, size, background_scale=1.0):
    from PIL import Image, ImageFilter, ImageOps
    with Image.open(path) as im:
        if im.width * im.height > 64_000_000:
            raise ValueError("studio plate exceeds 64 megapixels")
        plate = ImageOps.fit(ImageOps.exif_transpose(im).convert("RGB"), size,
                             method=Image.Resampling.LANCZOS, bleed=(1 - 1 / background_scale) / 2)
    return plate.filter(ImageFilter.GaussianBlur(min(size) * .001))


def composite(rgb, estimated, alpha, plate, grade, matcher=None):
    import numpy as np
    from PIL import Image
    # Remove old-room spill on translucent hair, with a little reflected plate colour.
    # Fade back to original phone pixels as coverage rises from 80% to 98%.
    mask = Image.fromarray(np.rint(np.clip(alpha, 0, 1) * 255).astype(np.uint8))
    edge = Image.blend(Image.fromarray(estimated), plate, .025)
    foreground = Image.composite(Image.fromarray(rgb), edge, mask.point(OPAQUE))
    if matcher is not None:
        foreground = matcher.apply(foreground, alpha)
    result = Image.composite(foreground, plate, mask)
    if grade != "neutral":
        lut = [min(255, round(i * gain)) for gain in GRADES[grade] for i in range(256)]
        result = result.point(lut)
    return np.asarray(result)


def output_video(path, size, rate):
    import av
    container = av.open(str(path), "w", format="mp4",
                        options={"movie_timescale": "90000", "video_track_timescale": "90000"})
    try:
        stream = container.add_stream("libx264", rate=rate)
        stream.width, stream.height = size
        stream.pix_fmt = "yuv420p"
        stream.time_base = stream.codec_context.time_base = CLOCK
        stream.codec_context.max_b_frames = 0
        stream.codec_context.thread_count = 4
        stream.options = {"preset": "veryfast", "crf": "17",
                          "x264-params": "colorprim=bt709:transfer=bt709:colormatrix=bt709"}
    except BaseException:
        container.close()
        raise
    return container, stream


def sync(path):
    with path.open("rb") as f:
        os.fsync(f.fileno())


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def save_json(path, data, durable=False):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data))
    if durable:
        sync(temp)
    temp.replace(path)
    if durable:
        sync_dir(path.parent)


class Paused(Exception):
    pass


def check_pause(job):
    if (job / "PAUSE").exists():
        raise Paused()


def signature(path, job):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(4 << 20):
            check_pause(job)
            digest.update(block)
    return digest.hexdigest()


def write_chunk(frames, first_idx, spec, job, checkpoint, state, matte, plate, matcher, rate):
    import av
    index = len(state["parts"])
    segment = checkpoint / f"part-{index}.mp4"
    state_file = checkpoint / f"matte-{index}.safetensors"
    start = last = None
    count = 0
    at_end = False
    paused = False
    with ExitStack() as stack:
        while count < CHUNK:
            if (job / "PAUSE").exists():
                paused = True
                break
            frame = next(frames, None)
            if frame is None:
                at_end = True
                break
            if (frame.width, frame.height) != plate.size:
                raise ValueError("camera dimensions changed within the recording")
            if frame.pts is None:
                raise ValueError("camera frame has no presentation timestamp")
            pts = round(frame.pts * frame.time_base / CLOCK)
            previous = state["parts"][-1]["last"] if state["parts"] else None
            if (count and pts <= last) or (count == 0 and previous is not None and pts <= previous):
                raise ValueError("camera contains repeated or decreasing video timestamps")
            if count == 0:
                start = pts
                container, stream = output_video(segment, plate.size, rate)
                stack.callback(container.close)
            last = pts
            rgb = frame.to_ndarray(format="rgb24")
            estimated, alpha = matte.predict_foreground(rgb)
            result = composite(rgb, estimated, alpha, plate, spec["grade"], matcher)
            encoded = av.VideoFrame.from_ndarray(result, format="rgb24").reformat(
                format="yuv420p", dst_colorspace="ITU709")
            encoded.time_base, encoded.pts = CLOCK, pts - start
            for packet in stream.encode(encoded):
                container.mux(packet)
            count += 1
            if count == 1 or count % 12 == 0:
                save_json(job / "progress.json", {"stage": "studio", "step": first_idx + count,
                                                  "total": state["total"]})
        if count:
            for packet in stream.encode():
                container.mux(packet)
    if count:
        sync(segment)
        matte.save(state_file)
        sync(state_file)
        state["parts"].append({"start": start, "last": last, "frames": count})
    if count or at_end:
        state["complete"] = at_end
        save_json(checkpoint / "manifest.json", state, durable=True)
        if count and index > 0:
            (checkpoint / f"matte-{index - 1}.safetensors").unlink(missing_ok=True)
    if paused:
        raise Paused()


def stitch(checkpoint, state, path, end_pts, rate, job):
    """Join independently encoded chunks using absolute timestamps. Set durations across chunk boundaries."""
    import av
    origin = state["parts"][0]["start"]
    with av.open(str(path), "w", format="mp4", options={"movie_timescale": "90000",
                 "video_track_timescale": "90000", "avoid_negative_ts": "disabled"}) as out:
        stream = pending = None
        for i, part in enumerate(state["parts"]):
            check_pause(job)
            with av.open(str(checkpoint / f"part-{i}.mp4")) as src:
                if stream is None:
                    stream = out.add_stream_from_template(src.streams.video[0])
                    stream.time_base = CLOCK
                for packet in src.demux(video=0):
                    if packet.pts is None:
                        continue
                    pts = round(packet.pts * packet.time_base / CLOCK) + part["start"] - origin
                    packet.stream = stream
                    packet.time_base = CLOCK
                    packet.dts = packet.pts = pts  # each chunk uses zero B-frames
                    if pending is not None:
                        pending.duration = pts - pending.pts
                        out.mux(pending)
                    pending = packet
        if pending is None:
            raise ValueError("recording contains no decoded frames")
        duration = end_pts - origin - pending.pts if end_pts is not None else 0
        pending.duration = duration if duration > 0 else max(1, round(1 / (rate * CLOCK)))
        out.mux(pending)


def publish(video_path, audio, silent, output, job, first_pts):
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-y", "-copyts",
           "-itsoffset", f"{float(first_pts * CLOCK):.9f}", "-i", str(silent)]
    if audio:
        cmd.extend([*INPUT, "-i", str(video_path), "-map", "0:v:0", "-map", f"1:{audio['index']}",
                    "-c:a", "copy" if audio["codec_name"] == "aac" else "aac"])
        if audio["codec_name"] != "aac":
            cmd.extend(["-b:a", "192k"])
    else:
        cmd.extend(["-map", "0:v:0"])
    cmd.extend(["-c:v", "copy", "-map_metadata", "-1", "-map_chapters", "-1",
                "-movie_timescale", "90000", "-avoid_negative_ts", "disabled", "-movflags", "+faststart",
                "-f", "mp4", str(output)])
    with subprocess.Popen(cmd) as proc:
        try:
            while proc.poll() is None:
                check_pause(job)
                try:
                    proc.wait(.25)
                except subprocess.TimeoutExpired:
                    pass
            if proc.returncode:
                raise ValueError("could not mux the studio video and original audio")
        finally:
            if proc.poll() is None:
                proc.terminate()


def render(spec, matte_factory=None):
    job = Path(spec["job_dir"])
    try:
        return _render(spec, job, matte_factory)
    except Paused:
        return {"state": "paused"}


def _render(spec, job, matte_factory):
    if spec["model"] != MODEL or spec["grade"] not in GRADES:
        raise ValueError("unknown studio model or grade")
    check_pause(job)
    path = Path(spec["video"])
    video, audio = probe(path)
    rate = Fraction(video.get("avg_frame_rate") or "0/1") if video.get("avg_frame_rate") != "0/0" else 0
    if not 0 < rate <= 240:
        rate = Fraction(30)
    lighting_match = spec.get("lighting_match", "auto")
    background_scale = spec.get("background_scale", 1.0)
    if lighting_match not in ("auto", "off"):
        raise ValueError("lighting_match must be auto or off")
    if type(background_scale) not in (int, float) or not 1 <= background_scale <= 2:
        raise ValueError("background_scale must be a number from 1 to 2")
    inputs = {"model": MODEL, "grade": spec["grade"], "video": signature(path, job),
              "background": signature(spec["background"], job)}
    identity = {"version": 2, "lighting_match": lighting_match, "background_scale": background_scale, **inputs}
    checkpoint = job / "ckpt" / "studio"
    checkpoint.mkdir(parents=True, exist_ok=True)
    manifest = checkpoint / "manifest.json"
    if manifest.exists():
        state = json.loads(manifest.read_text())
        if state["identity"] == {"version": 1, **inputs} and background_scale == 1:
            # Keep the look of already encoded segments when resuming a first-release job.
            lighting_match = "off"
        elif state["identity"] != identity:
            raise ValueError("studio checkpoint does not match the inputs or rendering settings")
    else:
        state = {"identity": identity, "parts": [], "complete": False,
                 "total": int(video.get("nb_frames") or 0)}
    if not state["complete"]:
        with decoded(path, video) as frames:
            done = sum(part["frames"] for part in state["parts"])
            first = next(frames, None)
            camera_reference = (first.to_ndarray(format="rgb24")
                                if first is not None and lighting_match == "auto" else None)
            for _ in range(done):
                check_pause(job)
                if first is None:
                    raise ValueError("video ended before the saved checkpoint")
                first = next(frames, None)
            if first is None:
                if not done:
                    raise ValueError("recording contains no decoded frames")
                state["complete"] = True
                save_json(manifest, state, durable=True)
            else:
                if first.width % 2 or first.height % 2:
                    raise ValueError("H.264 studio output requires an even width and height")
                plate = studio_plate(spec["background"], (first.width, first.height), background_scale)
                matcher = None
                if lighting_match == "auto":
                    from matching import StudioMatcher
                    matcher = StudioMatcher(plate, camera_reference)
                if matte_factory is None:
                    from matting import TemporalMatte
                    matte_factory = TemporalMatte
                check_pause(job)
                matte = matte_factory()
                if done:
                    matte.restore(checkpoint / f"matte-{len(state['parts']) - 1}.safetensors")
                frames = itertools.chain([first], frames)
                while not state["complete"]:
                    write_chunk(frames, done, spec, job, checkpoint, state, matte, plate, matcher, rate)
                    done = sum(part["frames"] for part in state["parts"])
                del matte
    check_pause(job)
    end_pts = None
    if "duration_ts" in video:
        end_pts = round((int(video.get("start_pts", 0)) + int(video["duration_ts"])) *
                        Fraction(video["time_base"]) / CLOCK)
    out = job / "out"
    out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".studio-", dir=checkpoint) as tmp:
        silent, final = Path(tmp) / "video.mp4", Path(tmp) / "studio.mp4"
        stitch(checkpoint, state, silent, end_pts, rate, job)
        publish(path, audio, silent, final, job, state["parts"][0]["start"])
        sync(final)
        check_pause(job)
        final.replace(out / "studio.mp4")
        sync_dir(out)
    return {"state": "succeeded", "outputs": [f"{spec['out']}/studio.mp4"]}


def main():
    protocol = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    # A normal adapter stop unwinds the ffmpeg pipes and reaps child processes.
    def stop(signum, frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, stop)
    for line in sys.stdin:
        try:
            spec = json.loads(line)
            if spec.get("cmd") != "render":
                raise ValueError("unknown studio command")
            reply = render(spec)
        except Exception as exc:
            traceback.print_exc()
            reply = {"state": "failed", "error": f"{type(exc).__name__}: {exc}"[:1000]}
        print(json.dumps(reply), file=protocol, flush=True)


if __name__ == "__main__":
    main()
