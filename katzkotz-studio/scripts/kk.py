"""katzkotz-studio – shared engine.

Everything an effect needs: read and fit video to 1080x1920 without bars or
distortion, cut the person out of the background (MediaPipe), find the face,
fonts, easing, a light film finish (grade, grain, vignette), writing H.264 + AAC,
writing a separate alpha layer, and a contact sheet for checking before delivery.
"""
from __future__ import annotations
import json, math, os, subprocess, tempfile
from dataclasses import dataclass
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FONTS = os.path.join(ROOT, "fonts")
MODELS = os.path.join(ROOT, "models")
W, H = 1080, 1920
BRAND = "#FFC93C"
# Instagram / TikTok UI covers these areas – never put captions there.
SAFE = dict(top=220, bottom=380, right=140, left=60)


# ---------- easing ----------
def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))

def ease_out_expo(x):
    x = clamp(x); return 1 if x == 1 else 1 - 2 ** (-10 * x)

def ease_in_out_cubic(x):
    x = clamp(x); return 4 * x ** 3 if x < .5 else 1 - (-2 * x + 2) ** 3 / 2

def ease_out_back(x, s=1.70158):
    x = clamp(x); c3 = s + 1; return 1 + c3 * (x - 1) ** 3 + s * (x - 1) ** 2


# ---------- fonts ----------
def font(name: str = "Rubik-900", size: int = 120) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(os.path.join(FONTS, name + ".ttf"), size, layout_engine=ImageFont.Layout.RAQM)


def hex2rgb(h):
    h = h.lstrip('#'); return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


# ---------- probe / io ----------
def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                          "stream=codec_type,width,height,r_frame_rate:stream_side_data=rotation:format=duration",
                          "-of", "json", path], capture_output=True, text=True).stdout
    j = json.loads(out); v = next(s for s in j["streams"] if s["codec_type"] == "video")
    num, den = map(int, v["r_frame_rate"].split('/'))
    rot = 0
    for sd in v.get("side_data_list", []) or []:
        rot = int(sd.get("rotation", 0) or 0)
    has_audio = any(s["codec_type"] == "audio" for s in j["streams"])
    return dict(w=v["width"], h=v["height"], fps=num / den, dur=float(j["format"]["duration"]), rot=rot, audio=has_audio)


def frames(path, fps=30, start=0.0, dur=None):
    """Yield RGB frames already fitted to 1080x1920 (scale to cover + crop, no distortion)."""
    vf = f"fps={fps},scale={W}:{H}:force_original_aspect_ratio=increase:flags=lanczos,crop={W}:{H}"
    cmd = ["ffmpeg", "-v", "error", "-ss", str(start), "-i", path]
    if dur: cmd += ["-t", str(dur)]
    cmd += ["-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    n = W * H * 3
    while True:
        b = p.stdout.read(n)
        if len(b) < n: break
        yield np.frombuffer(b, np.uint8).reshape(H, W, 3).copy()
    p.wait()


class Writer:
    """H.264 high quality, yuv420p, 30/60fps. Audio muxed from a source file at the end."""
    def __init__(self, out, fps=30, audio_src=None, audio_start=0.0, audio_dur=None):
        self.out, self.fps, self.audio_src, self.ast, self.adur = out, fps, audio_src, audio_start, audio_dur
        self.tmp = out + ".video.mp4"
        self.p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                                   "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "16",
                                   "-pix_fmt", "yuv420p", "-movflags", "+faststart", self.tmp], stdin=subprocess.PIPE)
    def write(self, rgb):
        self.p.stdin.write(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes())
    def close(self):
        self.p.stdin.close(); self.p.wait()
        if self.audio_src:
            cmd = ["ffmpeg", "-v", "error", "-y", "-i", self.tmp, "-ss", str(self.ast)]
            if self.adur: cmd += ["-t", str(self.adur)]
            cmd += ["-i", self.audio_src, "-map", "0:v", "-map", "1:a?", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                    "-shortest", "-movflags", "+faststart", self.out]
            subprocess.run(cmd, check=True); os.remove(self.tmp)
        else:
            os.replace(self.tmp, self.out)


class AlphaWriter:
    """Separate layer with transparency (ProRes 4444) – every addition lives on its own layer."""
    def __init__(self, out, fps=30):
        self.p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}",
                                   "-r", str(fps), "-i", "-", "-c:v", "prores_ks", "-profile:v", "4444",
                                   "-pix_fmt", "yuva444p10le", out], stdin=subprocess.PIPE)
    def write(self, rgba):
        self.p.stdin.write(np.ascontiguousarray(rgba, dtype=np.uint8).tobytes())
    def close(self):
        self.p.stdin.close(); self.p.wait()


# ---------- person segmentation & face ----------
class Segmenter:
    """Person mask (0..1) per frame with temporal smoothing, using MediaPipe selfie multiclass."""
    def __init__(self, fps=30):
        import mediapipe as mp
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision
        self.mp = mp
        opts = vision.ImageSegmenterOptions(
            base_options=mpt.BaseOptions(model_asset_path=os.path.join(MODELS, "selfie_multiclass.tflite")),
            running_mode=vision.RunningMode.VIDEO, output_confidence_masks=True)
        self.seg = vision.ImageSegmenter.create_from_options(opts)
        fopts = vision.FaceDetectorOptions(
            base_options=mpt.BaseOptions(model_asset_path=os.path.join(MODELS, "face_detector.tflite")),
            running_mode=vision.RunningMode.VIDEO, min_detection_confidence=0.5)
        self.face = vision.FaceDetector.create_from_options(fopts)
        self.t = 0; self.dt = int(1000 / fps); self.prev = None; self.prev_face = None

    def __call__(self, rgb):
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        r = self.seg.segment_for_video(img, self.t)
        bg = np.squeeze(r.confidence_masks[0].numpy_view()).astype(np.float32)
        m = (1.0 - bg).astype(np.float32)
        # solid person: threshold low, close gaps, keep the main body, fill holes, then feather the edge
        b = (m > 0.22).astype(np.uint8)
        b = cv2.morphologyEx(b, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(b, 8)
        if n > 1:
            keep = 1 + np.argsort(stats[1:, cv2.CC_STAT_AREA])[::-1][:2]
            keep = [k for k in keep if stats[k, cv2.CC_STAT_AREA] > 0.08 * stats[keep[0], cv2.CC_STAT_AREA]]
            b = np.isin(lab, keep).astype(np.uint8)
        ff = b.copy(); h_, w_ = b.shape; fm = np.zeros((h_ + 2, w_ + 2), np.uint8)
        cv2.floodFill(ff, fm, (0, 0), 1); b = b | (1 - ff)
        m = cv2.GaussianBlur(b.astype(np.float32), (0, 0), 2.2)
        m = np.maximum(m, 0) * np.clip((1.0 - bg) * 1.6, 0, 1) ** 0.25    # keep fine hair detail at the edge
        if self.prev is not None: m = 0.65 * m + 0.35 * self.prev   # temporal smoothing, no flicker
        self.prev = m
        fr = self.face.detect_for_video(img, self.t); self.t += self.dt
        box = None
        if fr.detections:
            b = fr.detections[0].bounding_box; box = [b.origin_x, b.origin_y, b.width, b.height]
            if self.prev_face: box = [0.7 * p + 0.3 * q for p, q in zip(self.prev_face, box)]
            self.prev_face = box
        else:
            box = self.prev_face
        return m, box


# ---------- finish (grade, grain, vignette) ----------
_vig = None
def finish(rgb, grain=0.035, vignette=0.28, warm=0.03, contrast=1.06):
    global _vig
    f = rgb.astype(np.float32) / 255.0
    f = np.clip((f - 0.5) * contrast + 0.5, 0, 1)
    f[..., 0] *= 1 + warm; f[..., 2] *= 1 - warm
    if _vig is None:
        y, x = np.mgrid[0:H, 0:W]; d = np.sqrt(((x - W / 2) / (W / 2)) ** 2 + ((y - H / 2) / (H / 2)) ** 2)
        _vig = (1 - vignette * np.clip(d - 0.35, 0, 1) ** 1.5)[..., None].astype(np.float32)
    f *= _vig
    if grain:
        f += np.random.normal(0, grain, (H // 2, W // 2, 1)).astype(np.float32).repeat(2, 0).repeat(2, 1)
    return (np.clip(f, 0, 1) * 255).astype(np.uint8)


# ---------- text layer helpers ----------
def text_rgba(text, fnt, fill=(255, 255, 255, 255), stroke=0, stroke_fill=(0, 0, 0, 255), shadow=None):
    """Render RTL text to a tight RGBA PIL image."""
    d = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
    l, t, r, b = d.textbbox((0, 0), text, font=fnt, stroke_width=stroke)
    pad = 40 + stroke
    im = Image.new("RGBA", (r - l + 2 * pad, b - t + 2 * pad), (0, 0, 0, 0))
    dd = ImageDraw.Draw(im)
    if shadow:
        sh = Image.new("RGBA", im.size, (0, 0, 0, 0))
        ImageDraw.Draw(sh).text((pad - l, pad - t + shadow[1]), text, font=fnt, fill=(0, 0, 0, shadow[0]))
        im = Image.alpha_composite(im, sh.filter(ImageFilter.GaussianBlur(shadow[2])))
        dd = ImageDraw.Draw(im)
    dd.text((pad - l, pad - t), text, font=fnt, fill=fill, stroke_width=stroke, stroke_fill=stroke_fill)
    return im


def over(base_rgb, layer_rgba, x, y, opacity=1.0):
    """Alpha-composite an RGBA numpy/PIL layer onto an RGB numpy frame at (x,y)."""
    L = np.asarray(layer_rgba, dtype=np.float32) if not isinstance(layer_rgba, np.ndarray) else layer_rgba.astype(np.float32)
    h, w = L.shape[:2]
    x0, y0 = max(0, x), max(0, y); x1, y1 = min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0: return base_rgb
    sub = L[y0 - y:y1 - y, x0 - x:x1 - x]
    a = sub[..., 3:4] / 255.0 * opacity
    base_rgb[y0:y1, x0:x1] = (base_rgb[y0:y1, x0:x1] * (1 - a) + sub[..., :3] * a).astype(np.uint8)
    return base_rgb


def motion_blur(layer_rgba: Image.Image, dx: float):
    """Directional blur for fast moves (dx in px)."""
    k = int(abs(dx))
    if k < 2: return layer_rgba
    a = np.asarray(layer_rgba).astype(np.float32)
    kern = np.zeros((1, k), np.float32); kern[0, :] = 1.0 / k
    return Image.fromarray(np.clip(cv2.filter2D(a, -1, kern), 0, 255).astype(np.uint8))


# ---------- contact sheet ----------
def contact_sheet(video, out, n=8, extra_times=()):
    """8 frames on one page (plus frames around given cut times) – checked before every delivery."""
    info = probe(video); d = info["dur"]
    ts = [d * (i + 0.5) / n for i in range(n)]
    for c in extra_times:
        ts += [max(0, c - 0.1), c + 0.1]
    ts = sorted(ts)
    tiles = []
    with tempfile.TemporaryDirectory() as td:
        for i, t in enumerate(ts):
            p = os.path.join(td, f"{i}.jpg")
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.3f}", "-i", video, "-frames:v", "1",
                            "-vf", "scale=270:-2", p], check=True)
            im = Image.open(p).convert("RGB"); ImageDraw.Draw(im).text((8, 8), f"{t:.2f}s", fill="#FFC93C",
                                                                        font=font("Heebo-700", 22)); tiles.append(im)
    cols = min(8, len(tiles)); rows = math.ceil(len(tiles) / cols)
    sheet = Image.new("RGB", (cols * 270, rows * tiles[0].height), "#111")
    for i, im in enumerate(tiles): sheet.paste(im, ((i % cols) * 270, (i // cols) * tiles[0].height))
    sheet.save(out); return out
