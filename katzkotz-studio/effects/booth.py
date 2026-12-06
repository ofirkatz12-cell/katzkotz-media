"""booth – "עמדת השידור": the speaker cut out inside a rounded box, a real stadium behind him,
labels "עמדת השידור" and "ישיר מ<אצטדיון>" chosen automatically from the home team.

usage: python3 effects/booth.py ME.mp4 OUT.mp4 --home "מכבי תל אביב" [--base CLIP.mp4] [--corner left|right]
       [--start 0] [--dur 0] [--size 430] [--layers]
 --base : the main video (goal / match). If omitted, the stadium itself fills the screen behind the booth.
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFilter
import kk

ST = os.path.join(kk.ROOT, "assets", "stadiums")


def rounded_mask(w, h, r):
    m = Image.new("L", (w, h), 0); ImageDraw.Draw(m).rounded_rectangle((0, 0, w - 1, h - 1), r, fill=255); return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("me"); ap.add_argument("out")
    ap.add_argument("--home", required=True, help="home team name in Hebrew, e.g. מכבי תל אביב")
    ap.add_argument("--base", default=None)
    ap.add_argument("--corner", default="left")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--dur", type=float, default=0.0)
    ap.add_argument("--size", type=int, default=430, help="booth width px")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--layers", action="store_true")
    a = ap.parse_args()

    cfg = json.load(open(os.path.join(ST, "stadiums.json"), encoding="utf-8"))
    key = cfg["teams"].get(a.home)
    if not key: sys.exit(f"unknown team: {a.home}")
    name = cfg["names"][key]
    img_path = os.path.join(ST, key + ".jpg")
    if not os.path.exists(img_path):
        sys.exit(f"missing stadium photo for {name} ({key}.jpg) – add it to assets/stadiums first")
    stadium = Image.open(img_path).convert("RGB")

    info = kk.probe(a.me)
    dur = a.dur or (info["dur"] - a.start)
    BW = a.size; BH = int(BW * 1.18); R = 34
    bx = kk.SAFE["left"] if a.corner == "left" else kk.W - kk.SAFE["right"] - BW
    by = kk.H - kk.SAFE["bottom"] - BH - 40

    # booth background = the stadium, cropped to the box, gently blurred so the speaker pops
    s = stadium.copy(); sc = max(BW / s.width, BH / s.height) * 1.15
    s = s.resize((int(s.width * sc), int(s.height * sc)), Image.LANCZOS)
    s = s.crop(((s.width - BW) // 2, (s.height - BH) // 2, (s.width - BW) // 2 + BW, (s.height - BH) // 2 + BH))
    booth_bg = np.asarray(s.filter(ImageFilter.GaussianBlur(2.2))).astype(np.float32) * 0.82
    rmask = np.asarray(rounded_mask(BW, BH, R)).astype(np.float32)[..., None] / 255.0

    # full-screen background when there is no base clip: the stadium, darker, slow push-in
    if not a.base:
        f = stadium.copy(); sc2 = max(kk.W / f.width, kk.H / f.height)
        f = f.resize((int(f.width * sc2 * 1.12), int(f.height * sc2 * 1.12)), Image.LANCZOS)
        full_bg = f
    base_iter = kk.frames(a.base, a.fps, 0, dur) if a.base else None

    # labels
    lab2_text = "ישיר מ" + name

    seg = kk.Segmenter(a.fps)
    wr = kk.Writer(a.out, a.fps, a.me if info["audio"] else None, a.start, dur)
    lw = kk.AlphaWriter(os.path.splitext(a.out)[0] + "_layer-booth.mov", a.fps) if a.layers else None
    crop = None
    for i, me in enumerate(kk.frames(a.me, a.fps, a.start, dur)):
        t = i / a.fps
        mask, face = seg(me)
        # head-and-shoulders crop around the face, same aspect as the booth
        if face:
            fx, fy, fw, fh = face; ch = fh * 3.3; cw = ch * BW / BH
            cx, cy = fx + fw / 2, fy + fh * 1.15
            want = [cx - cw / 2, cy - ch * 0.42, cw, ch]
            crop = want if crop is None else [0.85 * p + 0.15 * q for p, q in zip(crop, want)]
        if crop is None: crop = [0, kk.H * 0.15, kk.W, kk.W * BH / BW]
        x0, y0, cw, ch = [int(v) for v in crop]
        x0 = int(kk.clamp(x0, 0, kk.W - cw)); y0 = int(kk.clamp(y0, 0, kk.H - ch))
        me_c = cv2.resize(me[y0:y0 + ch, x0:x0 + cw], (BW, BH), interpolation=cv2.INTER_AREA).astype(np.float32)
        m_c = cv2.resize(mask[y0:y0 + ch, x0:x0 + cw], (BW, BH))[..., None]
        box = me_c * m_c + booth_bg * (1 - m_c)

        # background frame
        if base_iter:
            try: frame = next(base_iter)
            except StopIteration: frame = np.zeros((kk.H, kk.W, 3), np.uint8)
        else:
            z = 1.0 + 0.04 * (t / max(dur, 1))
            fb = full_bg.resize((int(full_bg.width / 1.12 * z * 1.12), int(full_bg.height / 1.12 * z * 1.12)))
            ox, oy = (fb.width - kk.W) // 2, (fb.height - kk.H) // 2
            frame = (np.asarray(fb.crop((ox, oy, ox + kk.W, oy + kk.H))).astype(np.float32) * 0.55).astype(np.uint8)
            frame = cv2.GaussianBlur(frame, (0, 0), 6)

        # booth layer (rgba) with border + shadow, entry animation
        p = kk.ease_out_back(t / 0.6)
        L = Image.new("RGBA", (kk.W, kk.H), (0, 0, 0, 0))
        sh = Image.new("RGBA", (BW + 80, BH + 80), (0, 0, 0, 0))
        ImageDraw.Draw(sh).rounded_rectangle((40, 50, 40 + BW, 50 + BH), R, fill=(0, 0, 0, 150))
        L.alpha_composite(sh.filter(ImageFilter.GaussianBlur(18)), (bx - 40, by - 40))
        bi = Image.fromarray(np.clip(box, 0, 255).astype(np.uint8)).convert("RGBA")
        bi.putalpha(Image.fromarray((rmask[..., 0] * 255).astype(np.uint8)))
        ImageDraw.Draw(bi).rounded_rectangle((1, 1, BW - 2, BH - 2), R, outline=kk.hex2rgb(kk.BRAND) + (255,), width=4)
        L.alpha_composite(bi, (bx, by))
        # labels: bar with yellow side stripe above the box, live line inside the box bottom
        f1 = kk.font("Heebo-800", 34); tw = int(ImageDraw.Draw(L).textlength("עמדת השידור", font=f1))
        bar = Image.new("RGBA", (tw + 44, 58), (12, 12, 14, 235)); bd = ImageDraw.Draw(bar)
        bd.rectangle((bar.width - 8, 0, bar.width, bar.height), fill=kk.hex2rgb(kk.BRAND) + (255,))
        bd.text((bar.width - 22, 29), "עמדת השידור", font=f1, fill=(255, 255, 255, 255), anchor="rm")
        L.alpha_composite(bar, (bx + BW - bar.width, by - bar.height - 12))
        grad = Image.new("RGBA", (BW, 110), (0, 0, 0, 0)); gd = ImageDraw.Draw(grad)
        for k in range(110): gd.line([(0, k), (BW, k)], fill=(0, 0, 0, int(190 * k / 110)))
        L.alpha_composite(grad, (bx, by + BH - 110))
        f2 = kk.font("Heebo-700", 30); ly = by + BH - 34
        ImageDraw.Draw(L).text((bx + BW - 46, ly), lab2_text, font=f2, fill=(255, 255, 255, 240), anchor="rm")
        live_y = ly - 8
        dot_a = int(160 + 95 * (0.5 + 0.5 * np.sin(t * 5)))
        ImageDraw.Draw(L).ellipse((bx + BW - 26, live_y + 2, bx + BW - 12, live_y + 16), fill=(255, 59, 59, dot_a))

        La = np.asarray(L).copy()
        if p < 1:  # scale-in around the booth centre
            s_ = 0.85 + 0.15 * p
            M = cv2.getRotationMatrix2D((bx + BW / 2, by + BH / 2), 0, s_)
            La = cv2.warpAffine(La, M, (kk.W, kk.H), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
            La[..., 3] = (La[..., 3] * kk.clamp(t / 0.3)).astype(np.uint8)
        comp = kk.over(frame.copy(), La, 0, 0)
        wr.write(kk.finish(comp, grain=0.018))
        if lw: lw.write(La)
    wr.close()
    if lw: lw.close()
    kk.contact_sheet(a.out, os.path.splitext(a.out)[0] + "_sheet.jpg")
    print("done", a.out)


if __name__ == "__main__":
    main()
