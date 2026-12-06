"""behind-text – a giant word behind the speaker; the speaker's head/body covers part of it.

usage: python3 effects/behind_text.py IN.mp4 OUT.mp4 --text "זהבי" [--font Rubik-900] [--color #FFC93C]
       [--start 0] [--dur 0] [--y auto] [--layers]
"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import numpy as np
from PIL import Image
import kk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp"); ap.add_argument("out")
    ap.add_argument("--text", required=True)
    ap.add_argument("--font", default="Rubik-900")
    ap.add_argument("--color", default=kk.BRAND)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--dur", type=float, default=0.0, help="0 = whole clip")
    ap.add_argument("--y", default="auto", help="vertical centre of the word, px, or auto (behind the head)")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--layers", action="store_true", help="also write the word as a separate alpha layer (.mov)")
    a = ap.parse_args()

    info = kk.probe(a.inp)
    dur = a.dur or (info["dur"] - a.start)
    rgb_col = kk.hex2rgb(a.color)

    # size the word to ~94% of the width (giant), max 520px tall
    size = 520
    while True:
        word = kk.text_rgba(a.text, kk.font(a.font, size), fill=rgb_col + (255,))
        if word.width <= kk.W * 0.98 or size < 120: break
        size = int(size * 0.94)

    seg = kk.Segmenter(a.fps)
    wr = kk.Writer(a.out, a.fps, a.inp if info["audio"] else None, a.start, dur)
    lw = kk.AlphaWriter(os.path.splitext(a.out)[0] + "_layer-text.mov", a.fps) if a.layers else None
    yc = None
    for i, fr in enumerate(kk.frames(a.inp, a.fps, a.start, dur)):
        t = i / a.fps
        mask, face = seg(fr)
        if yc is None:
            if a.y != "auto": yc = int(a.y)
            elif face: yc = int(face[1] + face[3] * 0.15)          # crosses the top of the head
            else: yc = int(kk.H * 0.30)
            yc = int(kk.clamp(yc, kk.SAFE["top"] + word.height // 2 - 60, kk.H * 0.55))
        # entry: scale 1.25 -> 1 with expo, fade in, slow drift for life
        p = kk.ease_out_expo(t / 0.7)
        sc = 1.25 - 0.25 * p
        drift = -10 * kk.ease_in_out_cubic(t / max(dur, 1))
        w2 = word.resize((max(1, int(word.width * sc)), max(1, int(word.height * sc))), Image.LANCZOS)
        w2 = kk.motion_blur(w2, (1 - p) * 30)
        x = (kk.W - w2.width) // 2; y = int(yc - w2.height / 2 + drift)

        bg = fr.copy()
        layer = np.zeros((kk.H, kk.W, 4), np.uint8)
        kk.over(bg, w2, x, y, opacity=kk.clamp(t / 0.25))
        # person on top of the word (soft edge)
        m = mask[..., None]
        comp = (fr * m + bg * (1 - m)).astype(np.uint8)
        comp = kk.finish(comp)
        wr.write(comp)
        if lw:
            Lp = Image.new("RGBA", (kk.W, kk.H)); Lp.alpha_composite(w2, (max(0, x), max(0, y)) if x >= 0 and y >= 0 else (0, 0))
            lw.write(np.asarray(Lp))
    wr.close()
    if lw: lw.close()
    kk.contact_sheet(a.out, os.path.splitext(a.out)[0] + "_sheet.jpg")
    print("done", a.out)


if __name__ == "__main__":
    main()
