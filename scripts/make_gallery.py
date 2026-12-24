#!/usr/bin/env python3
"""
Rescue Pulse - Build the documentation gallery.

The README photos are phone snapshots at wildly different aspect ratios
(0.95 to 3.0), so in a row they sit ragged and each one carries 1.4-2.5 MB of
pixels to display at 300 px. This crops every source to one of two card sizes,
resizes it to the size it is actually displayed at, and adds a title bar that
matches the diagrams:

    SMALL  260 px wide, square photo    close-ups of the ST7735S panel
    WIDE   400 px wide, 4:3 photo       bench photos, desktop capture, charts

Every card of a kind has identical dimensions, so three SMALL or two WIDE cards
sit in one row of a GitHub README, and they stack one per row on a phone.

    python3 scripts/make_gallery.py           # rebuild assets/gallery/
    python3 scripts/make_gallery.py --check   # report only, write nothing

Source photos are never modified. Re-run after replacing any source image.
"""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
OUT = ASSETS / "gallery"

# Palette, matching the README diagrams.
SURFACE = "#1f242c"
FG = "#e8eaee"
ACCENT = "#c62828"

FONT = "DejaVu-Sans-Bold"

# Card width in README pixels, and photo ratio (w/h).
SMALL = (260, 1 / 1)
WIDE = (400, 4 / 3)

# Each entry: source, output stem, card size, (x, y) crop bias, title.
# The bias picks which part survives the crop: 0 = left/top, 0.5 = centre,
# 1 = right/bottom. An optional last field crops to a pixel box (x, y, w, h)
# first. A bias of None keeps the whole image and pads it with white instead.
# Photos are rendered at 2x the display width for retina screens.
CARDS = [
    # --- the ST7735S panel ---
    ("Siren-Left.jpg", "doa-left", SMALL, (0.5, 0.5), "Siren on the left"),
    ("Centre-Siren.jpg", "doa-centre", SMALL, (0.5, 0.5), "Siren in front"),
    ("Siren-Right.jpg", "doa-right", SMALL, (0.5, 1.0), "Siren on the right"),
    ("RescuePulse-Display-Boot.jpg", "display-boot", SMALL, (0.5, 0.5),
     "Boot screen"),
    ("Traffic_Demo.jpg", "traffic-demo", SMALL, (0.5, 0.5), "Traffic noise"),
    # --- bench verification, the 3x3 GPIO lamp array ---
    ("traffic_init.jpg", "bench-normal", WIDE, (0.5, 0.45), "No siren: normal cycle"),
    ("Left_detection.jpg", "bench-left", WIDE, (0.5, 0.45), "Siren on the left"),
    ("Center_detection.jpg", "bench-centre", WIDE, (0.5, 0.45), "Siren in front"),
    ("Right_detect.jpg", "bench-right", WIDE, (0.5, 0.45), "Siren on the right"),
    # --- model ---
    ("Train-RescuePulse.png", "model-summary", WIDE, (0.0, 0.0), "Model summary"),
    ("../models/confusion_matrix.png", "confusion-matrix", WIDE, None,
     "Confusion matrix"),
    ("../models/training_curves.png", "training-accuracy", WIDE, (0.5, 0.5),
     "Accuracy per epoch", (113, 0, 800, 600)),
    ("../models/training_curves.png", "training-loss", WIDE, (0.5, 0.5),
     "Loss per epoch", (873, 0, 800, 600)),
]

PAD = 20                                      # title inset, at 2x
TITLE_PT = 26                                 # 13 px at README size, every card
BAR = 60                                      # title bar height, at 2x
RULE = 4


def have_magick():
    return subprocess.run(["which", "magick"], capture_output=True).returncode == 0


def build(src, stem, size, bias, title, box=None, check=False):
    width, ratio = size
    sp = (ASSETS / src).resolve()
    if not sp.exists():
        return f"MISSING SOURCE  {src}", None
    iw, ih = (int(x) for x in
              subprocess.run(["identify", "-format", "%w %h", str(sp)],
                             capture_output=True, text=True).stdout.split())
    target_w = width * 2
    target_h = int(round(target_w / ratio))
    bx, by, bw, bh = box or (0, 0, iw, ih)

    if bias is None:                          # keep it whole, pad with white
        fit = ["-crop", f"{bw}x{bh}+{bx}+{by}", "+repage",
               "-resize", f"{target_w}x{target_h}",
               "-background", "white", "-gravity", "center",
               "-extent", f"{target_w}x{target_h}"]
    else:
        if bw / bh > ratio:                   # too wide -> trim the sides
            cw, ch = int(round(bh * ratio)), bh
        else:                                 # too tall -> trim top/bottom
            cw, ch = bw, int(round(bw / ratio))
        cx = bx + int(round((bw - cw) * bias[0]))
        cy = by + int(round((bh - ch) * bias[1]))
        fit = ["-crop", f"{cw}x{ch}+{cx}+{cy}", "+repage",
               "-resize", f"{target_w}x{target_h}!"]

    card_h = target_h + BAR
    # In --check mode the card is rendered to a scratch file so the reported
    # dimensions and byte size are real, then discarded without touching OUT.
    tmp_dir = None
    if check:
        tmp_dir = tempfile.TemporaryDirectory()
        dst = Path(tmp_dir.name) / f"{stem}.jpg"
    else:
        dst = OUT / f"{stem}.jpg"

    cmd = [
        "magick", str(sp), *fit,
        # `-extent` grows the canvas downward in SURFACE, so the bar is painted
        # by the background and never covers the photo.
        "-background", SURFACE, "-gravity", "north",
        "-extent", f"{target_w}x{card_h}",
        "-fill", ACCENT, "-stroke", "none",
        "-draw", f"rectangle 0,{target_h} {target_w},{target_h + RULE - 1}",
        "-gravity", "southwest",
        "-font", FONT, "-pointsize", str(TITLE_PT), "-fill", FG,
        "-annotate", f"+{PAD}+{(BAR - RULE - TITLE_PT) // 2}", title,
        "-quality", "88", "-interlace", "Plane", "-strip",
        str(dst),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        if tmp_dir:
            tmp_dir.cleanup()
        return f"FAILED  {src}: {r.stderr.strip().splitlines()[-1][:90]}", None
    kb = dst.stat().st_size / 1024
    src_kb = sp.stat().st_size / 1024
    if tmp_dir:
        tmp_dir.cleanup()
    return (f"  {stem:18} {iw}x{ih} -> {target_w}x{card_h}  "
            f"{src_kb:7.0f} KB -> {kb:5.0f} KB"), kb


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="report only, write nothing")
    a = ap.parse_args()

    if not have_magick():
        print("  ImageMagick 'magick' not found - cannot build the gallery")
        return 1

    if not a.check:
        OUT.mkdir(parents=True, exist_ok=True)
    print("Rescue Pulse - gallery")
    print("=" * 74)
    total = 0.0
    for src, stem, *card in CARDS:
        if a.check and not (OUT / f"{stem}.jpg").exists():
            print(f"  MISSING OUTPUT  {stem}.jpg")
            continue
        line, kb = build(src, stem, *card, check=a.check)
        print(line)
        if kb:
            total += kb
    print("=" * 74)
    print(f"  {len(CARDS)} cards, {total / 1024:.1f} MB total in assets/gallery/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
