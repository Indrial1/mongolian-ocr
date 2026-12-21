"""
Cut vertical Mongolian text columns out of page scans and turn each into a
horizontal line image (rotated 90 deg counter-clockwise) for OCR.

Columns are returned in reading order (left -> right). Coloured
illustrations are masked out. Inside a column, long white gaps split it into
separate segments (e.g. title / text / page number in a table of contents).

Usage:
  python cut_columns.py page1.png page2.png ... --out cut   [--debug]
Output per page:  cut/<page>_c001_s1.png  (+ <page>_debug.png with boxes)
"""
import argparse, json
from pathlib import Path

import cv2
import numpy as np


def imread_u(path, flags=cv2.IMREAD_COLOR):
    """cv2.imread that also works with non-ASCII paths on Windows."""
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, flags) if data.size else None


def imwrite_u(path, img, params=()):
    ok, buf = cv2.imencode(Path(str(path)).suffix or ".png", img, list(params))
    if ok:
        buf.tofile(str(path))
    return ok


def ink_mask_old(bgr):
    """Binary mask of dark print, robust to coloured/gradient paper; colour pictures removed."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    # flatten the paper: divide by a heavily blurred background
    bg = cv2.medianBlur(cv2.resize(gray, None, fx=0.125, fy=0.125), 31)
    bg = cv2.resize(bg, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_LINEAR)
    norm = cv2.divide(gray, bg, scale=255)
    _, ink = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink = cv2.bitwise_and(ink, (norm < 170).astype(np.uint8) * 255)

    # colourful areas = illustrations / decorations -> remove (grow a bit)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    colour = ((hsv[..., 1] > 70) & (hsv[..., 2] > 40)).astype(np.uint8) * 255
    colour = cv2.morphologyEx(colour, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(colour)
    pics = np.zeros_like(colour)
    H, W = colour.shape
    for i in range(1, n):
        a = st[i, cv2.CC_STAT_AREA]
        if a > 20000:                                # picture: blank its whole bounding box
            x, y, bw, bh = st[i, :4]
            g = 25
            pics[max(0, y - g):y + bh + g, max(0, x - g):x + bw + g] = 255
        elif a > 4000:                               # smaller colour blob
            pics[lab == i] = 255
    pics = cv2.dilate(pics, np.ones((31, 31), np.uint8))
    ink[pics > 0] = 0

    # drop specks and very large blobs (frames, leftover picture outlines)
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink)
    keep = np.zeros(n, bool)
    h, w = ink.shape
    for i in range(1, n):
        a, bw, bh = st[i, cv2.CC_STAT_AREA], st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT]
        keep[i] = a >= 6 and bw < w * 0.05 and bh < h * 0.3
    return (keep[lab] * 255).astype(np.uint8)


def runs(profile, thr, min_gap):
    """[start, end) runs where profile > thr, merging runs separated by < min_gap."""
    on = profile > thr
    out, s = [], None
    for i, v in enumerate(on):
        if v and s is None:
            s = i
        elif not v and s is not None:
            out.append([s, i]); s = None
    if s is not None:
        out.append([s, len(on)])
    merged = []
    for r in out:
        if merged and r[0] - merged[-1][1] < min_gap:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    return merged


def find_columns_old(ink):
    h, w = ink.shape
    prof = (ink > 0).sum(axis=0).astype(float)
    prof = np.convolve(prof, np.ones(5) / 5, mode="same")
    cols = runs(prof, thr=2, min_gap=max(4, w // 400))
    cols = [c for c in cols if c[1] - c[0] >= 12]
    boxes = []
    for x0, x1 in cols:
        strip = ink[:, x0:x1]
        vp = (strip > 0).sum(axis=1)
        width = x1 - x0
        for y0, y1 in runs(vp, thr=0, min_gap=int(width * 1.6)):
            if y1 - y0 < width * 1.5:      # page numbers, specks, picture leftovers
                continue
            boxes.append((x0, y0, x1, y1))
    return boxes


def ink_mask(bgr):
    """v2: hysteresis threshold on dark colourless print; faded backgrounds,
    colour illustrations and drawings removed (see ink2.py)."""
    from ink2 import ink_mask2
    return ink_mask2(bgr)[0]


def find_columns(ink):
    from ink2 import find_columns2
    return find_columns2(ink)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pages", nargs="+")
    ap.add_argument("--out", default="cut")
    ap.add_argument("--debug", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for p in a.pages:
        bgr = imread_u(p)
        ink = ink_mask(bgr)
        boxes = find_columns(ink)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        stem = Path(p).stem
        dbg = bgr.copy()
        seg_no = {}
        layout = {"image": str(Path(p).resolve()), "width": bgr.shape[1], "height": bgr.shape[0], "columns": []}
        for k, (x0, y0, x1, y1) in enumerate(boxes):
            m = 8
            crop = gray[max(0, y0 - m):y1 + m, max(0, x0 - m):x1 + m]
            line = cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)   # top of column -> left
            ci = seg_no.setdefault(x0, len(seg_no) + 1)
            si = sum(1 for b in boxes[:k] if b[0] == x0) + 1
            name = f"{stem}_c{ci:03d}_s{si}.png"
            imwrite_u(out / name, line)
            layout["columns"].append({"file": name, "box": [int(x0), int(y0), int(x1), int(y1)], "text": ""})
            cv2.rectangle(dbg, (x0, y0), (x1, y1), (0, 0, 255), 3)
        (out / f"{stem}_layout.json").write_text(json.dumps(layout, ensure_ascii=False, indent=1), encoding="utf-8")
        if a.debug:
            imwrite_u(out / f"{stem}_debug.png", cv2.resize(dbg, None, fx=0.35, fy=0.35))
        print(f"{p}: {len(seg_no)} columns, {len(boxes)} segments")


if __name__ == "__main__":
    main()
