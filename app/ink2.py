"""New ink mask: keeps dark, colourless print; drops faded/coloured pictures and
black-and-white drawings."""
import cv2
import numpy as np


def flatten(gray):
    bg = cv2.medianBlur(cv2.resize(gray, None, fx=0.125, fy=0.125), 31)
    bg = cv2.resize(bg, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_LINEAR)
    return cv2.divide(gray, bg, scale=255)


def text_scale(ink):
    """Typical stroke-free size: median height of small components (~ letter size)."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink)
    ws = st[1:, cv2.CC_STAT_WIDTH]
    ws = ws[(ws > 3) & (ws < ink.shape[1] * 0.05)]
    return float(np.median(ws)) if len(ws) else 20.0


def text_block(region, colw):
    """True if a wide blob is really several narrow text columns side by side
    (e.g. small-print footnotes set close together): the ink profile across it
    has clear gaps between strips about one column wide. Pictures have no such gaps."""
    prof = (region > 0).sum(axis=0).astype(float)
    if prof.max() <= 0:
        return False
    prof = np.convolve(prof, np.ones(3) / 3, mode="same")
    on = prof > 0.12 * prof.max()
    strips, s0 = [], None
    for i, v in enumerate(list(on) + [False]):
        if v and s0 is None:
            s0 = i
        elif not v and s0 is not None:
            strips.append(i - s0); s0 = None
    good = [w for w in strips if 0.3 * colw <= w <= 1.4 * colw]
    return len(strips) >= 2 and len(good) >= 0.8 * len(strips)


def ink_mask2(bgr, debug=None):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    H0, W0 = gray.shape
    norm = flatten(gray)
    b = bgr.astype(np.int16)
    chroma = (b.max(2) - b.min(2)).astype(np.uint8)
    chroma = cv2.medianBlur(chroma, 5)

    # 1) hysteresis threshold: seeds must be really dark, edges may be lighter
    seed_thr = 110          # print is darker than this; picture outlines/faded art are lighter
    grow_thr = seed_thr + 45
    weak = ((norm < grow_thr) & (chroma < 45)).astype(np.uint8)
    strong = ((norm < seed_thr) & (chroma < 35)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(weak, connectivity=8)
    has_seed = np.zeros(n, bool)
    has_seed[np.unique(lab[strong > 0])] = True
    has_seed[0] = False
    ink = (has_seed[lab] * 255).astype(np.uint8)

    # 1b) coloured illustrations: their dark parts (hair, boots, outlines) are
    #     colourless too, so remove ink near strongly coloured areas
    cb = cv2.blur(chroma, (15, 15))
    colour = (cb > 60).astype(np.uint8)
    colour = cv2.morphologyEx(colour, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(colour)
    big = np.zeros(n, bool)
    big[1:] = st[1:, 4] > 15000
    colour = (big[lab] * 255).astype(np.uint8)
    colour = cv2.dilate(colour, np.ones((41, 41), np.uint8))
    ink[colour > 0] = 0
    cprint = ((chroma > 70) & (norm < 225)).astype(np.uint8)
    cprint[colour > 0] = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(cprint)
    ok = np.zeros(n, bool)
    for i in range(1, n):
        x, y, bw, bh, a = st[i]
        # digits/letters: thin strokes (fill 15-55 % of the box); decorative dashes are solid bars
        ok[i] = (15 <= a and bw < W0 * 0.03 and bh < H0 * 0.03 and 0.15 < a / (bw * bh) < 0.55
                 and min(bw, bh) > 0.25 * max(bw, bh))
    ink = cv2.bitwise_or(ink, (ok[lab] * 255).astype(np.uint8))

    # 2) drop specks and huge blobs (frames, page borders)
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink)
    H, W = ink.shape
    keep = np.zeros(n, bool)
    for i in range(1, n):
        a, bw, bh = st[i, 4], st[i, 2], st[i, 3]
        keep[i] = a >= 6 and bw < W * 0.06 and bh < H * 0.3
    ink = (keep[lab] * 255).astype(np.uint8)

    # 3) pictures (drawings, leftover picture outlines): smear vertically only;
    #    text columns become thin strips of ~ one letter width, pictures wide blobs
    s = text_scale(ink)
    sm = cv2.dilate(ink, np.ones((int(4 * s), 3), np.uint8))
    sm = cv2.morphologyEx(sm, cv2.MORPH_CLOSE, np.ones((3, max(3, int(0.3 * s))), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(sm)
    widths = st[1:, 2][st[1:, 3] > 6 * s]
    colw = float(np.median(widths)) if len(widths) else 3 * s
    pic = np.zeros(n, bool)
    for i in range(1, n):
        x, y, bw, bh, a = st[i]
        fill = (ink[y:y + bh, x:x + bw] > 0).mean()
        if (bw > 2.2 * colw or (bw > 1.5 * colw and fill > 0.35)) and not text_block(ink[y:y + bh, x:x + bw], colw):
            pic[i] = True
    picmask = (pic[lab] * 255).astype(np.uint8)
    ink[picmask > 0] = 0
    if debug is not None:
        debug.update(seed=seed_thr, scale=s, colw=colw, pics=int(pic.sum()))
    return ink, cv2.bitwise_or(picmask, colour)


def split_wide(ink, boxes):
    """Split boxes that contain two touching columns at the emptiest x."""
    if not boxes:
        return boxes
    # typical column width, from the strips that hold most of the ink
    inkamt = np.array([(ink[b[1]:b[3], b[0]:b[2]] > 0).sum() for b in boxes])
    ws = np.array([b[2] - b[0] for b in boxes])
    med = float(np.median(ws[inkamt >= np.median(inkamt)]))
    out = []
    # each box carries the column width expected for it: after a split, the remainder
    # is compared with the width of the piece just cut off (small-print blocks are narrower)
    stack = [(b, med) for b in boxes]
    while stack:
        (x0, y0, x1, y1), cw = stack.pop(0)
        w = x1 - x0
        if w > 1.6 * cw:
            prof = (ink[y0:y1, x0:x1] > 0).sum(axis=0).astype(float)
            prof = np.convolve(prof, np.ones(5) / 5, mode="same")
            lo, hi = int(0.6 * cw), min(w - int(0.4 * cw), int(1.4 * cw))
            if hi > lo:
                k = lo + int(np.argmin(prof[lo:hi]))   # boundary nearest one column width
                if prof[k] < 0.25 * prof.max():
                    local = min(cw, max(k, 0.6 * med))
                    stack.insert(0, ((x0 + k, y0, x1, y1), local))
                    stack.insert(0, ((x0, y0, x0 + k, y1), cw))
                    continue
        out.append((x0, y0, x1, y1))
    return out


def find_columns2(ink, colw=None):
    from cut_columns import runs
    h, w = ink.shape
    prof = (ink > 0).sum(axis=0).astype(float)
    prof = np.convolve(prof, np.ones(5) / 5, mode="same")
    cols = [c for c in runs(prof, thr=2, min_gap=max(4, w // 400)) if c[1] - c[0] >= 12]
    strips = [(x0, 0, x1, h) for x0, x1 in cols]
    strips = split_wide_w(ink, strips, colw) if colw else split_wide(ink, strips)
    boxes = []
    for x0, _, x1, _ in strips:
        strip = ink[:, x0:x1]
        width = x1 - x0
        vp = (strip > 0).sum(axis=1)
        segs = []
        for y0, y1 in runs(vp, thr=0, min_gap=int(width * 0.8)):
            seg = strip[y0:y1]
            fill = (seg > 0).mean()
            nc, _, cst, _ = cv2.connectedComponentsWithStats((seg > 0).astype(np.uint8))
            ncomp = nc - 1
            # dot leader ....: many tiny, similar specks at regular distance
            dots = (ncomp >= 6 and fill >= 0.01 and (y1 - y0) / ncomp < 2 * width
                    and (cst[1:, 4] < 0.08 * width * width).mean() > 0.7)
            segs.append([y0, y1, fill, (y1 - y0) >= width * 1.5 and (fill >= 0.05 or dots)])
        # short pieces (single words, punctuation) are kept only next to real text
        keep = []
        for i, s in enumerate(segs):
            if s[3]:
                keep.append(s); continue
            near = any(o[3] and min(abs(o[0] - s[1]), abs(s[0] - o[1])) < 1.6 * width
                       for o in segs if o is not s)
            if near and s[2] >= 0.01:
                keep.append(s)
        # join pieces of one column again (word gaps)
        merged = []
        for s in keep:
            if merged and s[0] - merged[-1][1] < 1.6 * width:
                merged[-1][1] = s[1]
            else:
                merged.append(list(s[:2]))
        for y0, y1 in merged:
            if y1 - y0 < width * 1.5:
                continue
            seg = strip[y0:y1]
            xs = np.where((seg > 0).any(axis=0))[0]
            boxes.append((x0 + int(xs[0]), y0, x0 + int(xs[-1]) + 1, y1))
    if boxes:
        med = colw or float(np.median([b[2] - b[0] for b in boxes]))
        # narrow side pieces (punctuation beside the stem) -> merge into the neighbour column
        wide = [list(b) for b in boxes if b[2] - b[0] >= 0.45 * med]
        for b in boxes:
            if b[2] - b[0] >= 0.45 * med:
                continue
            best = None
            for m in wide:
                vov = min(m[3], b[3]) - max(m[1], b[1])
                gap = max(m[0] - b[2], b[0] - m[2], 0)
                if vov > 0.5 * (b[3] - b[1]) and gap < 0.3 * med:
                    best = m; break
            if best:
                best[0], best[2] = min(best[0], b[0]), max(best[2], b[2])
        boxes = [tuple(b) for b in wide]
    boxes.sort(key=lambda b: (b[0], b[1]))
    return boxes


def find_columns3(ink):
    """Column segments by vertical smearing: works when pictures and text share
    the same x range (no page-wide projection)."""
    H, W = ink.shape
    s = text_scale(ink)
    # 1) estimate column width from tall smeared strips
    sm = cv2.dilate(ink, np.ones((int(3 * s) | 1, 1), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(sm)
    tall = st[1:][(st[1:, 3] > 4 * st[1:, 2]) & (st[1:, 2] > 4)]
    colw = float(np.median(tall[:, 2])) if len(tall) else 3 * s
    # 2) smear by ~1.5 column widths to bridge word gaps inside a column
    sm = cv2.dilate(ink, np.ones((int(1.5 * colw) | 1, 1), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(sm)
    boxes = []
    for i in range(1, n):
        x, y, bw, bh, _ = st[i]
        boxes.append((x, y, x + bw, y + bh))
    boxes = split_wide_w(ink, boxes, colw)
    # 3) tighten and filter
    out = []
    for x0, y0, x1, y1 in boxes:
        seg = ink[y0:y1, x0:x1] > 0
        if not seg.any():
            continue
        ys = np.where(seg.any(axis=1))[0]; xs = np.where(seg.any(axis=0))[0]
        x0, x1, y0, y1 = x0 + xs[0], x0 + xs[-1] + 1, y0 + ys[0], y0 + ys[-1] + 1
        w, h = x1 - x0, y1 - y0
        fill = (ink[y0:y1, x0:x1] > 0).mean()
        if w < 0.35 * colw or w > 1.9 * colw:   # rules/edges, picture blobs
            continue
        if h < 1.2 * w or fill < 0.05:           # specks, thin outlines
            continue
        out.append((int(x0), int(y0), int(x1), int(y1)))
    # 4) join pieces of one column split by a larger gap (e.g. punctuation)
    out.sort(key=lambda b: (b[0], b[1]))
    merged = []
    for b in sorted(out, key=lambda b: (b[1])):
        for m in merged:
            ov = min(m[2], b[2]) - max(m[0], b[0])
            if ov > 0.5 * min(m[2] - m[0], b[2] - b[0]) and 0 <= b[1] - m[3] < 1.6 * colw:
                m[:] = [min(m[0], b[0]), m[1], max(m[2], b[2]), max(m[3], b[3])]
                break
        else:
            merged.append(list(b))
    merged = [tuple(m) for m in merged if m[3] - m[1] >= 1.5 * colw]
    merged.sort(key=lambda b: ((b[0] + b[2]) / 2, b[1]))
    return merged


def split_wide_w(ink, boxes, colw):
    out, stack = [], list(boxes)
    while stack:
        x0, y0, x1, y1 = stack.pop(0)
        w = x1 - x0
        if w > 1.6 * colw:
            prof = (ink[y0:y1, x0:x1] > 0).sum(axis=0).astype(float)
            prof = np.convolve(prof, np.ones(5) / 5, mode="same")
            lo, hi = int(0.6 * colw), min(w - int(0.4 * colw), int(1.4 * colw))
            if hi > lo:
                k = lo + int(np.argmin(prof[lo:hi]))
                if prof[k] < 0.25 * prof.max():
                    stack.insert(0, (x0 + k, y0, x1, y1))
                    stack.insert(0, (x0, y0, x0 + k, y1))
                    continue
        out.append((x0, y0, x1, y1))
    return out


def clean_ink(ink, return_colw=False):
    """Remove scattered picture residue: after smearing each column vertically,
    text forms long strips; specks and outline pieces stay short."""
    s = text_scale(ink)
    sm = cv2.dilate(ink, np.ones((int(3 * s) | 1, 1), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(sm)
    tall = st[1:][(st[1:, 3] > 4 * st[1:, 2]) & (st[1:, 2] > 4)]
    colw = float(np.median(tall[:, 2])) if len(tall) else 3 * s
    sm = cv2.dilate(ink, np.ones((int(1.6 * colw) | 1, 1), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(sm)
    tall = np.zeros(n, bool)
    tall[1:] = st[1:, 3] >= 2.2 * colw
    tallmask = (tall[lab] * 255).astype(np.uint8)
    # short pieces survive when they sit right next to a tall text strip
    near = cv2.dilate(tallmask, np.ones((int(colw) | 1, int(0.6 * colw) | 1), np.uint8))
    hit = np.zeros(n, bool)
    hit[np.unique(lab[(near > 0) & (sm > 0)])] = True
    keep = tall | hit
    keep[0] = False
    out = cv2.bitwise_and(ink, (keep[lab] * 255).astype(np.uint8))
    return (out, colw) if return_colw else out
