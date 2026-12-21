"""
Kraken-free recognition engine: runs an exported model (ONNX) with onnxruntime.

Reproduces exactly what `kraken ocr --no-segmentation` does for one line image:
  grayscale -> centre-line dewarp + scale to 120 px (kraken.lib.lineest)
  -> pad 16 px white left/right -> 0..1 -> invert (max - x) -> network
  -> greedy CTC decoding -> characters via the model's codec.

The dewarping code below is taken from kraken (kraken/lib/lineest.py,
Copyright Benjamin Kiessling, Apache License 2.0).

A model consists of two files:  <name>.onnx  and  <name>.codec.json
"""
import json
import warnings
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import affine_transform, gaussian_filter, uniform_filter


# ------------------------------------------------------------------ kraken.lib.lineest (Apache 2.0)
def _scale_to_h(img, target_height, order=1, dtype=np.dtype('f'), cval=0):
    h, w = img.shape
    scale = target_height * 1.0 / h
    target_width = int(scale * w)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        output = affine_transform(1.0 * img, np.ones(2) / scale, order=order,
                                  output_shape=(target_height, target_width),
                                  mode='constant', cval=cval)
    return np.array(output, dtype=dtype)


class _CenterNormalizer:
    def __init__(self, target_height=48, params=(4, 1.0, 0.3)):
        self.target_height = target_height
        self.range, self.smoothness, self.extra = params

    def measure(self, line):
        h, w = line.shape
        smoothed = gaussian_filter(line, (h * 0.5, h * self.smoothness), mode='constant')
        smoothed += 0.001 * uniform_filter(smoothed, (h * 0.5, w), mode='constant')
        self.shape = (h, w)
        a = np.argmax(smoothed, axis=0)
        a = gaussian_filter(a, h * self.extra)
        self.center = np.array(a, 'i')
        deltas = np.abs(np.arange(h)[:, np.newaxis] - self.center[np.newaxis, :])
        self.mad = np.mean(deltas[line != 0])
        self.r = int(1 + self.range * self.mad)

    def dewarp(self, img, cval=0, dtype=np.dtype('f')):
        h, w = img.shape
        padded = np.vstack([cval * np.ones((h, w)), img, cval * np.ones((h, w))])
        center = self.center + h
        dewarped = [padded[center[i] - self.r:center[i] + self.r, i] for i in range(w)]
        return np.array(dewarped, dtype=dtype).T

    def normalize(self, img, order=1, dtype=np.dtype('f'), cval=0):
        dewarped = self.dewarp(img, cval=cval, dtype=dtype)
        if dewarped.shape[0] == 0:
            dewarped = img
        return _scale_to_h(dewarped, self.target_height, order=order, dtype=dtype, cval=cval)


def _dewarp(normalizer, im):
    line = np.array(im)
    temp = np.amax(line) - line
    temp = temp * 1.0 / np.amax(temp)
    normalizer.measure(temp)
    line = normalizer.normalize(line, cval=np.amax(line))
    return Image.frombytes('F', (line.shape[1], line.shape[0]), line.astype(np.float32).tobytes())
# ------------------------------------------------------------------


def preprocess(im, height=120, pad=16):
    """PIL image of one line -> float32 array (1, 1, height, W), or None if blank."""
    im = im.convert('L')                                   # torchvision Grayscale
    im = _dewarp(_CenterNormalizer(height), im).convert('L')
    a = np.asarray(im, dtype=np.uint8)
    a = np.pad(a, ((0, 0), (pad, pad)), constant_values=255)
    x = a.astype(np.float32) / 255.0
    x = x.max() - x                                        # kraken: tensor_invert
    if x.max() == x.min():
        return None
    return x[None, None]


class Recognizer:
    def __init__(self, onnx_path, threads=0):
        import onnxruntime as ort
        onnx_path = Path(onnx_path)
        meta = json.loads(onnx_path.with_suffix('.codec.json').read_text(encoding='utf-8'))
        self.height = meta.get('height', 120)
        self.pad = meta.get('pad', 16)
        # label sequence -> string (kraken codec l2c); single labels are the normal case
        self.single = {}
        self.multi = []
        for labels, s in meta['l2c']:
            if len(labels) == 1:
                self.single[labels[0]] = s
            else:
                self.multi.append((tuple(labels), s))
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        providers = [p for p in ('CUDAExecutionProvider', 'CPUExecutionProvider')
                     if p in ort.get_available_providers()]
        self.sess = ort.InferenceSession(str(onnx_path), opts, providers=providers)
        self.inp = self.sess.get_inputs()[0].name

    def _decode(self, logits):
        # logits: (C, W) -> greedy CTC: best class per frame, merge repeats, drop blank (0)
        best = logits.argmax(axis=0)
        labels, prev = [], -1
        for b in best.tolist():
            if b != prev and b != 0:
                labels.append(b)
            prev = b
        out, i = [], 0
        while i < len(labels):
            if labels[i] in self.single:
                out.append(self.single[labels[i]]); i += 1
                continue
            for code, s in self.multi:
                if tuple(labels[i:i + len(code)]) == code:
                    out.append(s); i += len(code)
                    break
            else:
                i += 1
        return ''.join(out)

    def recognize(self, im):
        """PIL image (one horizontal line) -> text"""
        x = preprocess(im, self.height, self.pad)
        if x is None:
            return ''
        logits = self.sess.run(None, {self.inp: x})[0]     # (1, C, 1, W)
        return self._decode(logits[0, :, 0, :])
