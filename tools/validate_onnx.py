"""
Compare the Windows engine (ocr_engine.py + ONNX) with Kraken on real column images.

  python validate_onnx.py MODEL.safetensors MODEL.onnx  [line images or folders ...]

Without image arguments it takes the cut columns of your last OCR jobs
(~/mongol/ocr_jobs/*/out/work/*_l*.png).
"""
import sys, glob, random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from kraken.models import load_models
from kraken.lib.dataset import ImageInputTransforms
from kraken.lib.ctc_decoder import greedy_decoder

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'app'))
from ocr_engine import Recognizer, preprocess

st, onnx_path = sys.argv[1], sys.argv[2]
files = []
for a in sys.argv[3:] or [str(Path.home() / 'mongol/ocr_jobs/*/out/work/*_l*.png')]:
    files += sorted(glob.glob(a + '/*.png')) if Path(a).is_dir() else sorted(glob.glob(a))
random.seed(0)
files = random.sample(files, min(150, len(files)))
print(len(files), 'line images')

model = [m for m in load_models(st)][0].eval()
b, c, h, w = model.input
ts = ImageInputTransforms(b, h, w, c, (16, 0), True)
rec = Recognizer(onnx_path)

same_in = same_txt = shown = 0
for f in files:
    im = Image.open(f)
    x_k = ts(im).unsqueeze(0)
    x_e = preprocess(im)
    if x_e is not None and x_e.shape == tuple(x_k.shape) and np.abs(x_e - x_k.numpy()).max() < 1e-5:
        same_in += 1
    with torch.no_grad():
        o, _ = model.nn(x_k, None)
    probs = o.squeeze(2).softmax(1)
    t_k = ''.join(ch for ch, *_ in model.codec.decode(greedy_decoder(probs)[0]))
    t_e = rec.recognize(im)
    if t_k == t_e:
        same_txt += 1
    elif shown < 10:
        shown += 1
        print('DIFF', Path(f).name, '\n  kraken:', t_k, '\n  onnx:  ', t_e)
print(f'identical input tensors: {same_in}/{len(files)}   identical text: {same_txt}/{len(files)}')
