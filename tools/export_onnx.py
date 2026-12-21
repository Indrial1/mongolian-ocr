"""
Convert a trained Kraken model (.safetensors) to ONNX for the Windows version.
Run inside Ubuntu with the kraken environment:

  source ~/kraken-env/bin/activate
  pip install onnx onnxruntime
  python export_onnx.py MODEL.safetensors OUT.onnx

Writes OUT.onnx and OUT.codec.json, then checks that ONNX and PyTorch give the
same output for a few test widths.
"""
import json, sys
from pathlib import Path

import numpy as np
import torch
from kraken.models import load_models

src, out = Path(sys.argv[1]), Path(sys.argv[2])
model = [m for m in load_models(src) if 'recognition' in getattr(m, 'model_type', ['recognition'])][0]
model.eval()
batch, channels, height, width = model.input
print('input spec', model.input, ' classes', len(model.codec.l2c))


class Wrap(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        o, _ = self.m.nn(x, None)
        return o


net = Wrap(model).eval()
dummy = torch.rand(1, 1, height, 400)
torch.onnx.export(net, dummy, str(out), input_names=['image'], output_names=['logits'],
                  dynamic_axes={'image': {3: 'width'}, 'logits': {3: 'frames'}},
                  opset_version=17, dynamo=False)

l2c = [[list(k), v] for k, v in model.codec.l2c.items()]
meta = {'height': height, 'pad': 16, 'l2c': l2c, 'source': src.name}
out.with_suffix('.codec.json').write_text(json.dumps(meta, ensure_ascii=False), encoding='utf-8')

import onnxruntime as ort
sess = ort.InferenceSession(str(out), providers=['CPUExecutionProvider'])
worst = 0.0
for w in (64, 333, 1200, 2900):
    x = torch.rand(1, 1, height, w)
    with torch.no_grad():
        ref = net(x).numpy()
    got = sess.run(None, {'image': x.numpy()})[0]
    d = float(np.abs(ref - got).max())
    worst = max(worst, d)
    print(f'width {w:5d}: shape {got.shape}, max difference torch/onnx {d:.2e}')
print('OK' if worst < 1e-3 else 'WARNING: outputs differ', '->', out, out.with_suffix('.codec.json'))
