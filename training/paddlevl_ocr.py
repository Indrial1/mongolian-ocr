"""
Run PaddleOCR-VL-1.8 (Apache-2.0, Hugging Face PaddlePaddle/PaddleOCR-VL-1.8) on our test lines.
Writes {image path: text} to a JSON file; compare_paddlevl.py scores it against our model.
Runs in its own venv (~/paddlevl-env) because it needs a newer transformers than Kraken.

  python paddlevl_ocr.py --list ~/mongol/v3/val_v3_clean.txt --n 200 --out paddlevl_out.json
"""
import argparse, json, random, time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

THEIR_OK = set(chr(c) for c in list(range(0x1800, 0x180F)) + list(range(0x1810, 0x181A))
               + list(range(0x1820, 0x1879)) + list(range(0x1880, 0x18AB)) + [0x202F, 0x20])
MODEL = "PaddlePaddle/PaddleOCR-VL-1.8"


def lines(list_path, n):
    ok = []
    for p in [Path(x) for x in open(list_path).read().split()]:
        t = Path(str(p)[:-4] + '.gt.txt').read_text(encoding='utf-8').strip()
        if t and set(t) <= THEIR_OK:
            ok.append((p, t))
    random.Random(7).shuffle(ok)          # same lines as eval_spell / compare_image2bichig
    return ok[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--list', required=True)
    ap.add_argument('--n', type=int, default=200)
    ap.add_argument('--out', default='paddlevl_out.json')
    a = ap.parse_args()
    proc = AutoProcessor.from_pretrained(MODEL, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, trust_remote_code=True).to('cuda').eval()

    def ocr(img):
        msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": "OCR:"}]}]
        inp = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                       return_dict=True, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=400, do_sample=False)
        return proc.decode(out[0][inp["input_ids"].shape[-1]:], skip_special_tokens=True).strip()

    test = lines(a.list, a.n)
    # our line images are vertical columns turned 90° counter-clockwise; the book shows them upright.
    # Try both ways on 10 lines and keep the one PaddleOCR-VL reads better.
    import difflib
    score = {}
    for name, rot in (('vertical', -90), ('horizontal', 0)):
        s = 0
        for p, gt in test[:10]:
            img = Image.open(p).convert('RGB')
            if rot: img = img.rotate(rot, expand=True)
            s += difflib.SequenceMatcher(None, gt, ocr(img)).ratio()
        score[name] = s / 10
    best = max(score, key=score.get)
    rot = -90 if best == 'vertical' else 0
    print(f'orientation test (similarity): {score} -> using {best}', flush=True)
    res, t0 = {}, time.time()
    for k, (p, gt) in enumerate(test):
        img = Image.open(p).convert('RGB')
        if rot: img = img.rotate(rot, expand=True)
        res[str(p)] = ocr(img)
        if (k + 1) % 20 == 0:
            print(f'  {k + 1}/{len(test)}  ({(time.time() - t0) / (k + 1):.1f} s/line)', flush=True)
    json.dump({'orientation': best, 'out': res}, open(a.out, 'w', encoding='utf-8'), ensure_ascii=False)


if __name__ == '__main__':
    main()
