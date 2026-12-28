# Mongolian OCR

OCR for scanned books in **traditional (vertical) Mongolian script** → Unicode text.
Runs locally on Windows, no internet needed after setup, no Linux/WSL needed.

- finds the text columns on each page (also with coloured pictures or drawings on the page)
- reads them with a neural network (trained with [Kraken](https://kraken.re), run here with ONNX Runtime)
- fixes look-alike spellings (o/u, t/d, a/e …) with a word list of ~200,000 Mongolian words; restores the suffix space and the MVS, picks case suffixes by vowel harmony
- repairs brackets, recognises numbers (0–9 and ᠐–᠙) and Latin letters
- shows the scan and the recognised text side by side; download as `.txt` or as a rebuilt PDF (original page, real selectable text)
- choose the output font for the viewer and the rebuilt PDF (put extra `.ttf`/`.otf` fonts into `fonts/`)

Model **v4b** (default, `models/mongol_v4b.onnx`): trained on synthetic lines in 26 Mongolian fonts; about 97 % of characters and 90 % of words right on the test lines, 95–99 % characters depending on the font. `mongol_v2.onnx` is the older model (Mongolian Baiti only).

## Accuracy per font

![Accuracy per font](docs/accuracy_per_font.jpg)

Test lines are synthetic (rendered fonts with scan effects); real scans give lower numbers.

## Setup (once)

1. Install **Python 3.13** (any 3.10–3.14 works; **not 3.15**, onnxruntime does not support it yet) from <https://www.python.org/downloads/windows/> – tick **"Add python.exe to PATH"**. If you skip this, `Setup.bat` offers to install it for you.
2. Download this repository (green **Code** button → *Download ZIP*) and unzip it.
3. Double-click **`Setup.bat`** (installs the libraries into a `.venv` folder, ~300 MB).

## Use

- Double-click **`Start Mongolian OCR.bat`** → the browser opens <http://127.0.0.1:8000>
- Choose PDFs or page images → **Start OCR**
- **compare side by side**: scan left, text right; hover a column to find it in the scan
- **`Stop Mongolian OCR.bat`** ends the program

The font Mongolian Baiti comes with Windows (`C:\Windows\Fonts\monbaiti.ttf`) and is used from there.

## Folders

| | |
|---|---|
| `app/` | the program, `lexicon*.json` = word list for the spelling correction |
| `models/` | recognition model (`*.onnx` + `*.codec.json`) |
| `tools/` | converting a Kraken model (`.safetensors`) to ONNX, and checking the result |
| `training/` | how the models are made: corpus, synthetic lines, training, evaluation (see `training/README.md`) |
| `data/` | spelling standardisation list (one Unicode spelling per word) |

## Credits

The line normalisation in `app/ocr_engine.py` is taken from Kraken
(`kraken/lib/lineest.py`, © Benjamin Kiessling, Apache License 2.0).
`training/menksoft2unicode.py` is a port of [mongol_code](https://github.com/amjil/mongol_code) (MIT).

## Licence

MIT, see `LICENSE` (code, word lists and models in this repository).

## Data sources

![Where the training text comes from](docs/data_sources.svg)

The recognition model is trained only on **synthetic** line images rendered from text.
The text, and the word lists in `app/lexicon*.json` (single words with frequencies and
neighbouring-word counts, no running text), come from:

- **Sentence database (≈50,000 sentences):**
  Shen Yingli, Bao Wugedele, Zhao Xiaobing. *Mongolian-Chinese Machine Translation Correction Dataset* [DS/OL]. V2.
  Science Data Bank, 2022. https://doi.org/10.11922/sciencedb.j00001.00354 (CSTR:31253.11.sciencedb.j00001.00354)
- **Daily question-and-answer corpus (≈83,000 unique utterances):**
  te ri ge le hu, Siriguleng Wang. *Mongolian daily question and answer corpus dataset* [DS/OL]. V1.
  Science Data Bank, 2022. https://doi.org/10.11922/sciencedb.j00001.00347 (CSTR:31253.11.sciencedb.j00001.00347)
- **Inner Mongolia University journals** (nom.imu.edu.cn, mgx.imu.edu.cn) and Mongolian-language news sites
  (mwnew.nmgqq.com.cn, mongolian.news.cn), crawled politely (robots.txt respected) for personal research use.
  Only word statistics derived from these texts are included here, not the texts themselves.

Case suffixes in the training text were made consistent with vowel-harmony rules (`suffix_rules.py`).
