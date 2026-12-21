# Mongolian OCR

OCR for scanned books in **traditional (vertical) Mongolian script** → Unicode text.
Runs locally on Windows, no internet needed after setup, no Linux/WSL needed.

- finds the text columns on each page (also with coloured pictures or drawings on the page)
- reads them with a neural network (trained with [Kraken](https://kraken.re), run here with ONNX Runtime)
- fixes look-alike spellings (o/u, t/d, a/e …) with a word list of ~190,000 Mongolian words
- repairs brackets, recognises numbers (0–9 and ᠐–᠙) and Latin letters
- shows the scan and the recognised text side by side; download as `.txt`

Works best on books printed in **Mongolian Baiti**; other fonts give lower accuracy.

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

## Credits

The line normalisation in `app/ocr_engine.py` is taken from Kraken
(`kraken/lib/lineest.py`, © Benjamin Kiessling, Apache License 2.0).
