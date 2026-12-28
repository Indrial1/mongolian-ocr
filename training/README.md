# Training pipeline

How the recognition models are made. Everything runs in WSL Ubuntu with
[Kraken](https://kraken.re) 7.3 in `~/kraken-env`, on one RTX 4080 Super
(power limit 50 %, PyTorch capped at 60 % of the GPU memory).

The scripts expect the project folder at `/mnt/d/RECOVERY_FERTIG/LANG/mongolian`
(`S=` / `SRC=` at the top of the shell scripts); change that path for your machine.
No training text, fonts or line images are in this repository (see *Data* below).

## 1. Text corpus

| Script | What it does |
|---|---|
| `crawl_mongol_text.py`, `crawl_sites.sh`, `crawl_status.py` | resumable crawler for Mongolian websites, several sites in parallel, live status table; respects robots.txt |
| `websites.txt`, `dedupe_sites.py` | site list, one entry per host |
| `menksoft2unicode.py` | Menksoft private-use code → Unicode. Auto-generated Python port of [mongol_code](https://github.com/amjil/mongol_code) (MIT), passes its 462 tests |
| `normalize_crawled.py`, `build_corpus.py` | clean, de-duplicate, repair FVS, split into lines |
| `suffix_rules.py` | case suffixes by vowel harmony (only look-alike pairs: ᠤᠨ/ᠦᠨ, ᠳᠤ/ᠳᠦ, ᠠᠴᠠ/ᠡᠴᠡ …) |
| `apply_spelling.py` | one standard spelling per word, from `data/mongol_spelling_changes.csv` (rows with `status=apply`) |
| `build_lexicon.py` | word list grouped by visual shape (HarfBuzz glyphs) + word-pair counts → `lexicon.json`, `lexicon_context.json` |

## 2. Synthetic line images

| Script | What it does |
|---|---|
| `gen_lines.py` | renders corpus lines in a font: Chrome, or HarfBuzz (`hb_render.py`) for AAT-only fonts and fonts that draw NNBSP as a box; scan effects (paper textures, noise, blur, rotation, ink), numbers, Latin, dot leaders |
| `make_dataset_v3.sh`, `make_dataset_v4.sh` | whole dataset in parallel, resumable; v4: 26 weighted fonts, 75 % text / 15 % numbers / 10 % Latin, + 100k v3 lines |
| `dataset_status.sh` | live progress |
| `filter_lines.py`, `clean_lists.py`, `check_data.py` | drop too-wide lines and lines with characters outside the alphabet |
| `font_preview.sh` | contact sheet of all fonts |

## 3. Training

| Script | What it does |
|---|---|
| `ketos_capped.py` | `ketos` with a GPU memory cap (`VRAM_CAP=0.6`) |
| `train_v3_status.sh` | v3 from scratch, time limit (`HOURS=`), auto-resume, status file every 10 min |
| `train_v4.sh` | v4 fine-tuned from the best v3 checkpoint, `--resize union`, `--no-normalize-whitespace` (keeps the suffix space NNBSP) |

Network (VGSL): `[1,120,0,1 Cr3,13,32 Do0.1,2 Mp2,2 Cr3,13,32 Do0.1,2 Mp2,2 Cr3,9,64 Do0.1,2 Mp2,1 Cr3,9,64 Do0.1,2 S1(1x0)1,3 Lbx256 Do0.1,2 Lbx256 Do0.1,2 Lbx256 Do]`, 6.0 M parameters.

## 4. Evaluation

| Script | What it does |
|---|---|
| `eval_spell.sh` / `eval_spell.py` | best checkpoint on 500 test lines: raw, after spellcheck, strict and loose, space statistics |
| `eval_fonts.sh` / `eval_fonts.py` | accuracy per font on the v4 validation lines (truth and output standardised with the spelling list) |
| `correct_text.py` | spellchecker: look-alike spellings by lexicon + context, suffix space, MVS restore, suffix per stem |
| `compare_image2bichig.sh` | head-to-head with [tugstugi/image2bichig](https://github.com/tugstugi/mongolian-nlp) |
| `compare_paddlevl.sh`, `paddlevl_ocr.py` | head-to-head with [PaddleOCR-VL-1.8](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8) |

## Data

Not included, on purpose:
- crawled website texts (personal research use only);
- the two Science Data Bank datasets (cite, do not redistribute — see the main README);
- fonts (each has its own licence);
- rendered line images and model checkpoints.

Included: `data/mongol_spelling_changes.csv` (word-level spelling standardisation list)
and the lexicon in `app/` (word statistics only).
