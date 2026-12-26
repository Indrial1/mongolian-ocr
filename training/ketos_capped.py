"""
Run `ketos` with a hard cap on how much GPU memory PyTorch may use.

Without a cap, PyTorch's cache can grow past the card's 16 GB; under WSL/Windows
the excess then spills into slow system RAM ("shared GPU memory") and training
crawls. With the cap, PyTorch frees its cache and retries inside the limit instead.

Usage: exactly like ketos, e.g.
  VRAM_CAP=0.85 python ketos_capped.py -d cuda:0 ... train ...
VRAM_CAP is the fraction of the card (0.85 of 16 GB = ~13.6 GB). Default 0.85.
"""
import os
import sys

import torch

frac = float(os.environ.get("VRAM_CAP", "0.85"))
torch.cuda.set_per_process_memory_fraction(frac, 0)
total = torch.cuda.get_device_properties(0).total_memory / 2**30
print(f"[ketos_capped] PyTorch limited to {frac:.0%} of {total:.1f} GB = {frac * total:.1f} GB", flush=True)

from kraken.ketos import cli  # noqa: E402

sys.argv[0] = "ketos"
sys.exit(cli())
