"""Download PTB-XL (1.8 GB) and write data/processed/{beats.npy, meta.csv}"""
import shutil
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from rarebeats.beats import build

ROOT = Path(__file__).parent
URL = "https://physionet-open.s3.amazonaws.com/ptb-xl/ptb-xl-1.0.3.zip"

if __name__ == "__main__":
    archive = ROOT / "data/raw/ptb-xl-1.0.3.zip"
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        part = archive.with_suffix(".part")
        with urlopen(URL, timeout=300) as r, open(part, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 22)
        part.rename(archive)
    beats, meta = build(archive)
    out = ROOT / "data/processed"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "beats.npy", beats)
    meta.assign(codes=meta.codes.map(repr)).to_csv(out / "meta.csv", index=False)
    print(beats.shape, "beats from", meta.patient_id.nunique(), "patients")
