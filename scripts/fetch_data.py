"""Download the Tashkeela splits into data/ (about 300 MB, not committed)."""
from __future__ import annotations

import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "data"
BASE = "https://huggingface.co/api/datasets/arbml/tashkeela/parquet/default"
URLS = {
    "train0.parquet": f"{BASE}/train/0.parquet",
    "dev.parquet": f"{BASE}/dev/0.parquet",
    "test.parquet": f"{BASE}/test/0.parquet",
}


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, url in URLS.items():
        dest = ROOT / name
        if dest.exists():
            print(f"have {name}")
            continue
        print(f"downloading {name}")
        urllib.request.urlretrieve(url, dest)
    print("done")


if __name__ == "__main__":
    main()
