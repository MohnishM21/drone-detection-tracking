"""Download the Halmstad multi-sensor drone detection dataset into data/halmstad/.

    python scripts/download_data.py

Svanström, Alonso-Fernandez and Englund, "A dataset for multi-sensor drone
detection", Data in Brief 39, 2021. CC0 (public domain).
https://github.com/DroneDetectionThesis/Drone-detection-dataset

Only the videos, their label files and the description spreadsheet are kept;
the audio clips are skipped.
"""

import shutil
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
URL = "https://github.com/DroneDetectionThesis/Drone-detection-dataset/archive/refs/heads/master.zip"
KEEP = ("Data/Video_V/", "Data/Video_IR/", "Data/Video_dataset_description.xlsx")


def main():
    archive = DATA / "downloads" / "halmstad.zip"
    out = DATA / "halmstad"
    if not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        print(f"fetch {URL}")
        tmp = archive.with_suffix(".part")
        with urllib.request.urlopen(URL, timeout=600) as response, open(tmp, "wb") as fh:
            shutil.copyfileobj(response, fh)
        tmp.replace(archive)
    out.mkdir(parents=True, exist_ok=True)
    root = out.resolve()
    n = 0
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            inner = info.filename.split("/", 1)[-1]            # drop the "repo-master/" prefix
            if info.is_dir() or not inner.startswith(KEEP):
                continue
            target = (out / inner.removeprefix("Data/")).resolve()
            if root not in target.parents:
                raise RuntimeError(f"unsafe path in archive: {info.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                with zf.open(info) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
            n += 1
    print(f"{n} files in {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
