"""Example data of DISSeCT-imu-python, downloaded on demand.

The example data is not installed with `dissect`: it is in the folder `data/`
of DISSeCT-imu-python (Parquet files, about 210 MB in all). It is read from
the first of:

1. a folder given by the environment variable DISSECT_DATA_DIR, for example
   the `data` folder of a clone of DISSeCT-imu-python;
2. the cache folder of the interface (`cache_dir()`), where it is downloaded
   the first time, from the release of DISSeCT-imu-python that the interface
   uses, and checked by its MD5 sum.
"""
import hashlib
import os
import urllib.request
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

REPOSITORY = "TheSpatialBrain/DISSeCT-imu-python"
REF = "v0.3.0"
BASE_URL = f"https://raw.githubusercontent.com/{REPOSITORY}/{REF}/data"

# name: (file, size in bytes, MD5)
FILES = {
    "example_imu": ("example_imu.parquet", 64591205, "0cc98ca9122796f96b9781e4ff9ad8c6"),
    "example_chpt": ("example_chpt.parquet", 23971, "48cf9163bf4b47b6f86060e6659e2464"),
    "example_pose": ("example_pose.parquet", 22823999, "4eae0b316f494a65ab1f12026741e067"),
    "features": ("features.parquet", 87919948, "ea6469e78bc966a6531d10ca076afc71"),
    "summary_table": ("summary_table.parquet", 18610259, "fe79767ad960189b28137ea3df5f563d"),
}
EXAMPLE_RECORDING = "20211222_AM-RF011-00"  # the example recording, in features and summary_table


def cache_dir():
    """Where the example data is downloaded."""
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "dissect-gui" / "data"


def md5(path, chunk=1 << 20):
    digest = hashlib.md5()
    with open(path, "rb") as file:
        while block := file.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def local_path(name):
    """The file, if it is already on this computer; else None."""
    filename = FILES[name][0]
    folder = os.environ.get("DISSECT_DATA_DIR")
    if folder and (Path(folder) / filename).exists():
        return Path(folder) / filename
    cached = cache_dir() / filename
    return cached if cached.exists() else None


def download(name, progress=None, base_url=BASE_URL):
    """Download a file of the example data to the cache; return its path.

    progress, if given, is called with (bytes received, total bytes).
    """
    filename, size, checksum = FILES[name]
    target = cache_dir() / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(target.suffix + ".part")
    with urllib.request.urlopen(f"{base_url}/{filename}", timeout=60) as response, \
            open(part, "wb") as file:
        received = 0
        while block := response.read(1 << 20):
            file.write(block)
            received += len(block)
            if progress:
                progress(received, size)
    if md5(part) != checksum:
        part.unlink()
        raise OSError(f"{filename}: the downloaded file is damaged (MD5), try again.")
    part.replace(target)
    return target


def path(name, progress=None):
    """The file, downloaded first if it is not on this computer."""
    return local_path(name) or download(name, progress)


def read(name, progress=None):
    """A file of the example data, as a DataFrame."""
    return pd.read_parquet(path(name, progress))


def missing_size(names):
    """Bytes to download for these files."""
    return sum(FILES[n][1] for n in names if local_path(n) is None)


def example_folder(progress=None):
    """A folder holding the example recording, ready for the pipeline.

    The example recording of DISSeCT-imu-python is the file
    20211222_AM-RF011-00.csv of the EBRAINS dataset of the article: it is
    written once in the cache as `example/<EXAMPLE_RECORDING>.parquet`, laid
    out as the EBRAINS files, with its IMU counter and no time column (read it
    with a sampling rate of 300 Hz). The counter links its segments to its
    pose (`example_pose_folder`).
    """
    folder = cache_dir() / "example"
    target = folder / f"{EXAMPLE_RECORDING}.parquet"
    if not target.exists() or "counter" not in pq.read_schema(target).names:  # or an older layout
        from dissect.data_loading import COL_ACC, COL_ACC_G, COL_GYR, COL_QUAT

        imu = read("example_imu", progress)
        table = imu[COL_ACC + COL_GYR + COL_ACC_G + COL_QUAT]
        table = table.rename_axis("counter").reset_index()
        folder.mkdir(parents=True, exist_ok=True)
        part = target.with_suffix(".part")
        table.to_parquet(part, index=False)
        part.replace(target)
    return folder


def example_pose_folder(progress=None):
    """A folder holding the pose of the example recording (from video, 30 Hz),
    indexed by the IMU counter: `example_pose/<EXAMPLE_RECORDING>.parquet`."""
    folder = cache_dir() / "example_pose"
    target = folder / f"{EXAMPLE_RECORDING}.parquet"
    if not target.exists():
        pose = read("example_pose", progress)
        folder.mkdir(parents=True, exist_ok=True)
        part = target.with_suffix(".part")
        pose.reset_index().to_parquet(part, index=False)
        part.replace(target)
    return folder
