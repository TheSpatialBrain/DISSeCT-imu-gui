"""3D pose of the animal, from video, linked to the segments by the IMU counter (no Qt).

A pose file is a table (CSV or Parquet) with one row per video frame: a
`counter` column, the value of the IMU counter at that frame, and the 3D
coordinates of the keypoints, `<keypoint>_x`, `<keypoint>_y`, `<keypoint>_z`
(other columns are ignored), as the files of the EBRAINS dataset of the
article (data/3D_pose/by_chunks/, doi:10.25493/8ATR-V87) and the example pose
of DISSeCT-imu-python. The keypoints drawn are those of `dissect.skeleton`.

The pose of a recording is in the files of a folder (and its subfolders)
whose names are the recording's, or start with it followed by `-` (the
EBRAINS files are cut into one-minute chunks: `<recording>-001800.csv`).
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from dissect.skeleton import SCHEME

KEYPOINTS = sorted({k for bone in SCHEME for k in bone})
POSE_SUFFIXES = (".csv", ".parquet")


def recording_of(name):
    """The name of the file a recording comes from: without its part (`-part2`)."""
    return re.sub(r"-part\d+$", "", name)


def pose_files(folder, recording):
    """The pose files of a recording in a folder (and its subfolders), sorted."""
    stem = Path(recording_of(recording)).name  # a recording in a subfolder: its file name
    files = []
    for path in Path(folder).rglob("*"):
        if (path.suffix.lower() in POSE_SUFFIXES and path.is_file()
                and (path.stem == stem or path.stem.startswith(stem + "-"))):
            files.append(path)
    return sorted(files, key=lambda p: p.as_posix())


def read_pose(paths):
    """The pose in these files: indexed by the counter, one column per keypoint
    coordinate (`snout_x`, ...) of the keypoints found. Empty if none."""
    tables = []
    for path in paths:
        if Path(path).suffix.lower() == ".parquet":
            table = pd.read_parquet(path)
        else:
            header = pd.read_csv(path, nrows=0).columns
            table = pd.read_csv(path, usecols=[c for c in header if c == "counter" or
                                               c.rsplit("_", 1)[0] in KEYPOINTS and
                                               c.rsplit("_", 1)[-1] in ("x", "y", "z")])
        if "counter" not in table.columns and table.index.name == "counter":
            table = table.reset_index()
        if "counter" not in table.columns:
            continue
        columns = [f"{k}_{a}" for k in KEYPOINTS for a in "xyz" if f"{k}_{a}" in table.columns]
        tables.append(table[["counter"] + columns])
    if not tables:
        return pd.DataFrame()
    pose = pd.concat(tables).sort_values("counter").drop_duplicates("counter")
    return pose.set_index("counter")


def segment_pose(pose, counter_start, counter_end):
    """The frames of the pose during a segment (counter_start <= counter < counter_end)."""
    if pose.empty or pd.isna(counter_start) or pd.isna(counter_end):
        return pose.iloc[:0]
    counter = pose.index.to_numpy()
    i, j = np.searchsorted(counter, [counter_start, counter_end])
    return pose.iloc[i:j]
