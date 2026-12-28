"""Tests of the pose files (no Qt)."""
import numpy as np
import pandas as pd

from dissect_gui import pose


def pose_table(counters, seed=0):
    rng = np.random.default_rng(seed)
    table = pd.DataFrame({"counter": counters, "chunk": 0, "fnum": np.arange(len(counters))})
    for k in pose.KEYPOINTS:
        for a in "xyz":
            table[f"{k}_{a}"] = rng.normal(size=len(counters))
        table[f"{k}_score"] = 1.0
    return table


def test_pose_files_of_a_recording(tmp_path):
    (tmp_path / "chunks").mkdir()
    for name in ("rec-A-000000.csv", "rec-A-001800.csv", "rec-AB-000000.csv", "rec-A.parquet",
                 "other.csv", "rec-A-000000.txt"):
        (tmp_path / "chunks" / name).write_text("")
    found = [p.name for p in pose.pose_files(tmp_path, "rec-A")]
    assert found == ["rec-A-000000.csv", "rec-A-001800.csv", "rec-A.parquet"]
    # a part of a recording split at a gap has the pose of its file
    assert [p.name for p in pose.pose_files(tmp_path, "rec-A-part2")] == found
    assert pose.recording_of("x/rec-A-part12") == "x/rec-A"


def test_read_and_cut_the_pose(tmp_path):
    pose_table(np.arange(1000, 1300, 10)).to_csv(tmp_path / "rec-000000.csv", index=False)
    pose_table(np.arange(1300, 1600, 10), seed=1).to_parquet(tmp_path / "rec-001800.parquet")
    table = pose.read_pose(pose.pose_files(tmp_path, "rec"))
    assert table.index.name == "counter" and len(table) == 60
    assert list(table.columns) == [f"{k}_{a}" for k in pose.KEYPOINTS for a in "xyz"]
    frames = pose.segment_pose(table, 1095, 1135)
    assert frames.index.tolist() == [1100, 1110, 1120, 1130]
    assert pose.segment_pose(table, np.nan, np.nan).empty
    assert pose.read_pose([]).empty
