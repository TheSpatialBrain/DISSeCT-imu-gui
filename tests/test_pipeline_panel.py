"""Tests of the Pipeline panel, driven as a user would (offscreen)."""
import json
import os

import pandas as pd
import pytest

from dissect_gui.app import MainWindow
from helpers import recording

LONG = 300_000  # ms


@pytest.fixture
def window(qtbot):
    w = MainWindow()
    qtbot.addWidget(w)
    return w


@pytest.fixture
def folder(tmp_path):
    """Two good recordings (in a folder and a subfolder) and a bad one."""
    recording(30, seed=0).to_csv(tmp_path / "mouse1.csv", index=False)
    (tmp_path / "day2").mkdir()
    renamed = recording(20, seed=1, quaternions=False).rename(
        columns={"gx": "wx", "gy": "wy", "gz": "wz", "ax_G": "aGx", "ay_G": "aGy", "az_G": "aGz"})
    renamed.to_csv(tmp_path / "day2" / "mouse2.csv", index=False)
    recording(5, seed=2).drop(columns="time").to_csv(tmp_path / "no_time.csv", index=False)
    recording(5).to_parquet(tmp_path / "other_type.parquet")
    return tmp_path


def open_and_wait(qtbot, panel, folder, file_type="csv"):
    with qtbot.waitSignal(panel.finished, timeout=LONG) as blocker:
        panel.open_folder(folder, file_type)
    assert blocker.args == [True], panel.log_view.toPlainText()


def run_and_wait(qtbot, panel, success=True):
    with qtbot.waitSignal(panel.finished, timeout=LONG) as blocker:
        panel.run()
    assert blocker.args == [success], panel.log_view.toPlainText()


def test_folder_is_searched_and_checked(qtbot, window, folder):
    panel = window.panels[0]
    open_and_wait(qtbot, panel, folder)
    p = window.project
    assert p.recordings.recording.tolist() == ["day2/mouse2", "mouse1", "no_time"]
    assert p.recordings.ok.tolist() == [True, True, False]
    assert "missing columns: time" in p.recordings.problem.iloc[2]
    assert panel.table.rowCount() == 3 and panel.table.item(2, panel.table.columnCount() - 1).text().startswith("missing")
    assert "3 files, 2 accepted" in panel.recordings_label.text()
    assert "give the sampling rate" in p.recordings.problem.iloc[2]
    assert "Rejected no_time" in panel.log_view.toPlainText()
    assert panel.run_button.isEnabled()
    # Not all the recordings have quaternions: no heading features
    assert not panel.quaternions.isEnabled() and not panel.settings()["quaternions"]


def test_run_on_a_folder_and_save(qtbot, window, folder, tmp_path_factory):
    panel = window.panels[0]
    open_and_wait(qtbot, panel, folder)
    panel.chunk.setValue(3000)
    panel.new_clusters.setChecked(True)
    panel.n_clusters.setValue(2)
    panel.umap.setChecked(False)
    run_and_wait(qtbot, panel)
    p = window.project
    assert set(p.segments.recording) == {"day2/mouse2", "mouse1"}
    assert p.segments.edge.sum() == 4
    assert p.features.shape == ((~p.segments.edge).sum(), 234)
    assert set(p.summary.cluster) <= {-1, 0, 1} and p.model["recordings"] == 2
    assert "segments clustered" in window.statusBar().currentMessage()
    assert "Kernel bandwidth (gamma)" in panel.log_view.toPlainText()
    out = tmp_path_factory.mktemp("results")
    written = panel.save(out)
    assert {w.name for w in written} == {"recordings.parquet", "segments.parquet",
                                         "features.parquet", "clusters.parquet", "settings.json"}
    settings = json.loads((out / "settings.json").read_text())
    assert settings["recordings"] == ["day2/mouse2", "mouse1"] and settings["model"]["gamma"] > 0
    assert pd.read_parquet(out / "segments.parquet").edge.sum() == 4


def test_heading_features_when_all_recordings_have_quaternions(qtbot, window, tmp_path):
    recording(12, seed=0).to_parquet(tmp_path / "a.parquet")
    recording(12, seed=1).to_parquet(tmp_path / "b.parquet")
    panel = window.panels[0]
    open_and_wait(qtbot, panel, tmp_path, "parquet")
    assert panel.quaternions.isEnabled() and panel.settings()["quaternions"]
    panel.chunk.setValue(3000)
    panel.no_clusters.setChecked(True)
    run_and_wait(qtbot, panel)
    assert window.project.features.shape[1] == 240


def test_article_clusters_need_both_groups_of_features(qtbot, window, folder):
    panel = window.panels[0]
    open_and_wait(qtbot, panel, folder)
    panel.kinematic.setChecked(False)
    panel.run()
    assert "need both groups" in panel.log_view.toPlainText()
    assert window.project.segments is None


def test_nothing_to_run_without_accepted_recordings(qtbot, window, tmp_path):
    recording(5).drop(columns="gz").to_csv(tmp_path / "bad.csv", index=False)
    panel = window.panels[0]
    open_and_wait(qtbot, panel, tmp_path)
    assert "1 files, 0 accepted" in panel.recordings_label.text()
    assert not panel.run_button.isEnabled()


def test_stop(qtbot, window, folder):
    panel = window.panels[0]
    open_and_wait(qtbot, panel, folder)
    panel.no_clusters.setChecked(True)
    with qtbot.waitSignal(panel.finished, timeout=LONG) as blocker:
        panel.run()
        panel.stop()
    assert blocker.args == [False]
    assert "Stopped." in panel.log_view.toPlainText()
    assert panel.run_button.isEnabled()


@pytest.mark.skipif(not os.environ.get("DISSECT_DATA_DIR"), reason="DISSECT_DATA_DIR not set")
def test_example_recording_with_the_article(qtbot, window, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    panel = window.panels[0]
    with qtbot.waitSignal(panel.finished, timeout=LONG) as blocker:
        panel.open_example()
    assert blocker.args == [True], panel.log_view.toPlainText()
    p = window.project
    assert p.recordings.ok.tolist() == [True] and p.recordings.quaternions.iloc[0]
    # laid out as the EBRAINS file: a counter (34 samples lost, filled), and its pose
    assert p.recordings.time_from.iloc[0] == "counter" and p.recordings.filled.iloc[0] == 34
    assert p.pose_folder is not None and len(p.pose(p.recordings.recording.iloc[0])) == 66658
    panel.umap.setChecked(False)
    run_and_wait(qtbot, panel)
    assert p.features.shape[1] == 240
    # Segments of about the same lengths as the article's, put in most of its clusters
    article = pd.read_parquet(os.path.join(os.environ["DISSECT_DATA_DIR"], "summary_table.parquet"))
    article = article[article.index.str.startswith(p.recordings.recording.iloc[0])]
    assert 0.8 < len(p.summary) / len(article) < 1.3
    assert p.summary.cluster[p.summary.cluster >= 0].nunique() > 40
    # The segments found by both (named after their rows in the file, as the
    # article's) get the same cluster, mostly
    seg = p.segments.loc[p.summary.index]
    as_article = (seg.recording + "-" + seg.row_start.map("{:07d}".format) + "-"
                  + seg.row_end.map("{:07d}".format))
    both = as_article.isin(article.index).to_numpy()
    assert both.sum() > 1000
    same = p.summary.cluster.to_numpy()[both] == article.cluster[as_article[both]].to_numpy()
    assert same.mean() > 0.9


def test_callbacks_run_in_the_thread_of_the_window(qtbot):
    from PySide6.QtCore import QThread

    from dissect_gui import worker

    seen = {}
    parent = MainWindow()
    qtbot.addWidget(parent)

    def on_done(result):
        seen["done"] = QThread.currentThread()

    def on_log(text):
        seen["log"] = QThread.currentThread()

    def job(w):
        w.say("hello")
        return 1

    thread, _ = worker.start(job, parent, on_done, lambda m: None, on_log, lambda v, m: None)
    qtbot.waitUntil(lambda: "done" in seen, timeout=10_000)
    assert seen["done"] is parent.thread() and seen["log"] is parent.thread()
    thread.wait(5000)


def test_files_without_time_lost_samples_and_a_long_gap(qtbot, window, tmp_path):
    """Files laid out as those of the EBRAINS dataset: a counter with lost
    samples, the quaternions, no time and no gravitational acceleration."""
    import numpy as np

    for seed, lost in ((0, [100, 101, 2000]), (1, list(range(3000, 3100)))):
        table = recording(20, seed=seed, tilt=30)
        table.drop(columns=["time", "ax_G", "ay_G", "az_G"]).assign(
            counter=np.arange(len(table)) + 5000).drop(index=lost).to_csv(
            tmp_path / f"rat{seed}.csv", index=False)
    panel = window.panels[0]
    open_and_wait(qtbot, panel, tmp_path)
    assert not window.project.recordings.ok.any()  # no time and no sampling rate given
    panel.no_time.setChecked(True)
    panel.sr.setValue(300)
    open_and_wait(qtbot, panel, tmp_path)
    p = window.project
    assert p.recordings.recording.tolist() == ["rat0", "rat1-part1", "rat1-part2"]
    assert p.recordings.ok.all() and p.recordings.filled.tolist() == [3, 0, 0]
    assert p.recordings.time_from.eq("counter").all()
    assert "1 split at long gaps" in panel.recordings_label.text()
    assert "3 missing samples filled" in panel.recordings_label.text()
    assert p.read_options == {"sr": 300.0, "max_fill": 5, "split": True}
    panel.chunk.setValue(3000)
    panel.time_frequency.setChecked(False)
    panel.no_clusters.setChecked(True)
    run_and_wait(qtbot, panel)
    seg = p.segments
    assert {"row_start", "row_end", "counter_start", "counter_end"} <= set(seg.columns)
    two = seg[seg.recording == "rat1-part2"]
    assert two.row_start.iloc[0] == 3000 and two.counter_start.iloc[0] == 5000 + 3100
    assert p.features.shape[1] == 198
    assert len(p.recording("rat1-part2")) == 2900
    # without splitting, the file with the long gap is rejected
    panel.split.setChecked(False)
    open_and_wait(qtbot, panel, tmp_path)
    assert p.recordings.ok.tolist() == [True, False]
    assert "at most 5 filled" in p.recordings.problem.iloc[1]
