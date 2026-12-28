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
    assert panel.table.rowCount() == 3 and panel.table.item(2, 5).text().startswith("missing")
    assert "3 files, 2 accepted" in panel.recordings_label.text()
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
    panel.umap.setChecked(False)
    run_and_wait(qtbot, panel)
    assert p.features.shape[1] == 240
    # Segments of about the same lengths as the article's, put in most of its clusters
    article = pd.read_parquet(os.path.join(os.environ["DISSECT_DATA_DIR"], "summary_table.parquet"))
    article = article[article.index.str.startswith(p.recordings.recording.iloc[0])]
    assert 0.8 < len(p.summary) / len(article) < 1.3
    assert p.summary.cluster[p.summary.cluster >= 0].nunique() > 40
    # The segments found by both get the same cluster, mostly
    both = p.summary.index.intersection(article.index)
    assert len(both) > 1000
    assert (p.summary.cluster[both] == article.cluster[both]).mean() > 0.9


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
