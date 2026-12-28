"""Tests of the Pipeline panel, driven as a user would (offscreen)."""
import os

import numpy as np
import pandas as pd
import pytest
from dissect.data_loading import COL_QUAT

from dissect_gui import pipeline
from dissect_gui.app import MainWindow
from helpers import raw_recording

LONG = 300_000  # ms


@pytest.fixture
def window(qtbot):
    w = MainWindow()
    qtbot.addWidget(w)
    return w


def open_and_wait(qtbot, panel, path):
    with qtbot.waitSignal(panel.finished, timeout=LONG) as blocker:
        panel.open_file(path)
    assert blocker.args == [True]


def test_run_on_a_raw_recording_and_save(qtbot, window, tmp_path):
    path = tmp_path / "raw.csv"
    raw_recording().to_csv(path, index=False)
    panel = window.panels[0]
    open_and_wait(qtbot, panel, path)
    assert "attitude will be estimated" in panel.recording_label.text()
    assert panel.attitude.isChecked() and panel.run_button.isEnabled()
    assert not panel.article_segments.isEnabled()  # not the example recording
    panel.chunk.setValue(3000)
    panel.time_frequency.setChecked(False)
    panel.new_clusters.setChecked(True)
    panel.n_clusters.setValue(2)
    panel.umap.setChecked(False)
    with qtbot.waitSignal(panel.finished, timeout=LONG) as blocker:
        panel.run()
    assert blocker.args == [True], panel.log_view.toPlainText()
    p = window.project
    assert all(c in p.imu.columns for c in COL_QUAT)  # the attitude was estimated
    assert p.chpt[-1] == len(p.imu) and p.features.shape == (len(p.chpt), 198)
    assert set(p.summary.cluster) <= {-1, 0, 1}
    assert "segments clustered" in window.statusBar().currentMessage()
    assert panel.save_button.isEnabled()
    written = panel.save(tmp_path / "results")
    assert {w.name for w in written} == {"segments.parquet", "features.parquet",
                                         "clusters.parquet", "settings.json"}
    assert '"estimate_attitude": true' in (tmp_path / "results" / "settings.json").read_text()
    # A second run starts again from the raw recording
    with qtbot.waitSignal(panel.finished, timeout=LONG) as blocker:
        panel.run()
    assert blocker.args == [True]


def test_article_clusters_need_both_groups_of_features(qtbot, window, tmp_path):
    path = tmp_path / "rec.parquet"
    pipeline.estimate_attitude(raw_recording(seconds=10), 300).to_parquet(path)
    panel = window.panels[0]
    open_and_wait(qtbot, panel, path)
    assert "Preprocessed" in panel.recording_label.text() and not panel.attitude.isChecked()
    panel.kinematic.setChecked(False)
    panel.run()
    assert "need both groups" in panel.log_view.toPlainText()
    assert window.project.chpt is None


def test_missing_columns_cannot_run(qtbot, window, tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"time": np.arange(10.0)}).to_csv(path, index=False)
    panel = window.panels[0]
    open_and_wait(qtbot, panel, path)
    assert "Missing columns" in panel.recording_label.text()
    assert not panel.run_button.isEnabled()


def test_stop(qtbot, window, tmp_path):
    path = tmp_path / "raw.csv"
    raw_recording().to_csv(path, index=False)
    panel = window.panels[0]
    open_and_wait(qtbot, panel, path)
    panel.no_clusters.setChecked(True)
    with qtbot.waitSignal(panel.finished, timeout=LONG) as blocker:
        panel.run()
        panel.stop()
    assert blocker.args == [False]
    assert "Stopped." in panel.log_view.toPlainText()
    assert panel.run_button.isEnabled()


@pytest.mark.skipif(not os.environ.get("DISSECT_DATA_DIR"), reason="DISSECT_DATA_DIR not set")
def test_example_recording_with_the_article(qtbot, window):
    panel = window.panels[0]
    with qtbot.waitSignal(panel.finished, timeout=LONG):
        panel.open_example()
    assert panel.article_segments.isEnabled()
    panel.article_segments.setChecked(True)
    panel.umap.setChecked(False)
    with qtbot.waitSignal(panel.finished, timeout=LONG) as blocker:
        panel.run()
    assert blocker.args == [True], panel.log_view.toPlainText()
    article = pd.read_parquet(os.path.join(os.environ["DISSECT_DATA_DIR"], "summary_table.parquet"))
    summary = window.project.summary
    same = (summary.cluster.values == article.loc[summary.index].cluster.values).mean()
    assert len(summary) == 3294 and same > 0.98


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
