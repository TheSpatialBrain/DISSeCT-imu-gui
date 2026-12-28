"""Tests of the Segments panel, driven as a user would (offscreen)."""
import numpy as np
import pytest

from dissect_gui.app import MainWindow
from helpers import recording
from test_pose import pose_table

LONG = 300_000  # ms


@pytest.fixture
def window(qtbot, tmp_path):
    """A window with a batch run: two recordings laid out as the EBRAINS files
    (a counter, no time), one with lost samples and pose files."""
    data = tmp_path / "imu"
    data.mkdir()
    for seed in (0, 1):
        table = recording(20, seed=seed, tilt=30)
        lost = [500, 501] if seed == 0 else []
        table.drop(columns=["time", "ax_G", "ay_G", "az_G"]).assign(
            counter=np.arange(len(table)) + 10_000).drop(index=lost).to_csv(
            data / f"rat{seed}.csv", index=False)
    poses = tmp_path / "pose"
    poses.mkdir()
    counters = np.arange(10_000, 16_000, 10)  # a frame every 10 samples (30 Hz at 300 Hz)
    pose_table(counters[:300]).to_csv(poses / "rat0-000000.csv", index=False)
    pose_table(counters[300:], seed=1).to_csv(poses / "rat0-000300.csv", index=False)
    w = MainWindow()
    qtbot.addWidget(w)
    pipeline = w.panels[0]
    pipeline.no_time.setChecked(True)
    pipeline.sr.setValue(300)
    with qtbot.waitSignal(pipeline.finished, timeout=LONG):
        pipeline.open_folder(data, "csv")
    pipeline.chunk.setValue(3000)
    pipeline.time_frequency.setChecked(False)
    pipeline.new_clusters.setChecked(True)
    pipeline.n_clusters.setValue(3)
    pipeline.umap.setChecked(False)
    with qtbot.waitSignal(pipeline.finished, timeout=LONG) as blocker:
        pipeline.run()
    assert blocker.args == [True], pipeline.log_view.toPlainText()
    w.project.set_pose_folder(poses)
    return w


def show(qtbot, panel, row=0):
    with qtbot.waitSignal(panel.loaded, timeout=LONG):
        panel.view.selectRow(row)


def test_table_and_filters(window):
    panel = window.panels[1]
    seg = window.project.segments
    assert panel.model.rowCount() == int((~seg.edge).sum())  # edge segments hidden
    panel.show_edges.setChecked(True)
    assert panel.model.rowCount() == len(seg)
    panel.recording_filter.setCurrentIndex(panel.recording_filter.findText("rat1"))
    assert panel.model.rowCount() == int((seg.recording == "rat1").sum())
    panel.recording_filter.setCurrentIndex(0)
    panel.cluster_filter.setCurrentIndex(panel.cluster_filter.findText("0"))
    shown = panel.model.table
    assert len(shown) and (shown.cluster == 0).all()
    panel.cluster_filter.setCurrentIndex(0)
    panel.min_duration.setValue(0.5)
    assert (panel.model.table.duration >= 0.5).all()
    assert "segments shown" in panel.count_label.text()


def test_signals_tilt_features_and_pose(qtbot, window):
    panel = window.panels[1]
    window.tabs.setCurrentWidget(panel)
    show(qtbot, panel, 3)
    wid = panel.model.table.window_id.iat[3]
    assert panel.current == wid and wid in panel.segment_label.text()
    curves = [item for item in panel.signal_plots[0].listDataItems()]
    assert len(curves) == 3  # ax, ay, az
    panel.tabs.setCurrentIndex(1)  # tilt
    assert len(panel.tilt.figure.axes) == 2 and "attitude only" not in panel.tilt.message.text()
    panel.tabs.setCurrentIndex(2)  # features
    assert panel.features_table.rowCount() == 198
    panel.feature_search.setText("tilt_change")
    assert 0 < panel.features_table.rowCount() < 198
    assert all(0 <= float(panel.features_table.item(i, 2).text()) <= 100
               for i in range(panel.features_table.rowCount()))
    panel.tabs.setCurrentIndex(3)  # pose of rat0
    assert len(panel.pose_view.figure.axes) == 1 and "video frames" in \
        panel.pose_view.figure.axes[0].get_title()
    # next segment, and a segment of rat1 (no pose files)
    with qtbot.waitSignal(panel.loaded, timeout=LONG):
        panel.step(1)
    assert panel.current == panel.model.table.window_id.iat[4]
    panel.recording_filter.setCurrentIndex(panel.recording_filter.findText("rat1"))
    show(qtbot, panel, 0)
    assert "No pose file for rat1" in panel.pose_view.message.text()


def test_cluster_examples(qtbot, window):
    panel = window.panels[1]
    with qtbot.waitSignal(panel.loaded, timeout=LONG):
        panel.tabs.setCurrentIndex(4)
    assert 0 < len(panel.example_ids) <= 9
    cluster = int(panel.example_cluster.currentText())
    members = set(panel.all_segments.window_id[panel.all_segments.cluster == cluster])
    assert {w for w, _ in panel.example_ids} <= members
    first = panel.example_ids[0][0]
    with qtbot.waitSignal(panel.loaded, timeout=LONG):
        panel.select(first)
    assert panel.current == first


def test_recordings_are_cached_on_disk(window):
    p = window.project
    name = p.accepted().recording.iloc[0]
    first = p.recording(name)
    p._cache.clear()
    again = p.recording(name)
    assert again.equals(first) and len(list(p._disk.glob("*.parquet"))) >= 1
