"""Tests of the main window and the project."""
import numpy as np
import pandas as pd
import pytest

from dissect_gui.app import MainWindow, versions
from dissect_gui.project import Project


def recording(n=3000):
    return pd.DataFrame(np.zeros((n, 3)), columns=["gx", "gy", "gz"])


def test_main_window_has_the_three_panels(qtbot):
    window = MainWindow()
    qtbot.addWidget(window)
    tabs = [window.tabs.tabText(i) for i in range(window.tabs.count())]
    assert tabs == ["Pipeline", "Segments", "Clusters"]
    assert window.windowTitle() == "DISSeCT"
    assert "No recording" in window.statusBar().currentMessage()


def test_about_shows_the_versions(qtbot):
    window = MainWindow()
    qtbot.addWidget(window)
    v = versions()
    assert set(v) == {"dissect-gui", "dissect", "PySide6", "Qt"}
    assert v["dissect"].startswith("0.2")
    assert f"dissect {v['dissect']}" in window.about_text()


def test_status_follows_the_project(qtbot):
    window = MainWindow()
    qtbot.addWidget(window)
    window.project.set_imu(recording(18000), source="test.parquet")
    assert window.statusBar().currentMessage() == "test.parquet: 1.0 min"
    window.project.set_segments([6000, 18000])
    assert window.statusBar().currentMessage() == "test.parquet: 1.0 min, 2 segments"


def test_new_parts_clear_what_was_computed_from_them(qtbot):
    project = Project()
    project.set_imu(recording())
    project.set_segments([1000, 3000])
    project.set_features(pd.DataFrame({"duration": [3.3, 6.7]}))
    project.set_clusters(pd.DataFrame({"cluster": [0, 1]}))
    with qtbot.waitSignals([project.segments_changed, project.features_changed,
                            project.clusters_changed]):
        project.set_imu(recording(), source="other")
    assert project.chpt is None and project.features is None and project.summary is None


def test_segments(qtbot):
    project = Project()
    project.set_imu(recording(), sr=300)
    project.set_segments([600, 3000])
    s = project.segments()
    assert s.iloc_start.tolist() == [0, 600]
    assert s.duration.tolist() == [2.0, 8.0]
    with pytest.raises(ValueError, match="last change point"):
        project.set_segments([600, 2000])
