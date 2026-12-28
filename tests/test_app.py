"""Tests of the main window and the project."""
import numpy as np
import pandas as pd

from dissect_gui.app import MainWindow, versions
from dissect_gui.project import Project


def recordings(ok=(True, True, False)):
    return pd.DataFrame({"recording": [f"r{i}" for i in range(len(ok))], "path": "",
                         "part": 1, "ok": list(ok), "samples": 18000, "duration_s": 60.0,
                         "sr": 300.0, "time_from": "time", "filled": 0, "quaternions": False,
                         "gravity_from_quaternions": False, "problem": ""})


def segments(n=4):
    edge = np.zeros(n, dtype=bool)
    edge[[0, -1]] = True
    return pd.DataFrame({"recording": "r0", "iloc_start": np.arange(n) * 10,
                         "iloc_end": np.arange(1, n + 1) * 10, "duration": 1 / 30, "edge": edge})


def test_main_window_has_the_three_panels(qtbot):
    window = MainWindow()
    qtbot.addWidget(window)
    tabs = [window.tabs.tabText(i) for i in range(window.tabs.count())]
    assert tabs == ["Pipeline", "Segments", "Clusters"]
    assert window.windowTitle() == "DISSeCT"
    assert "No recordings" in window.statusBar().currentMessage()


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
    window.project.set_recordings(recordings(), folder="data")
    assert window.statusBar().currentMessage() == "2 of 3 recordings accepted, 2.0 min at 300 Hz"
    window.project.set_segments(segments())
    assert window.statusBar().currentMessage().endswith("300 Hz, 2 segments")


def test_new_parts_clear_what_was_computed_from_them(qtbot):
    project = Project()
    project.set_recordings(recordings())
    project.set_segments(segments(), model={"gamma": 0.1})
    project.set_features(pd.DataFrame({"duration": [3.3, 6.7]}))
    project.set_clusters(pd.DataFrame({"cluster": [0, 1]}))
    with qtbot.waitSignals([project.segments_changed, project.features_changed,
                            project.clusters_changed]):
        project.set_recordings(recordings((True,)))
    assert project.segments is None and project.model is None
    assert project.features is None and project.summary is None
    assert project.sr == 300 and len(project.accepted()) == 1


def test_recordings_are_read_when_needed(qtbot, tmp_path):
    from helpers import recording

    table = recordings((True, True, True, True))
    for i in range(4):
        path = tmp_path / f"r{i}.parquet"
        recording(seconds=1, seed=i).to_parquet(path)
        table.loc[i, "path"] = str(path)
    project = Project()
    project.set_recordings(table)
    first = project.recording("r0")
    assert "ax_R" in first.columns and project.recording("r0") is first
    for name in ("r1", "r2", "r3"):
        project.recording(name)
    assert list(project._cache) == ["r1", "r2", "r3"]  # the last three only
    assert project.recording("r0").equals(first)  # read again from the disk cache
