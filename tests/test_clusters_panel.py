"""Tests of the Clusters panel, driven as a user would (offscreen)."""
import numpy as np

from dissect_gui.panels.clusters import transition_counts
from test_segments_panel import LONG, window  # noqa: F401 - the fixture


def clusters_of(window):  # noqa: F811
    return window.panels[2]


def test_table_of_the_clusters(window):  # noqa: F811
    panel = clusters_of(window)
    panel.cluster_table.sortItems(1)  # by number of segments, as numbers
    counts = [int(panel.cluster_table.item(r, 1).text().replace(",", ""))
              for r in range(panel.cluster_table.rowCount())]
    assert counts == sorted(counts)
    summary = window.project.summary
    clusters = sorted(summary.cluster.unique())
    assert panel.cluster_table.rowCount() == len(clusters)
    assert sorted(panel.stats.index) == clusters
    assert np.isclose(panel.stats.share.sum(), 100)
    assert panel.stats.segments.sum() == len(summary)
    assert np.isfinite(panel.stats.pitch[panel.stats.index >= 0]).all()  # from the features
    assert "clusters" in panel.summary_label.text()


def test_map_computed_here_colored_and_clicked(qtbot, window):  # noqa: F811
    panel = clusters_of(window)
    assert panel.umap_button.isVisible() or not panel.isVisible()  # the run had no UMAP
    assert "umap1" not in panel.table.columns
    with qtbot.waitSignal(panel.drawn, timeout=LONG):
        panel.compute_umap()
    assert "umap1" in window.project.summary.columns  # kept with the clusters
    assert len(panel.scatter.points()) == len(window.project.summary)
    for k in range(panel.color_by.count()):
        panel.color_by.setCurrentIndex(k)
        assert len(panel.scatter.points()) == len(window.project.summary)
    panel.select_cluster(0)
    assert panel.selected_clusters() == [0] and "Highlighted: cluster 0" in panel.map_label.text()
    # clicking a point shows its segment in the Segments panel
    segments = window.panels[1]
    point = panel.scatter.points()[5]
    with qtbot.waitSignal(segments.loaded, timeout=LONG):
        panel._point_clicked(panel.scatter, [point])
    assert window.tabs.currentWidget() is segments
    assert segments.current == window.project.summary.index[int(point.data())]
    # the highlighted points are drawn last, on top
    last = panel.scatter.points()[-1]
    assert panel.table.cluster.iloc[int(last.data())] == 0


def test_profile_heatmaps_and_transitions(window):  # noqa: F811
    panel = clusters_of(window)
    panel.select_cluster(1)
    bars = [i for i in panel.profile.getPlotItem().items if i.__class__.__name__ == "BarGraphItem"]
    assert len(bars) == 1 and "Cluster 1" in panel.profile_label.text()
    m = panel.by_recording.matrix
    assert m.shape == (2, len(panel.stats.index[panel.stats.index >= 0]))
    np.testing.assert_allclose(m.sum(axis=1), 1)
    t = panel.transitions.matrix
    assert t.shape[0] == t.shape[1] == m.shape[1]
    sums = t.sum(axis=1)
    assert np.all(np.isclose(sums, 1) | np.isclose(sums, 0))


def test_send_a_cluster_to_the_segments_panel(qtbot, window):  # noqa: F811
    panel, segments = clusters_of(window), window.panels[1]
    panel.select_cluster(2)
    panel._send(False)
    assert window.tabs.currentWidget() is segments
    assert (segments.model.table.cluster == 2).all() and segments.model.rowCount() > 0
    with qtbot.waitSignal(segments.loaded, timeout=LONG):
        panel._send(True)
    assert segments.tabs.currentIndex() == 4 and segments.example_cluster.currentText() == "2"
    assert all(c == 2 for _, c in segments.example_ids)


def test_transition_counts():
    import pandas as pd

    table = pd.DataFrame({"recording": ["a"] * 5 + ["b"] * 3, "iloc_start": [0, 1, 2, 3, 4, 0, 1, 2],
                          "cluster": [0, 1, 1, -1, 0, 1, 0, 0]})
    counts = transition_counts(table, [0, 1])
    assert counts.tolist() == [[1, 1], [1, 1]]  # a: 0-1, 1-1 (then an outlier); b: 1-0, 0-0
