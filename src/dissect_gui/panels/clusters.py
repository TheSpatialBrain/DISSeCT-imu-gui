"""Clusters panel: explore the clusters of the segments.

On the left, the table of the clusters (outliers as -1): their segments,
share of the time, median duration, mean head pitch and roll, and the
recordings they appear in. Select clusters there to highlight them. On the
right:

- Map: the UMAP map of the segments (computed here if the run did not),
  colored by cluster, head pitch or roll, duration or recording; click a point
  to see its segment in the Segments panel;
- Profile: the features that set the selected cluster apart: their mean, in
  standard deviations of all the segments, the largest ones;
- By recording: the share of the time of each recording spent in each
  cluster;
- Transitions: how often each cluster is followed by each other one, within
  the recordings.
"""
import numpy as np
import pyqtgraph as pg
from dissect import clustering as cl
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from dissect_gui import pipeline, worker

OUTLIER_COLOR = (170, 170, 170)
COLOR_BY = ["Cluster", "Mean head pitch", "Mean head roll", "Duration", "Recording"]


def cluster_colors(n):
    """n distinct colors (RGB tuples), for the clusters."""
    return [pg.intColor(k, hues=max(n, 1), values=1, maxValue=230, minValue=150).getRgb()[:3]
            for k in range(n)]


def value_colors(values, cmap="viridis"):
    """Colors of numeric values (NaN grey), from their 2nd to 98th percentiles."""
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    out = np.tile(np.array(OUTLIER_COLOR, dtype=np.uint8), (len(values), 1))
    if finite.any():
        lo, hi = np.percentile(values[finite], [2, 98])
        x = np.clip((values[finite] - lo) / ((hi - lo) or 1), 0, 1)
        out[finite] = pg.colormap.get(cmap).map(x, mode="byte")[:, :3]
    return out


class NumberItem(QTableWidgetItem):
    """A table cell shown as text, sorted by its value."""

    def __init__(self, text, value):
        super().__init__(text)
        self.value = value

    def __lt__(self, other):
        return self.value < getattr(other, "value", self.value)


class Heatmap(QWidget):
    """A matrix as an image, rows and columns labelled; the value under the mouse shown."""

    def __init__(self, title, parent=None):
        super().__init__(parent)
        self.plot = pg.PlotWidget(background="w")
        self.plot.setTitle(title, size="9pt")
        self.plot.invertY(True)
        self.image = pg.ImageItem()
        self.plot.addItem(self.image)
        self.image.setColorMap(pg.colormap.get("viridis"))
        self.bar = pg.ColorBarItem(colorMap=pg.colormap.get("viridis"), interactive=False)
        self.bar.setImageItem(self.image, insert_in=self.plot.getPlotItem())
        self.hover = QLabel(" ")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.plot, 1)
        layout.addWidget(self.hover)
        self.matrix = None
        self.rows = self.columns = []
        self.fmt = "{:.2f}"
        self.plot.scene().sigMouseMoved.connect(self._moved)

    def set_matrix(self, matrix, rows, columns, row_label, column_label, fmt="{:.2f}"):
        self.matrix = np.asarray(matrix, dtype=float)
        self.rows, self.columns, self.fmt = list(rows), list(columns), fmt
        self.labels = (row_label, column_label)
        self.image.setImage(self.matrix.T, autoLevels=False)
        finite = self.matrix[np.isfinite(self.matrix)]
        hi = float(finite.max()) if finite.size else 1.0
        self.bar.setLevels((0, hi or 1.0))
        step_c = max(1, len(columns) // 24)
        step_r = max(1, len(rows) // 40)
        self.plot.getAxis("bottom").setTicks([[(k + 0.5, str(c)) for k, c in
                                               enumerate(columns) if k % step_c == 0]])
        self.plot.getAxis("left").setTicks([[(k + 0.5, str(r)[-24:]) for k, r in
                                             enumerate(rows) if k % step_r == 0]])
        self.plot.setLabel("bottom", column_label)
        self.plot.setLabel("left", row_label)
        self.plot.setRange(xRange=(0, len(columns)), yRange=(0, len(rows)), padding=0)

    def _moved(self, pos):
        if self.matrix is None:
            return
        p = self.plot.getPlotItem().vb.mapSceneToView(pos)
        i, j = int(np.floor(p.y())), int(np.floor(p.x()))
        if 0 <= i < len(self.rows) and 0 <= j < len(self.columns):
            self.hover.setText(f"{self.labels[0]} {self.rows[i]}, {self.labels[1]} "
                               f"{self.columns[j]}: {self.fmt.format(self.matrix[i, j])}")


class ClustersPanel(QWidget):
    """The table of the clusters; the UMAP map, profile, recordings and
    transitions of the clusters."""

    title = "Clusters"
    segment_chosen = Signal(str)   # a point of the map was clicked: its window_id
    cluster_chosen = Signal(int, bool)  # a cluster to show in the Segments panel (examples?)
    drawn = Signal()  # emitted when the panel has been drawn (for tests)

    def __init__(self, project, parent=None):
        super().__init__(parent)
        self.project = project
        self.thread = self.worker = None
        self.table = None   # one row per segment with features: cluster, duration, angles...
        self.stats = None   # one row per cluster
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self._left())
        splitter.addWidget(self._right())
        splitter.setSizes([520, 780])
        layout = QVBoxLayout(self)
        layout.addWidget(splitter)
        project.clusters_changed.connect(self.refresh)
        project.features_changed.connect(self.refresh)
        self.refresh()

    # Building the panel ----

    def _left(self):
        side = QWidget()
        self.summary_label = QLabel()
        self.summary_label.setWordWrap(True)
        self.cluster_table = QTableWidget(0, 8)
        self.cluster_table.setHorizontalHeaderLabels(
            ["Cluster", "Segments", "Time (%)", "Time (min)", "Median duration (s)",
             "Pitch (°)", "Roll (°)", "Recordings"])
        self.cluster_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.cluster_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.cluster_table.verticalHeader().setVisible(False)
        self.cluster_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents)
        self.cluster_table.setSortingEnabled(True)
        self.cluster_table.itemSelectionChanged.connect(self._selection_changed)
        self.cluster_table.setToolTip("Pitch and roll: of the mean direction of gravity of the "
                                      "segments. Select clusters to highlight them on the map.")
        self.segments_button = QPushButton("Its segments")
        self.segments_button.setToolTip("Show the segments of the selected cluster in the "
                                        "Segments panel.")
        self.segments_button.clicked.connect(lambda: self._send(False))
        self.examples_button = QPushButton("Examples")
        self.examples_button.setToolTip("Show examples of the selected cluster in the Segments "
                                        "panel.")
        self.examples_button.clicked.connect(lambda: self._send(True))
        buttons = QHBoxLayout()
        buttons.addWidget(QLabel("Selected cluster:"))
        buttons.addWidget(self.segments_button)
        buttons.addWidget(self.examples_button)
        buttons.addStretch()
        layout = QVBoxLayout(side)
        layout.addWidget(self.summary_label)
        layout.addWidget(self.cluster_table, 1)
        layout.addLayout(buttons)
        return side

    def _right(self):
        self.tabs = QTabWidget()
        self.tabs.addTab(self._map_tab(), "Map")
        self.tabs.addTab(self._profile_tab(), "Profile")
        self.by_recording = Heatmap("Share of the time of each recording in each cluster")
        self.tabs.addTab(self.by_recording, "By recording")
        self.transitions = Heatmap("Probability that a segment of a cluster (row) is followed "
                                   "by one of a cluster (column)")
        self.tabs.addTab(self.transitions, "Transitions")
        return self.tabs

    def _map_tab(self):
        tab = QWidget()
        self.color_by = QComboBox()
        self.color_by.addItems(COLOR_BY)
        self.color_by.currentIndexChanged.connect(lambda i: self._draw_map())
        self.umap_button = QPushButton("Compute the UMAP map")
        self.umap_button.setToolTip("About a minute per 3,000 segments, in the background.")
        self.umap_button.clicked.connect(self.compute_umap)
        self.map_label = QLabel()
        self.map_label.setWordWrap(True)
        row = QHBoxLayout()
        row.addWidget(QLabel("Color by"))
        row.addWidget(self.color_by)
        row.addWidget(self.umap_button)
        row.addWidget(self.map_label, 1)
        self.map = pg.PlotWidget(background="w")
        self.map.setAspectLocked(True)
        self.map.hideAxis("left")
        self.map.hideAxis("bottom")
        self.scatter = pg.ScatterPlotItem(size=6, pen=None, hoverable=True,
                                          tip=self._tip)
        self.map.addItem(self.scatter)
        self.scatter.sigClicked.connect(self._point_clicked)
        layout = QVBoxLayout(tab)
        layout.addLayout(row)
        layout.addWidget(self.map, 1)
        return tab

    def _profile_tab(self):
        tab = QWidget()
        self.n_features = QSpinBox(minimum=5, maximum=60, value=20, suffix=" features")
        self.n_features.valueChanged.connect(lambda v: self._draw_profile())
        self.profile_label = QLabel()
        self.profile_label.setWordWrap(True)
        row = QHBoxLayout()
        row.addWidget(QLabel("Show"))
        row.addWidget(self.n_features)
        row.addWidget(self.profile_label, 1)
        self.profile = pg.PlotWidget(background="w")
        self.profile.setLabel("bottom", "Mean of the cluster, in standard deviations of all the "
                                        "segments (z-score)")
        self.profile.invertY(True)
        layout = QVBoxLayout(tab)
        layout.addLayout(row)
        layout.addWidget(self.profile, 1)
        return tab

    # Data ----

    def refresh(self):
        p = self.project
        summary, features, segments = p.summary, p.features, p.segments
        self.table = self.stats = None
        self.cluster_table.setRowCount(0)
        if summary is None or segments is None:
            self.summary_label.setText("No clusters: run the pipeline with clusters in the "
                                       "Pipeline panel.")
            self.scatter.clear()
            self.profile.clear()
            self.map_label.setText("")
            self.umap_button.setEnabled(False)
            for button in (self.segments_button, self.examples_button):
                button.setEnabled(False)
            self.drawn.emit()
            return
        table = segments.loc[summary.index, ["recording", "duration", "iloc_start"]].copy()
        table["cluster"] = summary.cluster.astype(int).to_numpy()
        table["is_outlier"] = summary.is_outlier.astype(bool).to_numpy()
        for c in ("umap1", "umap2"):
            if c in summary.columns:
                table[c] = summary[c].to_numpy()
        if features is not None and {"attitude_mux", "attitude_muy",
                                     "attitude_muz"} <= set(features.columns):
            angles = cl.mean_head_angles(features.loc[summary.index])
            table["pitch"] = angles.mu_pitch.to_numpy()
            table["roll"] = angles.mu_roll.to_numpy()
        else:
            table["pitch"] = table["roll"] = np.nan
        self.table = table
        total = table.duration.sum()
        stats = table.groupby("cluster").agg(
            segments=("duration", "size"), time=("duration", "sum"),
            median=("duration", "median"), pitch=("pitch", "mean"), roll=("roll", "mean"),
            recordings=("recording", "nunique"))
        stats["share"] = 100 * stats.time / total
        self.stats = stats
        self.colors = dict(zip(sorted(c for c in stats.index if c >= 0),
                               cluster_colors(int((stats.index >= 0).sum()))))
        self.colors[-1] = OUTLIER_COLOR
        n_clusters = int((stats.index >= 0).sum())
        self.summary_label.setText(
            f"{len(table):,} segments in {n_clusters} clusters, "
            f"{int(table.is_outlier.sum()):,} outliers (-1); {total / 60:.1f} min in all.")
        self._fill_table()
        self.umap_button.setEnabled(True)
        for button in (self.segments_button, self.examples_button):
            button.setEnabled(True)
        self._draw_heatmaps()
        self._draw_map()
        self._draw_profile()
        self.drawn.emit()

    def _fill_table(self):
        t = self.cluster_table
        t.setSortingEnabled(False)
        t.setRowCount(len(self.stats))
        for i, (cluster, s) in enumerate(self.stats.iterrows()):
            values = [cluster, s.segments, s.share, s.time / 60, s["median"], s.pitch, s.roll,
                      s.recordings]
            texts = [str(cluster), f"{int(s.segments):,}", f"{s.share:.1f}", f"{s.time / 60:.1f}",
                     f"{s['median']:.3f}", "" if np.isnan(s.pitch) else f"{s.pitch:.0f}",
                     "" if np.isnan(s.roll) else f"{s.roll:.0f}", str(int(s.recordings))]
            for j, (value, text) in enumerate(zip(values, texts)):
                value = float(value)
                item = NumberItem(text, -np.inf if np.isnan(value) else value)
                if j == 0:
                    item.setBackground(pg.mkColor(*self.colors[int(cluster)], 90))
                t.setItem(i, j, item)
        t.setSortingEnabled(True)

    def selected_clusters(self):
        rows = {i.row() for i in self.cluster_table.selectedIndexes()}
        return sorted(int(self.cluster_table.item(r, 0).text()) for r in rows)

    def select_cluster(self, cluster):
        for r in range(self.cluster_table.rowCount()):
            if int(self.cluster_table.item(r, 0).text()) == cluster:
                self.cluster_table.selectRow(r)
                return

    def _selection_changed(self):
        self._draw_map()
        self._draw_profile()

    def _send(self, examples):
        selected = [c for c in self.selected_clusters() if c >= 0 or not examples]
        if selected:
            self.cluster_chosen.emit(selected[0], examples)

    # The map ----

    def _tip(self, x, y, data):
        row = self.table.iloc[data]
        return f"{self.table.index[data]}\ncluster {row.cluster}, {row.duration:.2f} s"

    def _draw_map(self):
        if self.table is None:
            return
        t = self.table
        if "umap1" not in t.columns:
            self.scatter.clear()
            self.map_label.setText("The run did not compute the UMAP map.")
            self.umap_button.setVisible(True)
            return
        self.umap_button.setVisible(False)
        how = self.color_by.currentText()
        if how == "Cluster":
            rgb = np.array([self.colors[c] for c in t.cluster], dtype=np.uint8)
            legend = "Colors: clusters (grey: outliers)."
        elif how == "Recording":
            names = list(dict.fromkeys(t.recording))
            palette = cluster_colors(len(names))
            index = {n: k for k, n in enumerate(names)}
            rgb = np.array([palette[index[n]] for n in t.recording], dtype=np.uint8)
            legend = f"Colors: {len(names)} recordings."
        else:
            column = {"Mean head pitch": "pitch", "Mean head roll": "roll",
                      "Duration": "duration"}[how]
            values = np.log10(t[column]) if column == "duration" else t[column]
            rgb = value_colors(values, "CET-D1A" if column != "duration" else "viridis")
            legend = (f"Colors: {how.lower()}" + (" (log scale)" if column == "duration" else
                      ", blue to red") + ", from its 2nd to 98th percentiles.")
        selected = self.selected_clusters()
        alpha = np.full(len(t), 230, dtype=np.uint8)
        chosen = np.zeros(len(t), dtype=bool)
        if selected:
            chosen = np.isin(t.cluster.to_numpy(), selected)
            alpha[:] = 35
            alpha[chosen] = 255
            legend += f" Highlighted: cluster {', '.join(map(str, selected))}."
        brushes = [pg.mkBrush(int(r), int(g), int(b), int(a)) for (r, g, b), a in zip(rgb, alpha)]
        outline = pg.mkPen("k", width=1)
        pens = [outline if c else None for c in chosen]
        sizes = np.where(chosen, 9, 6)
        order = np.argsort(chosen, kind="stable")  # the highlighted points on top
        self.scatter.setData(x=t.umap1.to_numpy()[order], y=t.umap2.to_numpy()[order],
                             brush=[brushes[i] for i in order], pen=[pens[i] for i in order],
                             size=sizes[order], data=order)
        self.map_label.setText(legend + " Click a point to see its segment.")

    def _point_clicked(self, item, points, event=None):
        if len(points):
            self.segment_chosen.emit(self.table.index[int(points[0].data())])

    def compute_umap(self):
        p = self.project
        if p.features is None or p.summary is None or (self.thread is not None
                                                       and self.thread.isRunning()):
            return
        features, summary = p.features.loc[p.summary.index], p.summary
        self.umap_button.setEnabled(False)
        self.map_label.setText("Computing the UMAP map...")

        def job(w):
            ok = ~summary.is_outlier.to_numpy()
            numeric = features.select_dtypes("number")
            Z = cl.fit_scaler(numeric, subset=ok).transform(numeric)
            return pipeline.add_umap(summary.drop(columns=["umap1", "umap2"], errors="ignore"), Z)

        def done(result):
            self.thread = self.worker = None
            # The map is added to the clusters of the project (saved with them), quietly
            for c in ("umap1", "umap2"):
                p.summary[c] = result[c].to_numpy()
                self.table[c] = result[c].to_numpy()
            self.umap_button.setEnabled(True)
            self._draw_map()
            self.drawn.emit()

        def failed(message):
            self.thread = self.worker = None
            self.umap_button.setEnabled(True)
            self.map_label.setText(f"<font color='#c0392b'>{message}</font>")
            self.drawn.emit()

        self.thread, self.worker = worker.start(job, self, done, failed, lambda t: None,
                                                lambda v, m: None)

    # Profile, recordings, transitions ----

    def _draw_profile(self):
        self.profile.clear()
        features = self.project.features
        selected = [c for c in self.selected_clusters() if c >= 0]
        if self.table is None or features is None or not selected:
            self.profile_label.setText("Select a cluster in the table.")
            return
        cluster = selected[0]
        numeric = features.loc[self.table.index].select_dtypes("number")
        std = numeric.std().replace(0, np.nan)
        z = ((numeric[self.table.cluster.to_numpy() == cluster].mean() - numeric.mean()) / std)
        z = z.dropna()
        top = z.reindex(z.abs().sort_values(ascending=False).index)[:self.n_features.value()]
        y = np.arange(len(top))
        colors = [pg.mkBrush("#c0392b") if v > 0 else pg.mkBrush("#2471a3") for v in top]
        self.profile.addItem(pg.BarGraphItem(x0=np.minimum(top.to_numpy(), 0), y=y, height=0.7,
                                             width=np.abs(top.to_numpy()), brushes=colors,
                                             pen=None))
        self.profile.addItem(pg.InfiniteLine(0, angle=90, pen=pg.mkPen("#555")))
        self.profile.getAxis("left").setTicks([[(k, name) for k, name in enumerate(top.index)]])
        self.profile.setYRange(-0.5, len(top) - 0.5, padding=0)
        n = int((self.table.cluster == cluster).sum())
        self.profile_label.setText(f"Cluster {cluster} ({n:,} segments): the "
                                   f"{len(top)} features whose mean differs most from that of "
                                   "all the segments (red: higher, blue: lower).")

    def _draw_heatmaps(self):
        t = self.table
        clusters = sorted(c for c in self.stats.index if c >= 0)
        time = t[t.cluster >= 0].pivot_table(index="recording", columns="cluster",
                                             values="duration", aggfunc="sum", fill_value=0)
        time = time.reindex(columns=clusters, fill_value=0)
        time = time.reindex(list(dict.fromkeys(t.recording)))
        share = time.div(time.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
        self.by_recording.set_matrix(share.to_numpy(), share.index, clusters, "Recording",
                                     "Cluster", fmt="{:.1%}")
        counts = transition_counts(t, clusters)
        rows = counts.sum(axis=1, keepdims=True)
        probability = np.divide(counts, rows, out=np.zeros_like(counts, dtype=float),
                                where=rows > 0)
        self.transitions.set_matrix(probability, clusters, clusters, "From cluster",
                                    "to cluster", fmt="{:.1%}")


def transition_counts(table, clusters):
    """Counts of consecutive segments (in the same recording) from each cluster
    (rows) to each other one (columns); outliers end a sequence."""
    index = {c: k for k, c in enumerate(clusters)}
    counts = np.zeros((len(clusters), len(clusters)))
    for _, rec in table.sort_values(["recording", "iloc_start"]).groupby("recording", sort=False):
        c = rec.cluster.to_numpy()
        a, b = c[:-1], c[1:]
        keep = (a >= 0) & (b >= 0)
        for x, y in zip(a[keep], b[keep]):
            counts[index[x], index[y]] += 1
    return counts

