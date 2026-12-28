"""Segments panel: browse the segments, and look at one of them.

On the left, the table of the segments of the batch, filtered by recording,
cluster and duration (edge segments and outliers hidden unless asked). On
the right, the selected segment:

- Signals: the acceleration, angular velocity and gravitational acceleration
  of its recording, a few seconds around it, the change points marked;
- Tilt: the path of the direction of gravity during the segment, on a 3D
  sphere and on a map of the sphere (as notebook 05), with the heading if
  the recording has quaternions;
- Features: its features, with their percentile among all the segments;
- Pose: the 3D pose of the animal during the segment, from a folder of pose
  files linked by the IMU counter (see `dissect_gui.pose`);
- Cluster examples: segments of one cluster, side by side.

The recordings (and poses) are read in the background, the first time only.
"""
import numpy as np
import pandas as pd
import pyqtgraph as pg
from dissect.data_loading import COL_ACC, COL_ACC_G, COL_GYR, COL_QUAT
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QSplitter,
    QTableView,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from dissect_gui import pose as pose_files
from dissect_gui import worker

COLORS = ["#d62728", "#2ca02c", "#1f77b4"]  # x, y, z
AXES = ["x", "y", "z"]
SIGNALS = [("Acceleration (g)", COL_ACC), ("Angular velocity (°/s)", COL_GYR),
           ("Gravitational acceleration (g)", COL_ACC_G)]
N_EXAMPLES = 9


class SegmentsModel(QAbstractTableModel):
    """A table of segments for a QTableView: one row per segment."""

    COLUMNS = (("Recording", "recording"), ("Rows", "span"), ("Start (s)", "start_s"),
               ("Duration (s)", "duration"), ("Cluster", "cluster"), ("Outlier", "is_outlier"),
               ("Edge", "edge"))

    def __init__(self, parent=None):
        super().__init__(parent)
        self.table = pd.DataFrame(columns=[c for _, c in self.COLUMNS])

    def set_table(self, table):
        self.beginResetModel()
        self.table = table.reset_index(drop=True)
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):  # noqa: B008 - Qt's API
        return 0 if parent.isValid() else len(self.table)

    def columnCount(self, parent=QModelIndex()):  # noqa: B008
        return 0 if parent.isValid() else len(self.COLUMNS)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if role != Qt.ItemDataRole.DisplayRole or not index.isValid():
            return None
        value = self.table.iat[index.row(), self.table.columns.get_loc(self.COLUMNS[index.column()][1])]
        if isinstance(value, (bool, np.bool_)):
            return "yes" if value else ""
        if isinstance(value, (float, np.floating)):
            return "" if np.isnan(value) else f"{value:.3f}"
        if isinstance(value, (int, np.integer)) and self.COLUMNS[index.column()][1] == "cluster":
            return "" if value < -1 else str(value)
        return str(value)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if role == Qt.ItemDataRole.DisplayRole and orientation == Qt.Orientation.Horizontal:
            return self.COLUMNS[section][0]
        return None

    def sort(self, column, order=Qt.SortOrder.AscendingOrder):
        key = self.COLUMNS[column][1]
        self.beginResetModel()
        self.table = self.table.sort_values(key, ascending=order == Qt.SortOrder.AscendingOrder,
                                            kind="stable").reset_index(drop=True)
        self.endResetModel()

    def row_of(self, window_id):
        rows = np.flatnonzero(self.table.window_id.to_numpy() == window_id)
        return int(rows[0]) if len(rows) else None


class MplView(QWidget):
    """A matplotlib figure in a widget, with a message when there is nothing to show."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.figure = Figure(figsize=(6, 4), tight_layout=True)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.message = QLabel()
        self.message.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.message.setWordWrap(True)
        layout = QVBoxLayout(self)
        layout.addWidget(self.message)
        layout.addWidget(self.canvas, 1)

    def say(self, text):
        self.message.setText(text)
        self.message.setVisible(bool(text))


class SegmentsPanel(QWidget):
    """The table of the segments; the signals, tilt, features and pose of the
    selected one; examples of a cluster."""

    title = "Segments"
    loaded = Signal()  # emitted when the views of a segment, or examples, are drawn

    def __init__(self, project, parent=None):
        super().__init__(parent)
        self.project = project
        self.thread = self.worker = None
        self.pending = None          # the next job to run, once the current one ends
        self.current = None          # window_id of the segment shown
        self.data = None             # its recording, pose and context, as loaded
        self.rng = np.random.default_rng(0)
        self.all_segments = None     # the table of all the segments, with clusters
        self.percentiles = None      # cache: the features, sorted per column

        self.model = SegmentsModel(self)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self._left())
        splitter.addWidget(self._right())
        splitter.setSizes([520, 780])
        layout = QVBoxLayout(self)
        layout.addWidget(splitter)

        for signal in (project.segments_changed, project.features_changed,
                       project.clusters_changed):
            signal.connect(self.refresh)
        project.recordings_changed.connect(self.refresh)
        project.pose_changed.connect(self.redraw)
        self.refresh()

    # Building the panel ----

    def _left(self):
        side = QWidget()
        self.recording_filter = QComboBox()
        self.cluster_filter = QComboBox()
        self.min_duration = QDoubleSpinBox(decimals=2, minimum=0, maximum=1e6, value=0, suffix=" s")
        self.max_duration = QDoubleSpinBox(decimals=2, minimum=0, maximum=1e6, value=1e6, suffix=" s")
        self.show_edges = QCheckBox("Edge segments")
        self.show_edges.setToolTip("The first and last segments of each recording, cut by its "
                                   "limits: they have no features and no cluster.")
        self.show_outliers = QCheckBox("Outliers")
        self.show_outliers.setChecked(True)
        for widget in (self.recording_filter, self.cluster_filter):
            widget.currentIndexChanged.connect(self.apply_filters)
        for widget in (self.min_duration, self.max_duration):
            widget.valueChanged.connect(self.apply_filters)
        for widget in (self.show_edges, self.show_outliers):
            widget.toggled.connect(self.apply_filters)
        durations = QHBoxLayout()
        durations.addWidget(self.min_duration)
        durations.addWidget(QLabel("to"))
        durations.addWidget(self.max_duration)
        shown = QHBoxLayout()
        shown.addWidget(self.show_edges)
        shown.addWidget(self.show_outliers)
        shown.addStretch()
        form = QFormLayout()
        form.addRow("Recording", self.recording_filter)
        form.addRow("Cluster", self.cluster_filter)
        form.addRow("Duration", durations)
        form.addRow("Show", shown)

        self.view = QTableView()
        self.view.setModel(self.model)
        self.view.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.view.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.view.setSortingEnabled(True)
        self.view.verticalHeader().setVisible(False)
        header = self.view.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setStretchLastSection(True)
        self.view.selectionModel().currentRowChanged.connect(self._row_changed)
        self.count_label = QLabel()
        layout = QVBoxLayout(side)
        layout.addLayout(form)
        layout.addWidget(self.count_label)
        layout.addWidget(self.view, 1)
        return side

    def _right(self):
        side = QWidget()
        self.previous_button = QPushButton("◀ Previous")
        self.next_button = QPushButton("Next ▶")
        self.previous_button.clicked.connect(lambda: self.step(-1))
        self.next_button.clicked.connect(lambda: self.step(1))
        self.segment_label = QLabel("No segment selected.")
        self.segment_label.setWordWrap(True)
        top = QHBoxLayout()
        top.addWidget(self.previous_button)
        top.addWidget(self.next_button)
        top.addWidget(self.segment_label, 1)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._signals_tab(), "Signals")
        self.tilt = MplView()
        self.tabs.addTab(self.tilt, "Tilt")
        self.tabs.addTab(self._features_tab(), "Features")
        self.tabs.addTab(self._pose_tab(), "Pose")
        self.tabs.addTab(self._examples_tab(), "Cluster examples")
        self.tabs.currentChanged.connect(lambda i: self.redraw())
        layout = QVBoxLayout(side)
        layout.addLayout(top)
        layout.addWidget(self.tabs, 1)
        return side

    def _signals_tab(self):
        tab = QWidget()
        self.context = QDoubleSpinBox(decimals=1, minimum=0, maximum=600, value=2.0, suffix=" s")
        self.context.setToolTip("Seconds shown before and after the segment.")
        self.context.valueChanged.connect(lambda v: self._load_segment(self.current))
        row = QHBoxLayout()
        row.addWidget(QLabel("Around the segment:"))
        row.addWidget(self.context)
        row.addStretch()
        self.plots = pg.GraphicsLayoutWidget()
        self.plots.setBackground("w")
        self.signal_plots = []
        for k, (label, _) in enumerate(SIGNALS):
            plot = self.plots.addPlot(row=k, col=0)
            plot.setLabel("left", label)
            plot.showGrid(x=True, y=True, alpha=0.2)
            plot.addLegend(offset=(5, 5), labelTextSize="8pt")
            if self.signal_plots:
                plot.setXLink(self.signal_plots[0])
            self.signal_plots.append(plot)
        self.signal_plots[-1].setLabel("bottom", "Time from the start of the segment (s)")
        layout = QVBoxLayout(tab)
        layout.addLayout(row)
        layout.addWidget(self.plots, 1)
        return tab

    def _features_tab(self):
        tab = QWidget()
        self.feature_search = QLineEdit()
        self.feature_search.setPlaceholderText("Filter the features (e.g. gyr, tilt, 2.5-5.0)")
        self.feature_search.textChanged.connect(self._draw_features)
        self.features_table = QTableWidget(0, 3)
        self.features_table.setHorizontalHeaderLabels(["Feature", "Value", "Percentile"])
        self.features_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.features_table.verticalHeader().setVisible(False)
        self.features_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.features_table.setToolTip("Percentile: the share of all the segments of the batch "
                                       "with a lower value.")
        layout = QVBoxLayout(tab)
        layout.addWidget(self.feature_search)
        layout.addWidget(self.features_table, 1)
        return tab

    def _pose_tab(self):
        tab = QWidget()
        self.pose_button = QPushButton("Pose folder...")
        self.pose_button.setToolTip("A folder of pose files (CSV or Parquet: a counter column and "
                                    "<keypoint>_x, _y, _z), named after the recordings, such as "
                                    "data/3D_pose/by_chunks of the EBRAINS dataset of the article.")
        self.pose_button.clicked.connect(self.choose_pose_folder)
        self.pose_label = QLabel()
        self.pose_label.setWordWrap(True)
        row = QHBoxLayout()
        row.addWidget(self.pose_button)
        row.addWidget(self.pose_label, 1)
        self.pose_view = MplView()
        layout = QVBoxLayout(tab)
        layout.addLayout(row)
        layout.addWidget(self.pose_view, 1)
        return tab

    def _examples_tab(self):
        tab = QWidget()
        self.example_cluster = QComboBox()
        self.example_cluster.currentIndexChanged.connect(lambda i: self.show_examples())
        self.other_examples = QPushButton("Other examples")
        self.other_examples.clicked.connect(lambda: self.show_examples(new=True))
        self.examples_label = QLabel("Click an example to select it.")
        row = QHBoxLayout()
        row.addWidget(QLabel("Cluster"))
        row.addWidget(self.example_cluster)
        row.addWidget(self.other_examples)
        row.addWidget(self.examples_label, 1)
        self.example_plots = pg.GraphicsLayoutWidget()
        self.example_plots.setBackground("w")
        self.example_ids = []
        layout = QVBoxLayout(tab)
        layout.addLayout(row)
        layout.addWidget(self.example_plots, 1)
        self.example_plots.scene().sigMouseClicked.connect(self._example_clicked)
        return tab

    # The table of segments ----

    def segments_with_clusters(self):
        """All the segments, with their start (s), cluster and outlier flag."""
        p = self.project
        if p.segments is None:
            return None
        table = p.segments.copy()
        table["start_s"] = table.iloc_start / (p.sr or 1.0)
        table["span"] = table.iloc_start.astype(str) + "–" + table.iloc_end.astype(str)
        table["cluster"] = -2  # no cluster (edge segments, or no clustering)
        table["is_outlier"] = False
        if p.summary is not None:
            summary = p.summary.reindex(table.index)
            known = summary.cluster.notna().to_numpy()
            table.loc[known, "cluster"] = summary.cluster[known].astype(int)
            table.loc[known, "is_outlier"] = summary.is_outlier[known].astype(bool)
        table.index.name = "window_id"
        return table.reset_index()

    def refresh(self):
        """The project changed: rebuild the table and the filters."""
        self.all_segments = self.segments_with_clusters()
        self.percentiles = None
        names = [] if self.all_segments is None else list(dict.fromkeys(self.all_segments.recording))
        clusters = ([] if self.all_segments is None else
                    sorted(c for c in self.all_segments.cluster.unique() if c >= -1))
        for combo, items in ((self.recording_filter, names),
                             (self.cluster_filter, [str(c) for c in clusters])):
            current = combo.currentText()
            combo.blockSignals(True)
            combo.clear()
            combo.addItem("All")
            combo.addItems(items)
            combo.setCurrentIndex(max(combo.findText(current), 0))
            combo.blockSignals(False)
        self.example_cluster.blockSignals(True)
        self.example_cluster.clear()
        self.example_cluster.addItems([str(c) for c in clusters if c >= 0])
        self.example_cluster.blockSignals(False)
        self.current = self.data = None
        self.apply_filters()
        self.pose_label.setText(self._pose_text())
        self.redraw()

    def filtered(self):
        table = self.all_segments
        if table is None:
            return None
        keep = np.ones(len(table), dtype=bool)
        if self.recording_filter.currentIndex() > 0:
            keep &= (table.recording == self.recording_filter.currentText()).to_numpy()
        if self.cluster_filter.currentIndex() > 0:
            keep &= (table.cluster == int(self.cluster_filter.currentText())).to_numpy()
        keep &= table.duration.between(self.min_duration.value(), self.max_duration.value()).to_numpy()
        if not self.show_edges.isChecked():
            keep &= ~table.edge.to_numpy()
        if not self.show_outliers.isChecked():
            keep &= ~table.is_outlier.to_numpy()
        return table[keep]

    def apply_filters(self):
        table = self.filtered()
        self.model.set_table(table if table is not None else self.model.table.iloc[:0])
        if table is None:
            self.count_label.setText("No segments: run the pipeline in the Pipeline panel.")
        else:
            self.count_label.setText(f"{len(table):,} of {len(self.all_segments):,} segments shown.")
        row = None if self.current is None else self.model.row_of(self.current)
        if row is not None:
            self.view.selectRow(row)
        self._update_buttons()

    def select(self, window_id):
        """Show a segment (and select it in the table, clearing the filters that hide it)."""
        if self.model.row_of(window_id) is None:
            for combo in (self.recording_filter, self.cluster_filter):
                combo.setCurrentIndex(0)
            self.min_duration.setValue(0)
            self.max_duration.setValue(1e6)
            self.show_edges.setChecked(True)
            self.show_outliers.setChecked(True)
        row = self.model.row_of(window_id)
        if row is not None:
            self.view.selectRow(row)
            self.view.scrollTo(self.model.index(row, 0))

    def show_cluster(self, cluster, examples=False):
        """Show the segments of a cluster (filter of the table) or examples of it."""
        if examples:
            index = self.example_cluster.findText(str(cluster))
            if index < 0:
                return
            self.example_ids = []
            self.example_cluster.blockSignals(True)
            self.example_cluster.setCurrentIndex(index)
            self.example_cluster.blockSignals(False)
            if self.tabs.currentIndex() == 4:
                self.show_examples()
            else:
                self.tabs.setCurrentIndex(4)  # draws the examples
            return
        index = self.cluster_filter.findText(str(cluster))
        if index >= 0:
            self.recording_filter.setCurrentIndex(0)
            self.cluster_filter.setCurrentIndex(index)
            if self.model.rowCount():
                self.view.selectRow(0)

    def _row_changed(self, current, previous):
        if current.isValid():
            self._load_segment(self.model.table.window_id.iat[current.row()])
        self._update_buttons()

    def step(self, direction):
        row = self.view.currentIndex().row()
        target = (0 if row < 0 else row + direction)
        if 0 <= target < self.model.rowCount():
            self.view.selectRow(target)

    def _update_buttons(self):
        row = self.view.currentIndex().row()
        n = self.model.rowCount()
        self.previous_button.setEnabled(row > 0)
        self.next_button.setEnabled(n > 0 and row < n - 1)

    # Loading in the background ----

    def _run(self, job, on_done):
        """Run a job in the background; a job asked for while one runs replaces
        any job waiting, and runs once the current one ends."""
        if self.thread is not None and self.thread.isRunning():
            self.pending = (job, on_done)
            return

        def done(result):
            self.thread = self.worker = None
            on_done(result)
            self._next()

        def failed(message):
            self.thread = self.worker = None
            self.segment_label.setText(f"<font color='#c0392b'>{message}</font>")
            self.loaded.emit()
            self._next()

        self.thread, self.worker = worker.start(job, self, done, failed, lambda text: None,
                                                lambda v, m: None)

    def _next(self):
        if self.pending is not None:
            job, on_done = self.pending
            self.pending = None
            QTimer.singleShot(0, lambda: self._run(job, on_done))

    def _load_segment(self, window_id):
        if window_id is None or self.all_segments is None:
            return
        segment = self.all_segments.set_index("window_id").loc[window_id]
        sr = self.project.sr or 1.0
        context = round(self.context.value() * sr)
        project = self.project
        self.segment_label.setText(f"<b>{window_id}</b>: reading its recording...")

        def job(w):
            imu = project.recording(segment.recording)
            pose = project.pose(segment.recording)
            return {"window_id": window_id, "segment": segment, "imu": imu, "pose": pose,
                    "context": context}

        def done(data):
            self.current = window_id
            self.data = data
            self.redraw()
            self.loaded.emit()

        self._run(job, done)

    # Drawing ----

    def redraw(self):
        """Draw the selected segment in the tab shown."""
        tab = self.tabs.currentIndex()
        if tab == 4:
            if not self.example_ids:
                self.show_examples()
            return
        if self.data is None:
            for plot in self.signal_plots:
                plot.clear()
            self.tilt.figure.clear()
            self.tilt.canvas.draw_idle()
            self.tilt.say("Select a segment in the table.")
            self.pose_view.figure.clear()
            self.pose_view.canvas.draw_idle()
            self.pose_view.say("Select a segment in the table.")
            self.features_table.setRowCount(0)
            self.segment_label.setText("No segment selected." if self.all_segments is not None
                                       else "No segments yet.")
            return
        s = self.data["segment"]
        cluster = ("" if s.cluster < -1 else " — outlier" if s.is_outlier else
                   f" — cluster {s.cluster}")
        position = ("" if pd.isna(s.get("row_start", np.nan)) else
                    f", rows {int(s.row_start):,}–{int(s.row_end):,} of the file")
        self.segment_label.setText(f"<b>{self.data['window_id']}</b>: {s.duration:.3f} s{cluster}"
                                   f"{position}" + (" (edge segment)" if s.edge else ""))
        [self._draw_signals, self._draw_tilt, self._draw_features, self._draw_pose][tab]()

    def _draw_signals(self):
        d = self.data
        s, imu = d["segment"], d["imu"]
        sr = self.project.sr or 1.0
        lo = max(0, int(s.iloc_start) - d["context"])
        hi = min(len(imu), int(s.iloc_end) + d["context"])
        t = (np.arange(lo, hi) - s.iloc_start) / sr
        others = self.all_segments[self.all_segments.recording == s.recording]
        bounds = others.iloc_start.to_numpy()
        bounds = bounds[(bounds > lo) & (bounds < hi)]
        for plot, (_, columns) in zip(self.signal_plots, SIGNALS):
            plot.clear()
            plot.addItem(pg.LinearRegionItem((0, (s.iloc_end - s.iloc_start) / sr), movable=False,
                                             brush=pg.mkBrush(255, 200, 0, 60), pen=pg.mkPen(None)))
            for b in bounds:
                plot.addItem(pg.InfiniteLine((b - s.iloc_start) / sr, pen=pg.mkPen("#888", width=1,
                                                                                    style=Qt.PenStyle.DashLine)))
            values = imu[columns].to_numpy()[lo:hi]
            for k, (column, color) in enumerate(zip(columns, COLORS)):
                plot.plot(t, values[:, k], pen=pg.mkPen(color, width=1), name=column)
        self.signal_plots[0].setXRange(t[0], t[-1], padding=0)

    def _draw_tilt(self):
        from imu_analysis import heading_vector
        from imu_analysis import sphere_plotting as sp

        d = self.data
        s, imu = d["segment"], d["imu"]
        rows = slice(int(s.iloc_start), int(s.iloc_end))
        g = imu[COL_ACC_G].to_numpy()[rows]
        g = g / np.linalg.norm(g, axis=1, keepdims=True)
        has_q = all(c in imu.columns for c in COL_QUAT)
        fig = self.tilt.figure
        fig.clear()
        ax3d = fig.add_subplot(1, 2, 1, projection="3d")
        ax3d.plot(*g.T, c="#8e44ad", lw=2, label="attitude (gravity)")
        if has_q:
            q = imu[COL_QUAT].to_numpy()[rows]
            heading = heading_vector(q[:, [3, 0, 1, 2]], first_sample_azimuth_zero=True)
            ax3d.plot(*heading.T, c="#e67e22", lw=2, label="heading")
        sp.plot_sphere_3d(radius=1.0, steps=30, fc="k", alpha=0.08, ax=ax3d)
        sp.plot_xyz_3d(ax=ax3d)
        sp.set_axes_equal_3d(ax3d)
        ax3d.axis("off")
        ax3d.legend(loc="upper left", fontsize=8)
        ax = fig.add_subplot(1, 2, 2)
        sp.sphere_map(ax)
        sp.plot_sphere_map_gradient(g, ax=ax, cmap="blend:#B878FF,#4A3066", linewidth=2)
        if has_q:
            sp.plot_sphere_map_gradient(heading, ax=ax, cmap="blend:#FF7000,#723100", linewidth=2)
        ax.set_title("Map of the sphere (light to dark: start to end)", fontsize=9)
        self.tilt.say("" if has_q else "No quaternions: attitude only.")
        self.tilt.canvas.draw_idle()

    def _draw_features(self):
        if self.data is None:
            return
        features = self.project.features
        wid = self.data["window_id"]
        self.features_table.setRowCount(0)
        if features is None or wid not in features.index:
            self.features_table.setRowCount(1)
            self.features_table.setItem(0, 0, QTableWidgetItem(
                "No features for this segment (edge segment, or features not computed)."))
            return
        if self.percentiles is None:
            numeric = features.select_dtypes("number")
            self.percentiles = {c: np.sort(numeric[c].to_numpy()) for c in numeric.columns}
        row = features.loc[wid]
        text = self.feature_search.text().strip().lower()
        names = [c for c in self.percentiles if text in c.lower()]
        self.features_table.setRowCount(len(names))
        for i, name in enumerate(names):
            value = float(row[name])
            sorted_values = self.percentiles[name]
            pct = 100 * np.searchsorted(sorted_values, value, side="left") / len(sorted_values)
            for j, item in enumerate((name, f"{value:.4g}", f"{pct:.0f}")):
                self.features_table.setItem(i, j, QTableWidgetItem(item))

    def _pose_text(self):
        folder = self.project.pose_folder
        if folder is None:
            return "No pose folder."
        return f"Pose from <b>{folder}</b>."

    def _draw_pose(self):
        from dissect.skeleton import plot_skeleton_gradient_timeseries

        d = self.data
        s, pose = d["segment"], d["pose"]
        fig = self.pose_view.figure
        fig.clear()
        self.pose_label.setText(self._pose_text())
        if self.project.pose_folder is None:
            self.pose_view.say("Choose a pose folder to see the pose of the animal.")
        elif "counter_start" not in s or pd.isna(s.counter_start):
            self.pose_view.say("The recording has no counter: its segments cannot be linked to "
                               "the video frames.")
        elif pose.empty:
            self.pose_view.say(f"No pose file for {pose_files.recording_of(s.recording)} in the "
                               "pose folder.")
        else:
            frames = pose_files.segment_pose(pose, s.counter_start, s.counter_end)
            if frames.empty:
                self.pose_view.say("No video frame during this segment.")
            else:
                ax = fig.add_subplot(1, 1, 1, projection="3d")
                plot_skeleton_gradient_timeseries(frames, ax=ax)
                ax.set_title(f"{len(frames)} video frames (light to dark: start to end)",
                             fontsize=9)
                ax.set_axis_off()
                self.pose_view.say("")
        self.pose_view.canvas.draw_idle()

    def choose_pose_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Choose the folder of the pose files")
        if folder:
            self.project.set_pose_folder(folder)

    # Examples of a cluster ----

    def show_examples(self, new=False):
        if self.all_segments is None or self.example_cluster.count() == 0:
            self.example_plots.clear()
            self.examples_label.setText("No clusters yet: run the pipeline with clusters.")
            return
        cluster = int(self.example_cluster.currentText())
        members = self.all_segments[(self.all_segments.cluster == cluster)]
        if new or not self.example_ids or self.example_ids[0][1] != cluster:
            pick = self.rng.choice(len(members), size=min(N_EXAMPLES, len(members)), replace=False)
            chosen = members.iloc[np.sort(pick)]
        else:
            chosen = members.set_index("window_id").loc[[w for w, _ in self.example_ids]].reset_index()
        project = self.project
        self.examples_label.setText(f"Cluster {cluster}: {len(members):,} segments; reading "
                                    f"{len(chosen)} examples...")

        def job(w):
            out = []
            for s in chosen.itertuples():
                imu = project.recording(s.recording)
                out.append((s.window_id, s.recording, s.start_s,
                            imu[COL_GYR].to_numpy()[s.iloc_start:s.iloc_end]))
            return out

        def done(examples):
            self._draw_examples(cluster, len(members), examples)
            self.loaded.emit()

        self._run(job, done)

    def _draw_examples(self, cluster, n_members, examples):
        self.example_plots.clear()
        self.example_ids = [(wid, cluster) for wid, *_ in examples]
        self.example_items = {}
        sr = self.project.sr or 1.0
        ncol = 3
        several = len({name for _, name, _, _ in examples}) > 1
        for k, (wid, name, start, gyr) in enumerate(examples):
            plot = self.example_plots.addPlot(row=k // ncol, col=k % ncol)
            where = (name[-24:] + ", " if several else "") + f"at {start:.1f} s"
            plot.setTitle(f"{where} · {len(gyr) / sr:.2f} s", size="8pt")
            t = np.arange(len(gyr)) / sr
            for j, color in enumerate(COLORS):
                plot.plot(t, gyr[:, j], pen=pg.mkPen(color, width=1))
            plot.hideButtons()
            self.example_items[plot] = wid
        self.examples_label.setText(f"Cluster {cluster}: {n_members:,} segments. Angular "
                                    "velocity (x, y, z) of each example; click one to select it.")

    def _example_clicked(self, event):
        for plot, wid in getattr(self, "example_items", {}).items():
            if plot.sceneBoundingRect().contains(event.scenePos()):
                self.select(wid)
                self.tabs.setCurrentIndex(0)
                return
