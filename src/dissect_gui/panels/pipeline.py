"""Pipeline panel: choose a folder of recordings, run the pipeline, save the results."""
import time
from pathlib import Path

from dissect import batch
from dissect import clustering as cl
from dissect import recordings as rec
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from dissect_gui import data, pipeline, worker

MB = 1024 * 1024
FILE_TYPE_LABELS = {
    "csv": "CSV (.csv)",
    "txt": "Text (.txt, .tsv, .dat)",
    "parquet": "Parquet (.parquet)",
    "pickle": "Pickle (.pkl, .pickle)",
}
COLUMNS_HELP = (
    "Each file: one row per sample, with a time column in seconds (time, t or timestamp; "
    "otherwise give the sampling rate: the time then comes from a counter column, or the row "
    "number), the acceleration ax, ay, az (g), the angular velocity gx, gy, gz or wx, wy, wz "
    "(degrees/s), and the gravitational acceleration aGx, aGy, aGz or ax_G... (g) or the "
    "quaternions qw, qx, qy, qz (head frame into Earth frame, z up, qw the scalar). Upper or "
    "lower case, with or without _ or -. The attitude must be estimated beforehand."
)
TABLE_COLUMNS = ["Recording", "Samples", "Minutes", "Hz", "Time from", "Filled", "Quaternions",
                 "Problem"]


class PipelinePanel(QWidget):
    """Choose a folder of recordings (or the example data), segment them all
    with one model, compute the features and the clusters, save the results."""

    title = "Pipeline"
    finished = Signal(bool)  # emitted when a run or a loading ends (True: success)

    def __init__(self, project, parent=None):
        super().__init__(parent)
        self.project = project
        self.thread = self.worker = None
        self.article_models = {}  # the article's clustering, per set of features, built once
        self.last_settings = None

        controls = QWidget()
        column = QVBoxLayout(controls)
        column.addWidget(self._recordings_box())
        column.addWidget(self._segmentation_box())
        column.addWidget(self._features_box())
        column.addWidget(self._clusters_box())
        column.addLayout(self._run_buttons())
        column.addStretch()
        scroll = QScrollArea()
        scroll.setWidget(controls)
        scroll.setWidgetResizable(True)

        self.table = QTableWidget(0, len(TABLE_COLUMNS))
        self.table.setHorizontalHeaderLabels(TABLE_COLUMNS)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(len(TABLE_COLUMNS) - 1,
                                                           QHeaderView.ResizeMode.Stretch)
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setRange(0, 1)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setPlaceholderText("The steps of the pipeline are reported here.")
        right = QSplitter(Qt.Orientation.Vertical)
        table_side = QWidget()
        table_layout = QVBoxLayout(table_side)
        table_layout.addWidget(QLabel("<b>Recordings</b>"))
        table_layout.addWidget(self.table)
        log_side = QWidget()
        log_layout = QVBoxLayout(log_side)
        log_layout.addWidget(QLabel("<b>Log</b>"))
        log_layout.addWidget(self.progress)
        log_layout.addWidget(self.log_view)
        right.addWidget(table_side)
        right.addWidget(log_side)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(scroll)
        splitter.addWidget(right)
        splitter.setSizes([520, 680])
        layout = QVBoxLayout(self)
        layout.addWidget(splitter)

        project.recordings_changed.connect(self.show_recordings)
        project.segments_changed.connect(self.update_state)
        self.show_recordings()

    # Building the panel ----

    def _recordings_box(self):
        box = QGroupBox("1. Recordings")
        self.file_type = QComboBox()
        for key, label in FILE_TYPE_LABELS.items():
            self.file_type.addItem(label, key)
        self.file_type.setToolTip("The folder and its subfolders are searched for files of this "
                                  "type. A pickle can run code when it is read: open only your "
                                  "own files.")
        self.folder_button = QPushButton("Choose a folder...")
        self.folder_button.clicked.connect(self.choose_folder)
        self.example_button = QPushButton("Example recording")
        self.example_button.setToolTip("The example recording of DISSeCT-imu-python "
                                       "(39 min at 300 Hz), downloaded the first time.")
        self.example_button.clicked.connect(self.open_example)
        buttons = QHBoxLayout()
        buttons.addWidget(self.folder_button)
        buttons.addWidget(self.example_button)
        self.recordings_label = QLabel()
        self.recordings_label.setWordWrap(True)
        help_label = QLabel(f"<small>{COLUMNS_HELP}</small>")
        help_label.setWordWrap(True)
        self.no_time = QCheckBox("Files without a time column, sampled at")
        self.no_time.setToolTip("The time is then built from a sample counter (counter, count, "
                                "sample_index...), which shows the samples lost, or from the row "
                                "number. Files with a time column use it.")
        self.sr = QDoubleSpinBox(decimals=2, minimum=1, maximum=100000, value=300.0, suffix=" Hz")
        self.sr.setEnabled(False)
        self.no_time.toggled.connect(self.sr.setEnabled)
        sr_row = QHBoxLayout()
        sr_row.addWidget(self.no_time)
        sr_row.addWidget(self.sr)
        sr_row.addStretch()
        self.max_fill = QSpinBox(minimum=0, maximum=10000, value=rec.MAX_FILL, suffix=" samples")
        self.max_fill.setToolTip("Missing samples are interpolated (linearly, the quaternions "
                                 "along the shortest rotation), up to this many in a row.")
        self.split = QCheckBox("Split a recording at a longer gap (otherwise reject it)")
        self.split.setChecked(True)
        self.split.setToolTip("Each part (<recording>-part1, -part2...) is checked and segmented "
                              "on its own: nothing is invented across the gap.")
        form = QFormLayout(box)
        form.addRow("Files", self.file_type)
        form.addRow(sr_row)
        form.addRow("Fill gaps of up to", self.max_fill)
        form.addRow(self.split)
        form.addRow(buttons)
        form.addRow(self.recordings_label)
        form.addRow(help_label)
        return box

    def _segmentation_box(self):
        box = QGroupBox("2. Segmentation")
        p = pipeline.SEGMENTATION
        self.pen = QDoubleSpinBox(decimals=2, minimum=0.01, maximum=1e6, value=p["pen"])
        self.pen.setToolTip("The larger, the fewer change points.")
        self.min_size = QSpinBox(minimum=2, maximum=100000, value=p["min_size"], suffix=" samples")
        self.chunk = QSpinBox(minimum=100, maximum=10_000_000, value=p["n_points_chunk"],
                              singleStep=1000, suffix=" samples")
        self.chunk.setToolTip("Each recording is cut in chunks of this length, processed in "
                              "parallel; the end of a chunk is not a change point.")
        self.n_jobs = QSpinBox(minimum=1, maximum=pipeline.n_cores(), value=pipeline.n_cores(),
                               suffix=f" of {pipeline.n_cores()}")
        self.n_jobs.setToolTip("Processes used for the change points (chunks of all the "
                               "recordings) and the features (one recording per process).")
        note = QLabel("<small>Kernel change point detection (Gaussian kernel). The z-scores and "
                      "the kernel bandwidth are computed once over all the accepted recordings, "
                      "and the same model segments each of them. The first and last segments of "
                      "a recording, cut by its limits, are discarded.</small>")
        note.setWordWrap(True)
        form = QFormLayout(box)
        form.addRow(note)
        form.addRow("Penalty", self.pen)
        form.addRow("Minimum segment", self.min_size)
        form.addRow("Chunks of", self.chunk)
        form.addRow("Processes", self.n_jobs)
        return box

    def _features_box(self):
        box = QGroupBox("3. Features")
        self.kinematic = QCheckBox("Kinematic features (198, or 192 without the heading)")
        self.kinematic.setChecked(True)
        self.time_frequency = QCheckBox("Time-frequency features (42, wavelet transform of the article)")
        self.time_frequency.setChecked(True)
        self.quaternions = QCheckBox("Heading features from the quaternions (6)")
        self.quaternions.setChecked(True)
        self.quaternions.setToolTip("Only if every accepted recording has quaternions; otherwise "
                                    "all the recordings get the 192 kinematic features that need "
                                    "only the gravitational acceleration.")
        self.kinematic.toggled.connect(lambda on: self.update_state())
        layout = QVBoxLayout(box)
        layout.addWidget(self.kinematic)
        layout.addWidget(self.quaternions)
        layout.addWidget(self.time_frequency)
        return box

    def _clusters_box(self):
        box = QGroupBox("4. Clusters")
        self.article_clusters = QRadioButton("Clusters of the article")
        self.article_clusters.setChecked(True)
        self.article_clusters.setToolTip("Its mixture, rebuilt from its summary table in the space "
                                         "of the features computed; needs both groups of features "
                                         "and downloads the article's features once.")
        self.new_clusters = QRadioButton("A new mixture, fitted on all the segments:")
        self.n_clusters = QSpinBox(minimum=2, maximum=200, value=48, suffix=" clusters")
        self.n_clusters.setEnabled(False)
        self.new_clusters.toggled.connect(self.n_clusters.setEnabled)
        self.no_clusters = QRadioButton("None")
        group = QButtonGroup(box)
        for button in (self.article_clusters, self.new_clusters, self.no_clusters):
            group.addButton(button)
        new_row = QHBoxLayout()
        new_row.addWidget(self.new_clusters)
        new_row.addWidget(self.n_clusters)
        new_row.addStretch()
        self.umap = QCheckBox("UMAP map of the segments (about a minute per 3000 segments)")
        self.umap.setChecked(True)
        self.no_clusters.toggled.connect(lambda on: self.umap.setEnabled(not on))
        self.download_label = QLabel()
        self.download_label.setWordWrap(True)
        layout = QVBoxLayout(box)
        layout.addWidget(self.article_clusters)
        layout.addWidget(self.download_label)
        layout.addLayout(new_row)
        layout.addWidget(self.no_clusters)
        layout.addWidget(self.umap)
        return box

    def _run_buttons(self):
        self.run_button = QPushButton("Run")
        self.run_button.clicked.connect(self.run)
        self.stop_button = QPushButton("Stop")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.stop)
        self.save_button = QPushButton("Save the results...")
        self.save_button.setEnabled(False)
        self.save_button.clicked.connect(self.choose_save_folder)
        row = QHBoxLayout()
        for button in (self.run_button, self.stop_button, self.save_button):
            row.addWidget(button)
        return row

    # State ----

    def show_recordings(self):
        """Fill the table of recordings and the summary line."""
        table = self.project.recordings
        self.table.setRowCount(0 if table is None else len(table))
        if table is None:
            self.recordings_label.setText("No recordings.")
        else:
            red = QColor("#c0392b")
            for i, row in enumerate(table.itertuples()):
                cells = [row.recording, f"{row.samples:,}",
                         "" if row.duration_s != row.duration_s else f"{row.duration_s / 60:.1f}",
                         "" if row.sr != row.sr else f"{row.sr:.4g}",
                         row.time_from, f"{row.filled:,}" if row.filled else "",
                         "yes" if row.quaternions else "no", row.problem]
                for j, text in enumerate(cells):
                    item = QTableWidgetItem(text)
                    if not row.ok:
                        item.setForeground(red)
                    if j == len(cells) - 1:
                        item.setToolTip(text)
                    self.table.setItem(i, j, item)
            self.table.resizeColumnsToContents()
            ok = self.project.accepted()
            files = table.path.nunique()
            split = table.loc[table.part > 1, "path"].nunique()
            text = (f"<b>{self.project.folder}</b>: {files} files"
                    + (f" ({split} split at long gaps, {len(table)} recordings)" if split else "")
                    + f", {len(ok)} accepted")
            if len(ok):
                text += (f", {ok.duration_s.sum() / 60:.1f} min at {self.project.sr:g} Hz"
                         f"; quaternions in {int(ok.quaternions.sum())} of {len(ok)}")
                filled = int(ok.filled.sum())
                text += (f"; {filled:,} missing samples filled "
                         f"({filled / ok.samples.sum():.2%})." if filled else ".")
            else:
                text += "."
            if len(ok) < len(table):
                text += " <font color='#c0392b'>Rejected files are shown in red.</font>"
            self.recordings_label.setText(text)
        self.update_state()

    def all_quaternions(self):
        ok = self.project.accepted()
        return ok is not None and len(ok) > 0 and bool(ok.quaternions.all())

    def update_state(self):
        running = self.thread is not None and self.thread.isRunning()
        ok = self.project.accepted()
        ready = ok is not None and len(ok) > 0
        self.quaternions.setEnabled(self.kinematic.isChecked() and self.all_quaternions())
        self.quaternions.setText("Heading features from the quaternions (6)" + (
            "" if not ready or self.all_quaternions() else
            ": not every recording has quaternions"))
        size = (data.missing_size(["features", "summary_table"])
                if not self.article_models else 0)
        self.download_label.setText(f"<i>Downloads the article's features once "
                                    f"({size / MB:.0f} MB).</i>" if size else "")
        for widget in (self.folder_button, self.example_button, self.file_type, self.no_time,
                       self.max_fill, self.split):
            widget.setEnabled(not running)
        self.run_button.setEnabled(not running and ready)
        self.stop_button.setEnabled(running)
        self.save_button.setEnabled(not running and self.project.segments is not None)

    def log(self, text):
        self.log_view.appendPlainText(f"{time.strftime('%H:%M:%S')}  {text}")

    def set_progress(self, value, maximum):
        self.progress.setRange(0, maximum)
        self.progress.setValue(value)

    def _start(self, job, on_done):
        # The job is over before its callback runs, which may start another job
        def done(result):
            self.thread = self.worker = None
            self.progress.setRange(0, 1)
            self.progress.setValue(1)
            on_done(result)
            self.update_state()
            if self.thread is None:  # no job started by on_done
                self.finished.emit(True)

        def failed(message):
            self.thread = self.worker = None
            self.progress.setRange(0, 1)
            self.progress.setValue(0)
            self.log(message)
            self.update_state()
            self.finished.emit(False)

        self.thread, self.worker = worker.start(job, self, done, failed, self.log, self.set_progress)
        self.update_state()

    def stop(self):
        if self.worker is not None:
            self.worker.cancel()
            self.log("Stopping after the current step...")

    # 1. Finding and checking the recordings ----

    def choose_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Choose the folder of the recordings")
        if folder:
            self.open_folder(folder)

    def open_folder(self, folder, file_type=None):
        """Find the files of the chosen type in the folder and check them."""
        folder = Path(folder)
        if file_type is not None:
            self.file_type.setCurrentIndex(self.file_type.findData(file_type))
        file_type = self.file_type.currentData()
        min_samples = 3 * self.min_size.value()
        options = self.read_options()

        def job(w):
            w.busy()
            w.say(f"Searching {folder} for {FILE_TYPE_LABELS[file_type]} files...")
            paths = rec.find_files(folder, file_type)
            w.say(f"{len(paths)} files found; checking them...")
            return rec.check_recordings(paths, folder, min_samples=min_samples,
                                        progress=lambda i, n: (w.progress.emit(i, n), w.check()),
                                        **options)

        self._start(job, lambda table: self._checked(table, folder, file_type, options))

    def read_options(self):
        """How to read the recordings: sr (files without a time column), max_fill, split."""
        return {"sr": self.sr.value() if self.no_time.isChecked() else None,
                "max_fill": self.max_fill.value(), "split": self.split.isChecked()}

    def open_example(self):
        """The example recording, laid out as the EBRAINS files (a counter, no time
        column: read at 300 Hz), with its pose."""
        def job(w):
            if data.local_path("example_imu") is None:
                w.say("Downloading the example recording (62 MB)...")
            else:
                w.busy()
            folder = data.example_folder(w.bytes)
            if data.local_path("example_pose") is None:
                w.say("Downloading its pose (23 MB)...")
            return folder, data.example_pose_folder(w.bytes)

        def opened(folders):
            folder, pose_folder = folders
            self.no_time.setChecked(True)
            self.sr.setValue(300.0)
            self.project.set_pose_folder(pose_folder)
            self.open_folder(folder, "parquet")

        self._start(job, opened)

    def _checked(self, table, folder, file_type, options):
        self.last_settings = None
        self.project.set_recordings(table, folder=str(folder), file_type=file_type,
                                    read_options=options)
        bad = table[~table.ok]
        self.log(f"{len(table) - len(bad)} of {len(table)} recordings accepted.")
        for name in table.loc[table.part > 1, "recording"].str.replace(r"-part\d+$", "", regex=True).unique():
            self.log(f"  {name}: split at a long gap.")
        for row in bad.itertuples():
            self.log(f"  Rejected {row.recording}: {row.problem}")

    # 2-4. Running ----

    def settings(self):
        """The choices of the panel, read before the run starts."""
        clusters = ("article" if self.article_clusters.isChecked() else
                    "new" if self.new_clusters.isChecked() else None)
        ok = self.project.accepted()
        return {
            "folder": self.project.folder,
            "file_type": self.project.file_type,
            "recordings": ok.recording.tolist(),
            "sr": self.project.sr,
            "read_options": dict(self.project.read_options),
            "segmentation": {"pen": self.pen.value(), "min_size": self.min_size.value(),
                             "n_points_chunk": self.chunk.value()},
            "n_jobs": self.n_jobs.value(),
            "kinematic": self.kinematic.isChecked(),
            "time_frequency": self.time_frequency.isChecked(),
            "quaternions": (self.kinematic.isChecked() and self.quaternions.isChecked()
                            and self.all_quaternions()),
            "clusters": clusters,
            "n_clusters": self.n_clusters.value() if clusters == "new" else None,
            "umap": clusters is not None and self.umap.isChecked(),
        }

    def run(self):
        s = self.settings()
        any_features = s["kinematic"] or s["time_frequency"]
        if s["clusters"] and not any_features:
            self.log("Choose at least one group of features.")
            return
        if s["clusters"] == "article" and not (s["kinematic"] and s["time_frequency"]):
            self.log("The clusters of the article need both groups of features.")
            return
        ok = self.project.accepted()
        paths, names, sizes = ok.path.tolist(), ok.recording.tolist(), ok.samples.tolist()
        parts = ok.part.tolist()
        options = s["read_options"]
        models = dict(self.article_models)
        sr = s["sr"]

        def job(w):
            def progress(done, total):
                w.check()  # Stop: raises Cancelled, which ends the pool
                w.progress.emit(done, total or 0)

            result = {"settings": s}
            w.say(f"Shared segmentation model over {len(paths)} recordings...")
            model = batch.fit_shared_model(paths, progress=progress, read_options=options,
                                           parts=parts)
            s["model"] = model
            w.say(f"Kernel bandwidth (gamma): {model['gamma']:.6g}.")
            w.say("Detecting the change points...")
            chpts, positions = batch.segment_recordings(
                paths, model, n_jobs=s["n_jobs"], sizes=sizes, progress=progress,
                read_options=options, parts=parts, return_positions=True, **s["segmentation"])
            segments = batch.segments_table(names, chpts, sr, positions)
            result.update(segments=segments, model=model)
            kept = int((~segments.edge).sum())
            w.say(f"{len(segments)} segments, {kept} kept ({len(segments) - kept} at the "
                  "edges of the recordings).")
            if not any_features:
                return result
            w.say("Computing the features...")
            features = batch.compute_features_recordings(
                paths, chpts, names, sr, s["kinematic"], s["time_frequency"], s["quaternions"],
                n_jobs=s["n_jobs"], progress=progress, read_options=options, parts=parts)
            if features is None:
                w.say("No segment to describe.")
                return result
            w.say(f"{features.shape[1]} features per segment.")
            result["features"] = features
            if s["clusters"] == "article":
                key = tuple(features.columns)
                if key not in models:
                    size = data.missing_size(["features", "summary_table"])
                    w.busy()
                    w.say("Loading the clustering of the article"
                          + (f" (downloading {size / MB:.0f} MB)..." if size else "..."))
                    models[key] = pipeline.article_model(features.columns, w.bytes)
                    result["article_model"] = (key, models[key])
                model_a = models[key]
                if len(model_a.columns) < 240:
                    w.say(f"The article's mixture rebuilt on its {len(model_a.columns)} features "
                          "also computed here.")
                w.busy()
                w.say("Assigning the segments to the clusters of the article...")
                summary, Z = cl.assign_to_article(features, model_a)
            elif s["clusters"] == "new":
                w.busy()
                w.say(f"Fitting a mixture of {s['n_clusters']} Gaussians...")
                summary, Z = pipeline.fit_clusters(features, s["n_clusters"])
            else:
                return result
            n_out = int(summary.is_outlier.sum())
            w.say(f"{len(summary) - n_out} segments in "
                  f"{summary.cluster[summary.cluster >= 0].nunique()} clusters, {n_out} outliers.")
            if s["umap"]:
                w.busy()
                w.say("Computing the UMAP map...")
                summary = pipeline.add_umap(summary, Z)
            result["summary"] = summary
            return result

        self.log(f"Running the pipeline on {len(paths)} recordings.")
        self._start(job, self._ran)

    def _ran(self, result):
        project = self.project
        if "article_model" in result:
            key, model = result["article_model"]
            self.article_models[key] = model
        project.set_segments(result["segments"], result["model"])
        if "features" in result:
            project.set_features(result["features"])
        if "summary" in result:
            project.set_clusters(result["summary"])
        self.last_settings = result["settings"]
        self.log("Done.")

    # 5. Saving ----

    def choose_save_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Save the results in a folder")
        if folder:
            self.save(folder)

    def save(self, folder):
        from dissect_gui.app import versions

        p = self.project
        settings = {**(self.last_settings or {}), "versions": versions()}
        written = pipeline.save_results(folder, recordings=p.recordings, segments=p.segments,
                                        features=p.features, summary=p.summary, settings=settings)
        self.log("Saved: " + ", ".join(path.name for path in written) + f" in {folder}")
        return written
