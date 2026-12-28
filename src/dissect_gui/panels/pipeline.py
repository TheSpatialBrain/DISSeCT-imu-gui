"""Pipeline panel: open a recording, run the pipeline, save the results."""
import time
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from dissect_gui import data, pipeline, worker

MB = 1024 * 1024


class PipelinePanel(QWidget):
    """Open a recording (or the example data), run the segmentation, the
    features and the clustering, and save the results."""

    title = "Pipeline"
    finished = Signal(bool)  # emitted when a run or a loading ends (True: success)

    def __init__(self, project, parent=None):
        super().__init__(parent)
        self.project = project
        self.thread = self.worker = None
        self.article_model = None  # loaded once, the first time it is needed
        self.raw = None            # the recording as read, before the attitude (if estimated)
        self.is_example = False
        self.last_settings = None

        controls = QWidget()
        column = QVBoxLayout(controls)
        column.addWidget(self._recording_box())
        column.addWidget(self._segmentation_box())
        column.addWidget(self._features_box())
        column.addWidget(self._clusters_box())
        column.addLayout(self._run_buttons())
        column.addStretch()
        scroll = QScrollArea()
        scroll.setWidget(controls)
        scroll.setWidgetResizable(True)

        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setRange(0, 1)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setPlaceholderText("The steps of the pipeline are reported here.")
        log_side = QWidget()
        log_layout = QVBoxLayout(log_side)
        log_layout.addWidget(QLabel("<b>Log</b>"))
        log_layout.addWidget(self.progress)
        log_layout.addWidget(self.log_view)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(scroll)
        splitter.addWidget(log_side)
        splitter.setSizes([520, 680])
        layout = QVBoxLayout(self)
        layout.addWidget(splitter)

        project.imu_changed.connect(self.update_state)
        self.update_state()

    # Building the panel ----

    def _recording_box(self):
        box = QGroupBox("1. Recording")
        self.open_button = QPushButton("Open a file...")
        self.open_button.clicked.connect(self.choose_file)
        self.example_button = QPushButton("Example recording")
        self.example_button.setToolTip("The example recording of DISSeCT-imu-python "
                                       "(39 min at 300 Hz), downloaded the first time.")
        self.example_button.clicked.connect(self.open_example)
        buttons = QHBoxLayout()
        buttons.addWidget(self.open_button)
        buttons.addWidget(self.example_button)
        self.recording_label = QLabel()
        self.recording_label.setWordWrap(True)
        self.sr = QDoubleSpinBox(decimals=1, minimum=1, maximum=100000, value=300.0, suffix=" Hz")
        self.attitude = QCheckBox("Estimate the attitude (EKF of IMU-analysis, as in notebook 00)")
        self.attitude.setToolTip("For a recording with only the accelerometer (ax, ay, az, in g) "
                                 "and the gyroscope (gx, gy, gz, in degrees/s), aligned to the "
                                 "head frame, offsets removed.")
        form = QFormLayout(box)
        form.addRow(buttons)
        form.addRow(self.recording_label)
        form.addRow("Sampling rate", self.sr)
        form.addRow(self.attitude)
        return box

    def _segmentation_box(self):
        box = QGroupBox("2. Segmentation")
        self.detect = QRadioButton("Detect the change points (kernel change point detection)")
        self.detect.setChecked(True)
        self.article_segments = QRadioButton("Segmentation of the article (example recording only)")
        group = QButtonGroup(box)
        group.addButton(self.detect)
        group.addButton(self.article_segments)
        p = pipeline.SEGMENTATION
        self.pen = QDoubleSpinBox(decimals=2, minimum=0.01, maximum=1e6, value=p["pen"])
        self.pen.setToolTip("The larger, the fewer change points.")
        self.min_size = QSpinBox(minimum=2, maximum=100000, value=p["min_size"], suffix=" samples")
        self.chunk = QSpinBox(minimum=100, maximum=10_000_000, value=p["n_points_chunk"],
                              singleStep=1000, suffix=" samples")
        self.chunk.setToolTip("The recording is processed in chunks of this length.")
        self.auto_gamma = QCheckBox("estimate (median heuristic)")
        self.auto_gamma.setChecked(True)
        self.gamma = QDoubleSpinBox(decimals=6, minimum=1e-6, maximum=1e6, value=0.119209)
        self.gamma.setEnabled(False)
        self.auto_gamma.toggled.connect(lambda on: self.gamma.setEnabled(not on))
        gamma_row = QHBoxLayout()
        gamma_row.addWidget(self.gamma)
        gamma_row.addWidget(self.auto_gamma)
        form = QFormLayout(box)
        form.addRow(self.detect)
        form.addRow("Penalty", self.pen)
        form.addRow("Minimum segment", self.min_size)
        form.addRow("Chunks of", self.chunk)
        form.addRow("Kernel bandwidth (gamma)", gamma_row)
        form.addRow(self.article_segments)
        for widget in (self.pen, self.min_size, self.chunk, self.auto_gamma):
            self.detect.toggled.connect(widget.setEnabled)
        self.detect.toggled.connect(lambda on: self.gamma.setEnabled(on and not self.auto_gamma.isChecked()))
        return box

    def _features_box(self):
        box = QGroupBox("3. Features")
        self.kinematic = QCheckBox("Kinematic features (198)")
        self.kinematic.setChecked(True)
        self.time_frequency = QCheckBox("Time-frequency features (42, wavelet transform of the article)")
        self.time_frequency.setChecked(True)
        layout = QVBoxLayout(box)
        layout.addWidget(self.kinematic)
        layout.addWidget(self.time_frequency)
        return box

    def _clusters_box(self):
        box = QGroupBox("4. Clusters")
        self.article_clusters = QRadioButton("Clusters of the article")
        self.article_clusters.setChecked(True)
        self.article_clusters.setToolTip("Its mixture, rebuilt from its summary table; needs both "
                                         "groups of features and downloads its features once.")
        self.new_clusters = QRadioButton("A new mixture, fitted on this recording:")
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
        self.umap = QCheckBox("UMAP map of the segments (about a minute)")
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

    def update_state(self):
        imu = self.raw  # the recording as read: decides whether the attitude is estimated
        running = self.thread is not None and self.thread.isRunning()
        if imu is None or self.project.imu is None:
            self.recording_label.setText("No recording.")
            state = None
        else:
            state, missing = pipeline.recording_state(imu)
            text = (f"<b>{self.project.source}</b>: {len(imu):,} samples, "
                    f"{len(imu) / self.sr.value() / 60:.1f} min. ")
            if state == "ready":
                text += "Preprocessed (attitude included)."
            elif state == "raw":
                text += "Raw accelerometer and gyroscope: the attitude will be estimated."
            else:
                text += "<font color='red'>Missing columns: " + ", ".join(missing) + "</font>"
            self.recording_label.setText(text)
        self.attitude.setChecked(state == "raw")
        self.attitude.setEnabled(False)
        self.article_segments.setEnabled(self.is_example)
        if not self.is_example and self.article_segments.isChecked():
            self.detect.setChecked(True)
        size = data.missing_size(["features", "summary_table"]) if self.article_model is None else 0
        self.download_label.setText(f"<i>Downloads the article's features once ({size / MB:.0f} MB).</i>"
                                    if size else "")
        for widget in (self.open_button, self.example_button):
            widget.setEnabled(not running)
        self.run_button.setEnabled(not running and state in ("ready", "raw"))
        self.stop_button.setEnabled(running)
        self.save_button.setEnabled(not running and self.project.chpt is not None)

    def log(self, text):
        self.log_view.appendPlainText(f"{time.strftime('%H:%M:%S')}  {text}")

    def set_progress(self, value, maximum):
        self.progress.setRange(0, maximum)
        self.progress.setValue(value)

    def _start(self, job, on_done):
        def done(result):
            self.progress.setRange(0, 1)
            self.progress.setValue(1)
            on_done(result)
            self.thread = self.worker = None
            self.update_state()
            self.finished.emit(True)

        def failed(message):
            self.progress.setRange(0, 1)
            self.progress.setValue(0)
            self.log(message)
            self.thread = self.worker = None
            self.update_state()
            self.finished.emit(False)

        self.thread, self.worker = worker.start(job, self, done, failed, self.log, self.set_progress)
        self.update_state()

    def stop(self):
        if self.worker is not None:
            self.worker.cancel()
            self.log("Stopping after the current step...")

    # 1. Opening a recording ----

    def choose_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open a recording", "",
                                              "Recordings (*.parquet *.csv *.txt *.tsv)")
        if path:
            self.open_file(path)

    def open_file(self, path):
        path = Path(path)

        def job(w):
            w.busy()
            w.say(f"Reading {path.name}...")
            return pipeline.read_recording(path)

        self._start(job, lambda imu: self._loaded(imu, path.name, example=False))

    def open_example(self):
        def job(w):
            if data.local_path("example_imu") is None:
                w.say("Downloading the example recording (62 MB)...")
            else:
                w.busy()
            imu = data.read("example_imu", w.bytes)
            w.say("Example recording read.")
            return imu

        self._start(job, lambda imu: self._loaded(imu, data.EXAMPLE_RECORDING, example=True))

    def _loaded(self, imu, source, example):
        self.is_example = example
        self.raw = imu
        self.last_settings = None
        self.project.set_imu(imu, source=source, sr=self.sr.value())
        state, _ = pipeline.recording_state(imu)
        self.log(f"{source}: {len(imu):,} samples ({state}).")

    # 2-4. Running ----

    def settings(self):
        """The choices of the panel, read before the run starts."""
        clusters = ("article" if self.article_clusters.isChecked() else
                    "new" if self.new_clusters.isChecked() else None)
        return {
            "source": self.project.source,
            "sr": self.sr.value(),
            "estimate_attitude": self.attitude.isChecked(),
            "segmentation": "article" if self.article_segments.isChecked() else {
                "pen": self.pen.value(), "min_size": self.min_size.value(),
                "n_points_chunk": self.chunk.value(),
                "gamma": None if self.auto_gamma.isChecked() else self.gamma.value()},
            "features": {"kinematic": self.kinematic.isChecked(),
                         "time_frequency": self.time_frequency.isChecked()},
            "clusters": clusters,
            "n_clusters": self.n_clusters.value() if clusters == "new" else None,
            "umap": clusters is not None and self.umap.isChecked(),
        }

    def run(self):
        s = self.settings()
        if s["clusters"] and not any(s["features"].values()):
            self.log("Choose at least one group of features.")
            return
        if s["clusters"] == "article" and not all(s["features"].values()):
            self.log("The clusters of the article need both groups of features.")
            return
        imu, sr, model = self.raw, s["sr"], self.article_model

        def job(w):
            nonlocal model
            result = {"settings": s}
            current = imu
            if s["estimate_attitude"]:
                w.busy()
                w.say("Estimating the attitude (EKF)...")
                current = pipeline.estimate_attitude(current, sr)
                result["imu"] = current
            w.busy()
            if s["segmentation"] == "article":
                w.say("Segmentation of the article.")
                chpt = pipeline.article_segmentation(w.bytes)
            else:
                w.say("Detecting the change points...")
                chpt, gamma = pipeline.segment(current, **s["segmentation"])
                result["gamma"] = gamma
                s["segmentation"] = {**s["segmentation"], "gamma": gamma}
            w.say(f"{len(chpt)} segments.")
            result["chpt"] = chpt
            if not any(s["features"].values()):
                return result
            w.busy()
            w.say("Computing the features...")
            features = pipeline.compute_features(current, chpt, sr, name=s["source"] or "recording",
                                                 **s["features"])
            w.say(f"{features.shape[1]} features per segment.")
            result["features"] = features
            if s["clusters"] == "article":
                if model is None:
                    size = data.missing_size(["features", "summary_table"])
                    w.say("Loading the clustering of the article"
                          + (f" (downloading {size / MB:.0f} MB)..." if size else "..."))
                    model = pipeline.ArticleModel.load(w.bytes)
                    result["article_model"] = model
                w.busy()
                w.say("Assigning the segments to the clusters of the article...")
                summary, Z = pipeline.assign_to_article(features, model)
            elif s["clusters"] == "new":
                w.say(f"Fitting a mixture of {s['n_clusters']} Gaussians...")
                summary, Z = pipeline.fit_clusters(features, s["n_clusters"])
            else:
                return result
            n_out = int(summary.is_outlier.sum())
            w.say(f"{len(summary) - n_out} segments in {summary.cluster[summary.cluster >= 0].nunique()} "
                  f"clusters, {n_out} outliers.")
            if s["umap"]:
                w.say("Computing the UMAP map...")
                summary = pipeline.add_umap(summary, Z)
            result["summary"] = summary
            return result

        self.log("Running the pipeline.")
        self._start(job, self._ran)

    def _ran(self, result):
        project = self.project
        if "article_model" in result:
            self.article_model = result["article_model"]
        if "imu" in result:
            project.set_imu(result["imu"], source=project.source, sr=project.sr)
        project.set_segments(result["chpt"])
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
        written = pipeline.save_results(folder, segments=p.segments(), features=p.features,
                                        summary=p.summary, settings=settings)
        self.log("Saved: " + ", ".join(path.name for path in written) + f" in {folder}")
        return written
