"""The data of a session, shared by the panels.

A `Project` holds a batch of recordings (the files of a folder and their
checks, one row per recording or part of a recording split at a long gap), their segments, the features of the segments and their clusters.
Each panel reads it, and is told by a Qt signal when a part changes, so
that the panels stay in step without knowing about each other. Setting a
part clears the parts computed from it (new segments make the features and
clusters out of date).

The recordings themselves are read from their files when needed
(`recording`), so that a large batch does not have to fit in memory: the
last ones are kept in memory, and every recording read is also written to a
temporary folder as Parquet, faster to read again than a CSV file. The pose
of the animal (from video), if any, is read the same way from a pose folder
(`pose`, see `dissect_gui.pose`). Both may be called from background jobs.
"""
import atexit
import hashlib
import shutil
import tempfile
import threading
from collections import OrderedDict
from pathlib import Path

import pandas as pd
from dissect import recordings as rec
from PySide6.QtCore import QObject, Signal

from dissect_gui import pose as pose_files


class Project(QObject):
    """Recordings, segments, features and clusters of a session."""

    recordings_changed = Signal()
    segments_changed = Signal()
    features_changed = Signal()
    clusters_changed = Signal()
    pose_changed = Signal()

    CACHE = 3  # recordings (and poses) kept in memory

    def __init__(self, parent=None):
        super().__init__(parent)
        self.folder = None      # the folder of the recordings
        self.file_type = None   # "csv", "txt", "parquet" or "pickle"
        self.recordings = None  # DataFrame: one row per recording or part (check_recordings)
        self.read_options = {}  # how they were read: sr (no time column), max_fill, split
        self.sr = None          # the sampling rate of the accepted recordings, in Hz
        self.model = None       # dict: the shared segmentation model (batch.fit_shared_model)
        self.segments = None    # DataFrame: recording, iloc_start, iloc_end, duration, edge,
        #                         row_start, row_end (in the file), counter_start, counter_end
        self.features = None    # DataFrame: one row per segment not at an edge
        self.summary = None     # DataFrame: probabilities, is_outlier, cluster (and UMAP)
        self.pose_folder = None  # the folder of the pose files, if any
        self._cache = OrderedDict()
        self._poses = OrderedDict()
        self._lock = threading.RLock()
        self._disk = Path(tempfile.mkdtemp(prefix="dissect-gui-"))
        atexit.register(shutil.rmtree, self._disk, ignore_errors=True)

    # Setting each part clears those computed from it
    def set_recordings(self, recordings, folder=None, file_type=None, read_options=None):
        self.recordings = recordings
        self.read_options = dict(read_options or {})
        self.folder = folder
        self.file_type = file_type
        self.sr = (rec.common_rate(recordings)
                   if recordings is not None and recordings.ok.any() else None)
        with self._lock:
            self._cache.clear()
        self.recordings_changed.emit()
        self.set_segments(None)

    def set_segments(self, segments, model=None):
        self.segments = segments
        self.model = model
        self.segments_changed.emit()
        self.set_features(None)

    def set_features(self, features):
        self.features = features
        self.features_changed.emit()
        self.set_clusters(None)

    def set_clusters(self, summary):
        self.summary = summary
        self.clusters_changed.emit()

    def accepted(self):
        """The rows of the recordings that passed the checks."""
        if self.recordings is None:
            return None
        return self.recordings[self.recordings.ok]

    def recording(self, name):
        """The table of a recording (or part), read from its file as it was
        checked (the last ones kept in memory, all of them on disk)."""
        with self._lock:
            if name in self._cache:
                self._cache.move_to_end(name)
                return self._cache[name]
            row = self.recordings.set_index("recording").loc[name]
            path = Path(row.path)
        key = hashlib.md5(repr((str(path), path.stat().st_mtime, int(row.part),
                                sorted(self.read_options.items()))).encode()).hexdigest()
        cached = self._disk / f"{key}.parquet"
        if cached.exists():
            imu = pd.read_parquet(cached)
        else:
            imu = rec.read_recording(path, part=int(row.part), **self.read_options)
            imu.attrs = {}
            imu.to_parquet(cached)
        with self._lock:
            self._cache[name] = imu
            while len(self._cache) > self.CACHE:
                self._cache.popitem(last=False)
        return imu

    def set_pose_folder(self, folder):
        """The folder of the pose files (None: no pose)."""
        self.pose_folder = None if folder is None else str(folder)
        with self._lock:
            self._poses.clear()
        self.pose_changed.emit()

    def pose(self, name):
        """The pose of a recording (or part), indexed by the counter: empty
        without a pose folder or pose files for it."""
        if self.pose_folder is None:
            return pd.DataFrame()
        file = pose_files.recording_of(name)
        with self._lock:
            if file in self._poses:
                self._poses.move_to_end(file)
                return self._poses[file]
        table = pose_files.read_pose(pose_files.pose_files(self.pose_folder, file))
        with self._lock:
            self._poses[file] = table
            while len(self._poses) > self.CACHE:
                self._poses.popitem(last=False)
        return table

    def status(self):
        """One line for the status bar."""
        if self.recordings is None:
            return "No recordings: choose a folder in the Pipeline panel."
        ok = self.accepted()
        parts = [f"{len(ok)} of {len(self.recordings)} recordings accepted"]
        filled = int(ok.filled.sum()) if "filled" in ok else 0
        if filled:
            parts.append(f"{filled} samples filled")
        if len(ok):
            parts.append(f"{ok.duration_s.sum() / 60:.1f} min at {self.sr:g} Hz")
        if self.segments is not None:
            parts.append(f"{int((~self.segments.edge).sum())} segments")
        if self.features is not None:
            parts.append(f"{self.features.shape[1]} features")
        if self.summary is not None:
            parts.append(f"{int((self.summary.cluster >= 0).sum())} segments clustered")
        return ", ".join(parts)
