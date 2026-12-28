"""The data of a session, shared by the panels.

A `Project` holds a batch of recordings (the files of a folder and their
checks, one row per recording or part of a recording split at a long gap), their segments, the features of the segments and their clusters.
Each panel reads it, and is told by a Qt signal when a part changes, so
that the panels stay in step without knowing about each other. Setting a
part clears the parts computed from it (new segments make the features and
clusters out of date).

The recordings themselves are read from their files when needed
(`recording`), so that a large batch does not have to fit in memory.
"""
from collections import OrderedDict

from dissect import recordings as rec
from PySide6.QtCore import QObject, Signal


class Project(QObject):
    """Recordings, segments, features and clusters of a session."""

    recordings_changed = Signal()
    segments_changed = Signal()
    features_changed = Signal()
    clusters_changed = Signal()

    CACHE = 2  # recordings kept in memory by `recording`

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
        self._cache = OrderedDict()

    # Setting each part clears those computed from it
    def set_recordings(self, recordings, folder=None, file_type=None, read_options=None):
        self.recordings = recordings
        self.read_options = dict(read_options or {})
        self.folder = folder
        self.file_type = file_type
        self.sr = (rec.common_rate(recordings)
                   if recordings is not None and recordings.ok.any() else None)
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
        checked (the last ones kept)."""
        if name not in self._cache:
            row = self.recordings.set_index("recording").loc[name]
            self._cache[name] = rec.read_recording(row.path, part=int(row.part),
                                                   **self.read_options)
            while len(self._cache) > self.CACHE:
                self._cache.popitem(last=False)
        self._cache.move_to_end(name)
        return self._cache[name]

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
