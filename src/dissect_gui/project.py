"""The data of a session, shared by the panels.

A `Project` holds the recording, its segmentation, the features of the
segments and their clusters. Each panel reads it, and is told by a Qt signal
when a part changes, so that the panels stay in step without knowing about
each other. Setting a part clears the parts computed from it (new segments
make the features and clusters out of date).
"""
import numpy as np
import pandas as pd
from PySide6.QtCore import QObject, Signal


class Project(QObject):
    """Recording, segments, features and clusters of a session."""

    imu_changed = Signal()
    segments_changed = Signal()
    features_changed = Signal()
    clusters_changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.imu = None        # DataFrame: the preprocessed recording, one row per sample
        self.source = None     # where the recording comes from (file name, "example data", ...)
        self.sr = 300.0        # sampling rate, in Hz
        self.chpt = None       # array: the end (exclusive) of each segment, the last one len(imu)
        self.features = None   # DataFrame: one row per segment
        self.summary = None    # DataFrame: probabilities, is_outlier, cluster (and UMAP), per segment

    # Setting each part clears those computed from it
    def set_imu(self, imu, source=None, sr=300.0):
        self.imu = imu
        self.source = source
        self.sr = float(sr)
        self.imu_changed.emit()
        self.set_segments(None)

    def set_segments(self, chpt):
        if chpt is not None:
            chpt = np.asarray(chpt, dtype=int)
            if self.imu is None or chpt[-1] != len(self.imu):
                raise ValueError("The last change point must be the length of the recording.")
        self.chpt = chpt
        self.segments_changed.emit()
        self.set_features(None)

    def set_features(self, features):
        self.features = features
        self.features_changed.emit()
        self.set_clusters(None)

    def set_clusters(self, summary):
        self.summary = summary
        self.clusters_changed.emit()

    def segments(self):
        """Start, end (0-based, end excluded) and duration (s) of each segment."""
        if self.chpt is None:
            return None
        start = np.concatenate([[0], self.chpt[:-1]])
        return pd.DataFrame({"iloc_start": start, "iloc_end": self.chpt,
                             "duration": (self.chpt - start) / self.sr})

    def status(self):
        """One line for the status bar."""
        if self.imu is None:
            return "No recording: open one in the Pipeline panel."
        parts = [f"{self.source or 'Recording'}: {len(self.imu) / self.sr / 60:.1f} min"]
        if self.chpt is not None:
            parts.append(f"{len(self.chpt)} segments")
        if self.features is not None:
            parts.append(f"{self.features.shape[1]} features")
        if self.summary is not None:
            parts.append(f"{int((self.summary.cluster >= 0).sum())} segments clustered")
        return ", ".join(parts)
