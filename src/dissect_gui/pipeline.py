"""The steps of the pipeline, without Qt: the Pipeline panel runs them.

Each step calls the functions of `dissect` (DISSeCT-imu-python) with the
parameters of its notebooks:

1. `read_recording`, and `estimate_attitude` for a recording that has only
   the raw accelerometer and gyroscope (notebook 00: EKF of IMU-analysis).
2. `segment` (notebook 01: kernel change point detection), or the
   segmentation of the article for its example recording.
3. `compute_features` (notebook 02: 198 kinematic and 42 time-frequency
   features).
4. Clusters (notebook 03): `assign_to_article` puts the segments in the
   clusters of the article, with its mixture rebuilt from its summary table;
   `fit_clusters` fits a new mixture on the segments of this recording.
5. `save_results`.
"""
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from dissect import changepoint_detection as cpd
from dissect import clustering as cl
from dissect.data_loading import COL_ACC, COL_ACC_G, COL_ACC_R, COL_GYR, COL_QUAT
from dissect.imu_feature_extraction import compute_feature_all
from dissect.time_frequency import compute_feature_cwt

from dissect_gui import data

PREPROCESSED = COL_ACC_G + COL_ACC_R + COL_GYR + COL_QUAT  # what the features need
RAW = COL_ACC + COL_GYR  # enough to estimate the attitude

# Parameters of the article (notebooks 00, 01, 03)
EKF = {"var_acc": 2e-3, "var_gyr": 0.75, "frame": "NED"}  # Fayat et al., 2021
SEGMENTATION = {"pen": 14.0, "min_size": 10, "n_points_chunk": 18000}


class Cancelled(Exception):
    """The user stopped the pipeline."""


# 1. Recording ----

def read_recording(path):
    """A recording from a Parquet or CSV file, one row per sample."""
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    if path.suffix.lower() in (".csv", ".txt", ".tsv"):
        return pd.read_csv(path, sep=None, engine="python")
    raise ValueError(f"{path.name}: expected a Parquet or CSV file.")


def recording_state(imu):
    """("ready", []) if the features can be computed, ("raw", missing) if
    the attitude must be estimated first, ("missing", missing) otherwise."""
    missing = [c for c in PREPROCESSED if c not in imu.columns]
    if not missing:
        return "ready", []
    if all(c in imu.columns for c in RAW):
        return "raw", missing
    return "missing", [c for c in PREPROCESSED + RAW if c not in imu.columns]


def estimate_attitude(imu, sr):
    """Quaternions, gravitational and residual acceleration (notebook 00).

    EKF of IMU-analysis with the parameters of Fayat et al. (2021), on the
    accelerometer (in g) and the gyroscope (in degrees/s, aligned to the head
    frame, offsets removed).
    """
    from imu_analysis.ahrs import ekf, gravity_in_sensor_frame

    Q = ekf(np.radians(imu[COL_GYR].values), imu[COL_ACC].values, frequency=sr, **EKF)
    acc_G = gravity_in_sensor_frame(Q)
    out = imu.copy()
    out[COL_QUAT] = Q[:, [1, 2, 3, 0]]  # (w, x, y, z) -> (x, y, z, w)
    out[COL_ACC_G] = acc_G
    out[COL_ACC_R] = imu[COL_ACC].values - acc_G
    return out


# 2. Segmentation ----

def segment(imu, pen=SEGMENTATION["pen"], min_size=SEGMENTATION["min_size"],
            n_points_chunk=SEGMENTATION["n_points_chunk"], gamma=None, n_jobs=-1):
    """Change points (end of each segment, the last one len(imu)) and gamma.

    Kernel change point detection (rbf kernel) on the z-scored gravitational
    acceleration and angular velocity, in chunks, as in notebook 01. Without
    gamma, it is estimated by the median heuristic (seeded).
    """
    X = imu[COL_ACC_G + COL_GYR].values
    X = (X - X.mean(axis=0)) / X.std(axis=0)  # as StandardScaler
    if gamma is None:
        gamma = float(cpd.approximate_gamma(X, random_state=0))
    chpt = cpd.kernelcpd_parallel(X, pen=pen, n_points_chunk=n_points_chunk, kernel="rbf",
                                  min_size=min_size, params={"gamma": gamma}, n_jobs=n_jobs)
    return np.asarray(chpt, dtype=int), gamma


def article_segmentation(progress=None):
    """Change points of the article, for its example recording."""
    return data.read("example_chpt", progress).iloc_end.values.astype(int)


# 3. Features ----

def window_ids(name, chpt):
    """Segment names as in the article: <recording>-<start>-<end>."""
    start = np.concatenate([[0], chpt[:-1]])
    return [f"{name}-{s:07d}-{e:07d}" for s, e in zip(start, chpt)]


def compute_features(imu, chpt, sr, kinematic=True, time_frequency=True, name="recording"):
    """Features of each segment (notebook 02), one row per segment."""
    parts = []
    if kinematic:
        parts.append(compute_feature_all(imu, chpt, sr=sr).reset_index(drop=True))
    if time_frequency:
        parts.append(compute_feature_cwt(imu, chpt, sr=sr).reset_index(drop=True))
    if not parts:
        raise ValueError("Choose at least one group of features.")
    features = pd.concat(parts, axis=1)
    features.index = pd.Index(window_ids(name, chpt), name="window_id")
    return features


# 4. Clusters ----

class ArticleModel:
    """The clustering of the article: its features, scaler, PCA and mixture.

    The scaler and the PCA are fitted on the article's features (without its
    outliers), as in notebook 03, and the mixture is rebuilt from the
    probabilities of its summary table (`dissect.clustering.article_gmm`).
    """

    def __init__(self, features, summary_table):
        self.features = features.select_dtypes("number")
        ok = ~summary_table.is_outlier.values
        self.scaler = cl.fit_scaler(self.features, subset=ok)
        Z = self.scaler.transform(self.features)
        self.pca = cl.fit_pca(Z, n_components=cl.N_COMPONENTS, subset=ok)
        self.gmm = cl.article_gmm(self.pca.transform(Z), summary_table)

    @classmethod
    def load(cls, progress=None):
        """From the example data (downloaded if needed)."""
        return cls(data.read("features", progress), data.read("summary_table", progress))


def assign_to_article(features, model):
    """Put the segments in the clusters of the article.

    Outliers are judged against the article's segments: `detect_outliers` runs
    on the article's features followed by these ones. The others are placed
    by the article's scaler, PCA and mixture.

    Returns
    -------
    summary: DataFrame laid out as the article's summary table (probabilities
        "00" to "47", is_outlier, cluster), and the z-scores of the features
        (for the UMAP map).
    """
    columns = list(model.features.columns)
    missing = [c for c in columns if c not in features.columns]
    if missing:
        raise ValueError(f"The clusters of the article need all its {len(columns)} features: "
                         f"{len(missing)} missing (compute both groups of features).")
    X = features[columns]
    combined = pd.concat([model.features, X], ignore_index=True)
    is_outlier = cl.detect_outliers(combined)[-len(X):]
    Z = model.scaler.transform(X)
    P, cluster = cl.predict_clusters(model.gmm, model.pca.transform(Z), is_outlier)
    summary = P.assign(is_outlier=is_outlier, cluster=cluster)
    summary.index = features.index
    return summary, Z


def fit_clusters(features, n_clusters=cl.N_CLUSTERS, random_state=cl.GMM_SEED):
    """A new mixture fitted on these segments (notebook 03's pipeline)."""
    result = cl.cluster_segments(features, n_clusters=n_clusters, random_state=random_state,
                                 compute_umap=False)
    return result["summary"], result["scaler"].transform(features.select_dtypes("number"))


def add_umap(summary, Z):
    """The UMAP map of the segments (supervised by the clusters)."""
    return summary.join(cl.umap_embedding(Z, summary.cluster.values).set_index(summary.index))


# 5. Saving ----

def save_results(folder, segments=None, features=None, summary=None, settings=None):
    """Write the results in a folder; return the paths written."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for name, table in (("segments", segments), ("features", features), ("clusters", summary)):
        if table is not None:
            path = folder / f"{name}.parquet"
            table.to_parquet(path)
            written.append(path)
    if settings is not None:
        path = folder / "settings.json"
        path.write_text(json.dumps({"saved_at": datetime.now().isoformat(timespec="seconds"),
                                    **settings}, indent=2, default=str), encoding="utf-8")
        written.append(path)
    return written
