"""The steps of the pipeline for a batch of recordings (no Qt).

Each step calls the functions of `dissect` (DISSeCT-imu-python) with the
parameters of its notebooks:

1. The recordings of a folder are found and checked
   (`dissect_gui.recordings`). The attitude (gravitational acceleration,
   optionally quaternions) is estimated beforehand by the user.
2. `fit_shared_model`: one segmentation model for all the recordings. The
   z-scores of the gravitational acceleration and angular velocity and the
   bandwidth of the Gaussian kernel (gamma) are computed once over all of
   them, as the article computed them once and used them for all its data.
3. `segment_all`: kernel change point detection (notebook 01) of every
   recording with this model. Each recording is cut into chunks, as
   `kernelcpd_parallel` does, and the chunks of all the recordings share
   one pool of processes, so the cores stay busy with one long recording
   or many short ones. The first and last segments of a recording, cut by
   its limits, are marked `edge`.
4. `features_all`: features of the segments (notebook 02), one recording
   per process; the edge segments get none. Without quaternions, the 6
   heading features (azimuth_*, azimuth3d_*) cannot be computed; the other
   234 are (the vertical angular velocity in the Earth frame is the angular
   velocity projected on the direction of gravity).
5. Clusters (notebook 03): `assign_to_article` puts the segments in the
   clusters of the article, with its mixture rebuilt from its summary table
   in the space of the features available; `fit_clusters` fits a new
   mixture on all the segments.
6. `save_results`.
"""
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from dissect import changepoint_detection as cpd
from dissect import clustering as cl
from dissect import imu_feature_extraction as fx
from dissect.data_loading import COL_ACC_G, COL_GYR
from dissect.time_frequency import compute_feature_cwt
from dissect.utils import split_and_map
from joblib import Parallel, delayed

from dissect_gui import data
from dissect_gui import recordings as rec

SEGMENTATION = {"pen": 14.0, "min_size": 10, "n_points_chunk": 18000}  # notebook 01
SIGNALS = COL_ACC_G + COL_GYR  # the signals of the change point detection
HEADING_FEATURES = ["azimuth_dispersion", "azimuth_mux", "azimuth_muy", "azimuth_muz",
                    "azimuth3d_angle", "azimuth3d_speed"]


class Cancelled(Exception):
    """The user stopped the pipeline."""


def n_cores():
    return os.cpu_count() or 1


def _parallel(n_jobs):
    """A pool of processes giving results as they come (joblib >= 1.3)."""
    return Parallel(n_jobs=n_jobs, return_as="generator_unordered")


# 2. The shared segmentation model ----

def fit_shared_model(paths, n_gamma=10000, random_state=0, progress=None, check=None):
    """Means, standard deviations and gamma of the signals, over all the recordings.

    The means and standard deviations (population, as StandardScaler) of the
    gravitational acceleration and angular velocity are computed over all
    the samples. Gamma is the median heuristic of dissect's
    `approximate_gamma`, on `n_gamma` samples of the z-scored signals drawn
    at random over all the recordings, each recording in proportion to its
    length (seeded by `random_state`).
    """
    rng = np.random.default_rng(random_state)
    n, total, total_sq = 0, 0.0, 0.0
    draws, weights = [], []
    for i, path in enumerate(paths):
        X = rec.read_recording(path)[SIGNALS].to_numpy()
        n += len(X)
        total = total + X.sum(axis=0)
        total_sq = total_sq + (X ** 2).sum(axis=0)
        k = min(len(X), n_gamma)
        draws.append(X[rng.choice(len(X), size=k, replace=False)])
        weights.append(np.full(k, len(X) / k))  # each sample stands for len/k samples
        if progress:
            progress(i + 1, len(paths))
        if check:
            check()
    mean = total / n
    std = np.sqrt(np.maximum(total_sq / n - mean ** 2, 0))
    std[std == 0] = 1.0
    pool, p = np.concatenate(draws), np.concatenate(weights)
    pick = rng.choice(len(pool), size=min(n_gamma, len(pool)), replace=False, p=p / p.sum())
    gamma = cpd.approximate_gamma((pool[pick] - mean) / std, n_max=n_gamma)
    return {"mean": mean.tolist(), "std": std.tolist(), "gamma": float(gamma),
            "columns": SIGNALS, "samples": int(n), "recordings": len(paths)}


def zscore(X, model):
    return (X - np.asarray(model["mean"])) / np.asarray(model["std"])


# 3. Change point detection ----

def _detect(chunk, pen, min_size, gamma):
    return np.asarray(cpd.kernelcpd(chunk, pen=pen, kernel="rbf", min_size=min_size,
                                    params={"gamma": gamma}), dtype=int)


def segment_all(paths, model, pen, min_size, n_points_chunk, n_jobs=-1, sizes=None,
                report=None, check=None):
    """Change points of each recording, with the shared model.

    Returns one array per recording, ending with its length, as dissect's
    `kernelcpd_parallel`: each recording is cut into chunks of
    `n_points_chunk` samples, the end of a chunk is not a change point. The
    chunks of all the recordings go to one pool of `n_jobs` processes; the
    recordings are read one at a time as the pool needs them.
    `report(done, total)` is called as chunks end (total is None unless the
    numbers of samples of the recordings are given in `sizes`).
    """
    lengths = {}

    def chunks():
        for i, path in enumerate(paths):
            Z = zscore(rec.read_recording(path)[SIGNALS].to_numpy(), model)
            lengths[i] = len(Z)
            for j, start in enumerate(range(0, len(Z), n_points_chunk)):
                yield i, j, start, Z[start:start + n_points_chunk]

    def task(i, j, start, chunk):
        return i, j, _detect(chunk, pen, min_size, model["gamma"])[:-1] + start

    n_chunks = None if sizes is None else sum(-(-n // n_points_chunk) for n in sizes)
    results = {}
    tasks = _parallel(n_jobs)(delayed(task)(*c) for c in chunks())
    for done, (i, j, chpt) in enumerate(tasks, 1):
        results.setdefault(i, {})[j] = chpt
        if report:
            report(done, n_chunks)
        if check:
            check()
    return [np.append(np.concatenate([results[i][j] for j in sorted(results[i])]),
                      lengths[i]).astype(int) for i in range(len(paths))]


def window_ids(name, chpt):
    """Segment names as in the article: <recording>-<start>-<end>."""
    start = np.concatenate([[0], chpt[:-1]])
    return [f"{name}-{s:07d}-{e:07d}" for s, e in zip(start, chpt)]


def segments_table(names, chpts, sr):
    """One row per segment: recording, iloc_start, iloc_end, duration, edge.

    The first and last segments of each recording are at its edges: they
    start or end with the recording, not with a change of behavior.
    """
    tables = []
    for name, chpt in zip(names, chpts):
        start = np.concatenate([[0], chpt[:-1]])
        edge = np.zeros(len(chpt), dtype=bool)
        edge[[0, -1]] = True
        tables.append(pd.DataFrame(
            {"recording": name, "iloc_start": start, "iloc_end": chpt,
             "duration": (chpt - start) / sr, "edge": edge},
            index=pd.Index(window_ids(name, chpt), name="window_id")))
    return pd.concat(tables)


# 4. Features ----

def features_without_quaternions(imu, chpt, sr):
    """The 192 kinematic features that need no quaternions (all but the heading).

    The functions of dissect's compute_feature_all, with the vertical angular
    velocity in the Earth frame computed as the angular velocity projected on
    the direction of gravity (equal to the one from quaternions).
    """
    def one(segment):
        g = segment[COL_ACC_G].to_numpy()
        vertical = np.einsum("ij,ij->i", segment[COL_GYR].to_numpy(),
                             g / np.linalg.norm(g, axis=1, keepdims=True))
        earth = np.zeros((len(vertical), 3))
        earth[:, 2] = vertical
        return {**fx.compute_imu_features_basic(segment, sr=sr),
                **fx.compute_tilt_features(g, sr=sr),
                **fx.compute_gyr_earth_features(earth, sr=sr)}
    return pd.DataFrame(split_and_map(imu, chpt[:-1], one))


def compute_features(imu, chpt, sr, kinematic=True, time_frequency=True, quaternions=True):
    """Features of all the segments of a recording (notebook 02).

    With `quaternions` and quaternion columns, the 198 kinematic features of
    the article; otherwise the 192 without the heading.
    """
    parts = []
    if kinematic:
        if quaternions and rec.has_quaternions(imu):
            parts.append(fx.compute_feature_all(imu, chpt, sr=sr).reset_index(drop=True))
        else:
            parts.append(features_without_quaternions(imu, chpt, sr))
    if time_frequency:
        parts.append(compute_feature_cwt(imu, chpt, sr=sr).reset_index(drop=True))
    if not parts:
        raise ValueError("Choose at least one group of features.")
    return pd.concat(parts, axis=1)


def _features_one(k, path, chpt, ids, sr, kinematic, time_frequency, quaternions):
    imu = rec.read_recording(path)
    features = compute_features(imu, chpt, sr, kinematic, time_frequency, quaternions)
    features.index = pd.Index(ids, name="window_id")
    return k, features.iloc[1:-1]  # not the edge segments


def features_all(paths, chpts, names, sr, kinematic=True, time_frequency=True,
                 quaternions=True, n_jobs=-1, report=None, check=None):
    """Features of the segments of all the recordings, but the edge ones.

    One recording per process. `quaternions` is False unless every recording
    has quaternions, so that all the segments have the same features.
    Recordings with fewer than 3 segments have none to describe.
    """
    jobs = [(k, p, c, window_ids(n, c))
            for k, (p, c, n) in enumerate(zip(paths, chpts, names)) if len(c) >= 3]
    parts = {}
    for k, part in _parallel(n_jobs)(
            delayed(_features_one)(k, p, c, ids, sr, kinematic, time_frequency, quaternions)
            for k, p, c, ids in jobs):
        parts[k] = part
        if report:
            report(len(parts), len(jobs))
        if check:
            check()
    return pd.concat([parts[k] for k in sorted(parts)]) if parts else None


# 5. Clusters ----

class ArticleModel:
    """The clustering of the article, in the space of the features available.

    The scaler and the PCA are fitted on the article's features (without its
    outliers), restricted to `columns`, as in notebook 03; the mixture is
    rebuilt from the probabilities of its summary table in that space
    (`dissect.clustering.article_gmm`). With all 240 features, 99.2% of the
    article's segments get back their cluster; without the 6 heading
    features, 98.3%.
    """

    def __init__(self, features, summary_table, columns=None):
        features = features.select_dtypes("number")
        self.features = features if columns is None else features[list(columns)]
        ok = ~summary_table.is_outlier.values
        self.scaler = cl.fit_scaler(self.features, subset=ok)
        Z = self.scaler.transform(self.features)
        self.pca = cl.fit_pca(Z, n_components=cl.N_COMPONENTS, subset=ok)
        self.gmm = cl.article_gmm(self.pca.transform(Z), summary_table)

    @property
    def columns(self):
        return list(self.features.columns)

    @classmethod
    def load(cls, columns=None, progress=None):
        """From the example data of DISSeCT-imu-python (downloaded if needed).

        `columns`: the features to use (None: all 240); those the article
        does not have are left out.
        """
        features = data.read("features", progress)
        if columns is not None:
            columns = [c for c in features.columns if c in set(columns)]
        return cls(features, data.read("summary_table", progress), columns)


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
    columns = model.columns
    missing = [c for c in columns if c not in features.columns]
    if missing:
        raise ValueError(f"The clusters of the article need {len(columns)} features: "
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
    """A new mixture fitted on all the segments (notebook 03's pipeline)."""
    result = cl.cluster_segments(features, n_clusters=n_clusters, random_state=random_state,
                                 compute_umap=False)
    return result["summary"], result["scaler"].transform(features.select_dtypes("number"))


def add_umap(summary, Z):
    """The UMAP map of the segments (supervised by the clusters)."""
    return summary.join(cl.umap_embedding(Z, summary.cluster.values).set_index(summary.index))


# 6. Saving ----

def save_results(folder, recordings=None, segments=None, features=None, summary=None,
                 settings=None):
    """Write the results in a folder; return the paths written.

    recordings.parquet (the checks of the files), segments.parquet,
    features.parquet, clusters.parquet and settings.json.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for name, table in (("recordings", recordings), ("segments", segments),
                        ("features", features), ("clusters", summary)):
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
