"""The steps of the pipeline, without Qt: what the interface adds to `dissect`.

The pipeline itself is that of DISSeCT-imu-python (`dissect`):

1. `dissect.recordings` finds the recordings of a folder and checks them:
   columns matched loosely, the time (or a sampling rate and a counter),
   missing samples filled, recordings split at longer gaps, the
   gravitational acceleration (or quaternions).
2. `dissect.batch` segments them all with one model (z-scores and kernel
   bandwidth pooled over them), the chunks of all the recordings in one pool
   of processes, and computes the features of the segments, but the edge
   ones (the first and last of each recording).
3. `dissect.clustering` puts the segments in the clusters of the article
   (`ArticleModel`, `assign_to_article`), or fits a new mixture.

This module adds the clustering of the article from the example data of the
interface (downloaded once), the UMAP map, cancelling, and saving.
"""
import json
import os
from datetime import datetime
from pathlib import Path

from dissect import batch
from dissect import clustering as cl

from dissect_gui import data

SEGMENTATION = batch.SEGMENTATION  # notebook 01: penalty, minimum segment, chunks


class Cancelled(Exception):
    """The user stopped the pipeline."""


def n_cores():
    return os.cpu_count() or 1


def article_model(columns=None, progress=None):
    """The clustering of the article (`dissect.clustering.ArticleModel`), from
    the example data of DISSeCT-imu-python (downloaded once), in the space of
    `columns` (None: all its 240 features)."""
    return cl.ArticleModel(data.read("features", progress), data.read("summary_table", progress),
                           columns)


def fit_clusters(features, n_clusters=cl.N_CLUSTERS, random_state=cl.GMM_SEED):
    """A new mixture fitted on all the segments (notebook 03's pipeline)."""
    result = cl.cluster_segments(features, n_clusters=n_clusters, random_state=random_state,
                                 compute_umap=False)
    return result["summary"], result["scaler"].transform(features.select_dtypes("number"))


def add_umap(summary, Z):
    """The UMAP map of the segments (supervised by the clusters)."""
    return summary.join(cl.umap_embedding(Z, summary.cluster.values).set_index(summary.index))


def save_results(folder, recordings=None, segments=None, features=None, summary=None,
                 settings=None):
    """Write the results in a folder; return the paths written.

    recordings.parquet (the checks of the files), segments.parquet (with
    their positions in the files), features.parquet, clusters.parquet and
    settings.json.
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
