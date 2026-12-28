"""Tests of what the interface adds to dissect, and of the example data, without Qt.

The batch functions themselves (dissect.recordings, dissect.batch) are tested
in DISSeCT-imu-python.
"""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest
from dissect import batch

from dissect_gui import data, pipeline
from helpers import recording


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    folder = tmp_path_factory.mktemp("batch")
    for seed in (0, 1):
        recording(20, seed=seed).to_parquet(folder / f"rec{seed}.parquet")
    return batch.process_folder(folder, "parquet", n_points_chunk=3000, time_frequency=False,
                                n_jobs=1, verbose=False)


def test_fit_clusters_umap_and_save(results, tmp_path):
    features = results["features"]
    summary, Z = pipeline.fit_clusters(features, n_clusters=2)
    assert set(summary.cluster) <= {-1, 0, 1} and Z.shape[0] == len(features)
    summary = pipeline.add_umap(summary, Z)
    assert np.isfinite(summary[["umap1", "umap2"]].values).all()
    written = pipeline.save_results(tmp_path / "out", results["recordings"], results["segments"],
                                    features, summary, {"model": results["model"]})
    assert sorted(p.name for p in written) == ["clusters.parquet", "features.parquet",
                                               "recordings.parquet", "segments.parquet",
                                               "settings.json"]
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "out" / "features.parquet"), features)
    segments = pd.read_parquet(tmp_path / "out" / "segments.parquet")
    assert {"row_start", "row_end", "edge"} <= set(segments.columns)
    assert json.loads((tmp_path / "out" / "settings.json").read_text())["model"]["gamma"] > 0


def test_download_checks_the_md5(tmp_path, monkeypatch):
    source = tmp_path / "server"
    source.mkdir()
    (source / "small.parquet").write_bytes(b"x" * 3000)
    good = hashlib.md5(b"x" * 3000).hexdigest()
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    monkeypatch.delenv("DISSECT_DATA_DIR", raising=False)
    monkeypatch.setitem(data.FILES, "small", ("small.parquet", 3000, good))
    assert data.local_path("small") is None and data.missing_size(["small"]) == 3000
    seen = []
    path = data.download("small", progress=lambda r, t: seen.append((r, t)),
                         base_url=source.as_uri())
    assert path.read_bytes() == b"x" * 3000 and seen[-1] == (3000, 3000)
    assert data.local_path("small") == path and data.missing_size(["small"]) == 0
    monkeypatch.setitem(data.FILES, "small", ("small.parquet", 3000, "0" * 32))
    path.unlink()
    with pytest.raises(OSError, match="damaged"):
        data.download("small", base_url=source.as_uri())
    assert not path.exists() and not path.with_suffix(".parquet.part").exists()
