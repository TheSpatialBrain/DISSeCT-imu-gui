"""Tests of the steps of the pipeline and of the example data, without Qt."""
import hashlib

import numpy as np
import pandas as pd
import pytest
from dissect import changepoint_detection as cpd
from dissect import clustering as cl
from dissect.imu_feature_extraction import compute_feature_all

from dissect_gui import data, pipeline
from dissect_gui import recordings as rec
from helpers import recording

SEG = {"pen": 14.0, "min_size": 10, "n_points_chunk": 3000}


@pytest.fixture(scope="module")
def batch(tmp_path_factory):
    """Three recordings of different lengths, one without quaternions."""
    folder = tmp_path_factory.mktemp("batch")
    tables = [recording(30, seed=0), recording(20, seed=1), recording(12, seed=2, quaternions=False)]
    paths = []
    for i, table in enumerate(tables):
        path = folder / f"rec{i}.parquet"
        table.to_parquet(path)
        paths.append(path)
    return paths, [f"rec{i}" for i in range(3)], tables


def test_shared_model_pools_the_recordings(batch):
    paths, _, tables = batch
    model = pipeline.fit_shared_model(paths)
    X = pd.concat(tables)[pipeline.SIGNALS].to_numpy()
    np.testing.assert_allclose(model["mean"], X.mean(axis=0))
    np.testing.assert_allclose(model["std"], X.std(axis=0))
    assert model["samples"] == len(X) and model["recordings"] == 3
    # gamma: the median heuristic of the pooled z-scores; with n_gamma above the
    # number of samples, all of them
    Z = (X - X.mean(axis=0)) / X.std(axis=0)
    exact = cpd.approximate_gamma(Z, n_max=len(Z))
    assert pipeline.fit_shared_model(paths, n_gamma=len(Z))["gamma"] == pytest.approx(exact)
    assert model["gamma"] == pytest.approx(exact, rel=0.02)  # 10000 samples drawn
    assert pipeline.fit_shared_model(paths)["gamma"] == model["gamma"]  # seeded


def test_segment_all_is_kernelcpd_parallel_on_each_recording(batch):
    paths, names, tables = batch
    model = pipeline.fit_shared_model(paths)
    seen = []
    chpts = pipeline.segment_all(paths, model, n_jobs=2, sizes=[len(t) for t in tables],
                                 report=lambda d, n: seen.append((d, n)), **SEG)
    assert seen[-1] == (7, 7)  # 3 + 2 + 2 chunks of 3000 samples
    for chpt, table in zip(chpts, tables):
        Z = pipeline.zscore(table[pipeline.SIGNALS].to_numpy(), model)
        expected = cpd.kernelcpd_parallel(Z, pen=14.0, n_points_chunk=3000, kernel="rbf",
                                          min_size=10, params={"gamma": model["gamma"]}, n_jobs=1)
        np.testing.assert_array_equal(chpt, expected)
        assert chpt[-1] == len(table)
    segments = pipeline.segments_table(names, chpts, 300)
    assert list(segments.columns) == ["recording", "iloc_start", "iloc_end", "duration", "edge"]
    assert segments.edge.sum() == 6 and len(segments) == sum(len(c) for c in chpts)
    first = segments[segments.recording == "rec1"]
    assert first.edge.iloc[0] and first.edge.iloc[-1] and not first.edge.iloc[1:-1].any()
    assert first.index[0] == f"rec1-0000000-{chpts[1][0]:07d}"


def test_features_without_quaternions_match_dissect(batch):
    _, _, tables = batch
    imu = rec.standardize(tables[0])
    chpt = np.arange(300, len(imu) + 1, 300)
    full = compute_feature_all(imu, chpt, sr=300).reset_index(drop=True)
    without = pipeline.features_without_quaternions(imu, chpt, 300)
    assert without.shape == (len(chpt), 192)
    assert set(full.columns) - set(without.columns) == set(pipeline.HEADING_FEATURES)
    np.testing.assert_allclose(without, full[without.columns], rtol=1e-8, atol=1e-9)


def test_features_all_skip_the_edges(batch):
    paths, names, _ = batch
    model = pipeline.fit_shared_model(paths)
    chpts = pipeline.segment_all(paths, model, n_jobs=1, **SEG)
    segments = pipeline.segments_table(names, chpts, 300)
    features = pipeline.features_all(paths, chpts, names, 300, quaternions=False, n_jobs=2)
    assert features.shape == ((~segments.edge).sum(), 234)
    assert list(features.index) == list(segments.index[~segments.edge])
    assert not features.isna().any().any()
    # With quaternions, the 240 features; a recording without them gets the 234
    with_q = pipeline.features_all(paths[:2], chpts[:2], names[:2], 300, n_jobs=1)
    assert with_q.shape[1] == 240
    with pytest.raises(ValueError, match="at least one"):
        pipeline.compute_features(rec.standardize(batch[2][0]), chpts[0], 300, False, False)


def fake_article(n=600, seed=0):
    """Features of a small 'article': three groups of segments."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 5, (3, 6))
    X = centers[rng.integers(0, 3, n)] + rng.normal(size=(n, 6))
    features = pd.DataFrame(X, columns=[f"f{i}" for i in range(6)])
    features["gyr_norm_mean"], features["gyr_energy"], features["duration"] = 100.0, 5000.0, 1.0
    features.iloc[:, 6:] += rng.normal(0, 1, (n, 3))
    return features


def test_assign_to_article(monkeypatch):
    features = fake_article()
    monkeypatch.setattr(cl, "N_COMPONENTS", 4)
    scaler = cl.fit_scaler(features)
    pca = cl.fit_pca(scaler.transform(features), n_components=4)
    gmm = cl.fit_gmm(pca.transform(scaler.transform(features)), n_clusters=3)
    P, cluster = cl.predict_clusters(gmm, pca.transform(scaler.transform(features)))
    table = P.assign(is_outlier=False, cluster=cluster)
    model = pipeline.ArticleModel(features, table)
    new = features.iloc[:50].copy()
    new.index = [f"new-{i}" for i in range(50)]
    summary, Z = pipeline.assign_to_article(new, model)
    assert list(summary.columns) == ["00", "01", "02", "is_outlier", "cluster"]
    assert list(summary.index) == list(new.index) and Z.shape == (50, 9)
    np.testing.assert_array_equal(summary.cluster.values, cluster[:50])
    with pytest.raises(ValueError, match="need 9 features"):
        pipeline.assign_to_article(new.drop(columns="f0"), model)


def test_fit_clusters_umap_and_save(batch, tmp_path):
    paths, names, _ = batch
    model = pipeline.fit_shared_model(paths)
    chpts = pipeline.segment_all(paths, model, n_jobs=1, **SEG)
    segments = pipeline.segments_table(names, chpts, 300)
    features = pipeline.features_all(paths, chpts, names, 300, quaternions=False, n_jobs=1)
    summary, Z = pipeline.fit_clusters(features, n_clusters=2)
    assert set(summary.cluster) <= {-1, 0, 1} and Z.shape[0] == len(features)
    summary = pipeline.add_umap(summary, Z)
    assert np.isfinite(summary[["umap1", "umap2"]].values).all()
    table = rec.check_recordings(paths, paths[0].parent)
    written = pipeline.save_results(tmp_path / "out", table, segments, features, summary,
                                    {"model": model})
    assert sorted(p.name for p in written) == ["clusters.parquet", "features.parquet",
                                               "recordings.parquet", "segments.parquet",
                                               "settings.json"]
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "out" / "features.parquet"), features)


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
