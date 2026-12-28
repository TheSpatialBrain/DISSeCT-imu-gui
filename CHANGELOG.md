# Changelog

Versions follow [semantic versioning](https://semver.org).

## Unreleased

- Executables for Windows, macOS (Apple silicon and Intel) and Linux, built with PyInstaller (`packaging/`) by a GitHub Actions workflow, each checked with `--self-test`, and attached to each release.
- On Intel Macs, Numba 0.62 (with NumPy 2.3): later versions are not published for them.
- `dissect-gui --version` and `dissect-gui --self-test` (the pipeline on two synthetic recordings, in 2 processes, with the clusters, the UMAP map and the window offscreen).

## 0.1.0 (2026-12-28)

First release: the interface runs DISSeCT on a batch of recordings, and lets you browse their segments and explore their clusters, without writing code. It depends on `dissect` 0.3.0 (DISSeCT-imu-python, tag `v0.3.0`) and calls its functions (`dissect.recordings`, `dissect.batch`, `dissect.clustering`): it computes what the notebooks of DISSeCT-imu-python compute.

### Pipeline panel

- A folder of recordings searched recursively for files of a chosen type (CSV, text, Parquet, pickle), each one checked: columns matched loosely (time, acceleration, angular velocity `g`/`w`, gravitational acceleration or quaternions), values, a regular time, a sampling rate common to all, gravity in g, quaternions complete, of unit norm and agreeing with the gravitational acceleration. The rejected files are shown in red, with the reason. The attitude is estimated beforehand.
- Files without a time column, such as those of the EBRAINS dataset of the article: the sampling rate is given, the time built from a counter or the row number. Missing samples filled (*Fill gaps of up to*), recordings split at longer gaps (or rejected), gravitational acceleration from the quaternions.
- One segmentation model for all the recordings (z-scores and kernel bandwidth pooled over them); change point detection with the chunks of all the recordings in one pool of processes; the first and last segment of each recording marked `edge`, left out of the features and clusters.
- Features (the 6 heading features when every recording has quaternions); clusters: the article's (its mixture rebuilt in the space of the features computed), a new mixture, or none; UMAP map.
- Runs in the background, with a log, a progress bar and *Stop*. Saves the recordings checked, the segments (with their positions in the files: `row_start`, `row_end`, `counter_start`, `counter_end`), the features, the clusters and the settings (parameters, reading options, segmentation model, versions).
- *Example recording*: the example recording of DISSeCT-imu-python, laid out as its EBRAINS file (a counter, no time column; read at 300 Hz), with its pose. The example data is downloaded once from DISSeCT-imu-python and checked by MD5 (`DISSECT_DATA_DIR` to use a local copy).

### Segments panel

- The segments in a table, sortable, filtered by recording, cluster and duration (edge segments and outliers shown or not); *Previous* / *Next*.
- For the selected segment: its signals around it with the change points; its tilt on a 3D sphere and a map of the sphere, with the heading; its features with their percentile in the batch; the 3D pose of the animal from a folder of pose files linked by the IMU counter (such as `data/3D_pose/by_chunks/` of the EBRAINS dataset).
- Examples of a cluster side by side; click one to select it.
- Recordings and poses read in the background; recordings kept on disk as Parquet while the interface runs.

### Clusters panel

- The clusters in a table: segments, time, median duration, mean head pitch and roll, recordings.
- The UMAP map, colored by cluster, head pitch or roll, duration or recording; the selected clusters highlighted; click a point to open its segment; computed in the background if the run did not.
- The profile of a cluster (its most distinctive features, in z-scores), the share of the time of each recording in each cluster, and the transitions between clusters.
- *Its segments* and *Examples* send a cluster to the Segments panel.

### Installation and tests

- `uv sync` then `uv run dissect-gui`; tests with pytest-qt (`uv run pytest`, offscreen).
