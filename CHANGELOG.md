# Changelog

Versions follow [semantic versioning](https://semver.org).

## Unreleased

- Segments panel: the table of the segments (filtered by recording, cluster and duration; edge segments and outliers shown or not; sortable), *Previous* / *Next*; for the selected segment, its signals around it with the change points (pyqtgraph), its tilt on a 3D sphere and a map of the sphere (with the heading), its features with their percentile in the batch, and the 3D pose of the animal from a folder of pose files linked by the IMU counter (`dissect_gui.pose`); examples of a cluster side by side, clickable. Recordings and poses read in the background; recordings cached on disk as Parquet.
- The example recording is laid out as the EBRAINS files (counter, no time column; read at 300 Hz), with its pose (`dissect_gui.data.example_pose_folder`).
- Main window with the Pipeline, Segments and Clusters panels (placeholders), a project shared by the panels, the `dissect-gui` command, installation with uv, tests with pytest-qt.
- Depends on `dissect` 0.2.0 (DISSeCT-imu-python).
- The pipeline is that of `dissect` (DISSeCT-imu-python, its main after the batch functions): `dissect.recordings`, `dissect.batch` and `dissect.clustering` replace the interface's own copies.
- Pipeline panel: files without a time column (sampling rate given: time from a counter or the row number), missing samples filled (*Fill gaps of up to*), recordings split at longer gaps (or rejected), gravitational acceleration from the quaternions, positions of the segments in the files (`row_start`, `row_end`, `counter_start`, `counter_end`), as in `dissect`.
- Pipeline panel, for a batch of recordings: a folder searched recursively for files of a chosen type (CSV, text, Parquet, pickle); columns matched loosely (time, acceleration, angular velocity `g`/`w`, gravitational acceleration, optional quaternions `qw`/`quat_w`/`quaternion_w`...); each file checked (columns, values, regular time, sampling rate common to all, gravity in g; quaternions complete, of unit norm and agreeing with the gravitational acceleration). No attitude estimation: it is done beforehand. One segmentation model for all the recordings (z-scores and kernel bandwidth pooled over them); change point detection with the chunks of all the recordings in one pool of processes; the first and last segment of each recording marked `edge` and left out of the features and clusters. Features (the 6 heading features only when every recording has quaternions), clusters (the article's, through its mixture rebuilt in the space of the features computed, or a new mixture), UMAP map; runs in the background with a log and Stop; saves the results to a folder.
- The example recording opens as a folder holding it with a time column (`dissect_gui.data.example_folder`).
- Example data of DISSeCT-imu-python downloaded on demand from its release v0.2.0, checked by MD5 (`dissect_gui.data`); `DISSECT_DATA_DIR` to use a local copy.
