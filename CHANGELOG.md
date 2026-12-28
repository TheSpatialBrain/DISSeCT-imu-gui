# Changelog

Versions follow [semantic versioning](https://semver.org).

## Unreleased

- Main window with the Pipeline, Segments and Clusters panels (placeholders), a project shared by the panels, the `dissect-gui` command, installation with uv, tests with pytest-qt.
- Depends on `dissect` 0.2.0 (DISSeCT-imu-python).
- Pipeline panel: open a recording (Parquet or CSV, preprocessed or raw; the attitude of a raw recording is estimated with the EKF of IMU-analysis) or the example recording; segmentation (or the article's, for the example recording), features, clusters (the article's, through its rebuilt mixture, or a new mixture), UMAP map; runs in the background with a log and Stop; saves the results to a folder.
- Example data of DISSeCT-imu-python downloaded on demand from its release v0.2.0, checked by MD5 (`dissect_gui.data`); `DISSECT_DATA_DIR` to use a local copy.
