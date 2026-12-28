# Third-party software in the DISSeCT executables

The executables of DISSeCT-imu-gui bundle Python and the packages the interface uses, each under its own licence. Their licence files are in the folders of the packages bundled; the main ones:

| Software | Licence |
| --- | --- |
| Python | Python Software Foundation License |
| Qt for Python (PySide6, shiboken6) and Qt | GNU LGPL v3 (or GPL v2/v3, or commercial) |
| DISSeCT-imu-python (`dissect`), IMU-analysis (`imu_analysis`) | MIT |
| NumPy, SciPy, pandas, scikit-learn, joblib | BSD 3-Clause |
| matplotlib | Matplotlib License (PSF-based) |
| pyqtgraph, distinctipy | MIT |
| UMAP (`umap-learn`), PyNNDescent | BSD 3-Clause, BSD 2-Clause |
| Numba, llvmlite (and LLVM) | BSD 2-Clause (LLVM: Apache 2.0 with LLVM exceptions) |
| ruptures | BSD 2-Clause |
| Apache Arrow (`pyarrow`) | Apache 2.0 |

**Qt (LGPL).** The Qt libraries are bundled as separate shared libraries, unmodified, in the folder of the executables (`_internal/PySide6/`): they can be replaced by other builds of the same version. The source code of Qt is available at https://code.qt.io and https://download.qt.io, that of Qt for Python at https://code.qt.io/cgit/pyside/pyside-setup.git. The text of the GNU LGPL v3 is at https://www.gnu.org/licenses/lgpl-3.0.html.

DISSeCT-imu-gui itself is under the MIT licence (`LICENSE`).
