# PyInstaller spec of the DISSeCT interface: one folder per system with two
# executables sharing the same files, DISSeCT (the window, no console) and
# dissect-gui (the same, from a terminal: --self-test, --version); on macOS,
# DISSeCT.app. Build from the root of the repository:
#
#     uv sync --group packaging
#     uv run pyinstaller packaging/dissect-gui.spec
#
# The result is in dist/DISSeCT (dist/DISSeCT.app on macOS).
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, copy_metadata

ROOT = Path(SPECPATH).parent  # noqa: F821 - defined by PyInstaller

datas, binaries, hiddenimports = [], [], []
# Packages with data files or modules imported on demand
UNUSED = (".examples", ".jupyter", ".opengl", ".tests")  # pyqtgraph's: not used, need a display


def used(module):
    return not any(part in module for part in UNUSED)


for package in ("dissect", "dissect_gui", "imu_analysis", "umap", "pynndescent", "pyqtgraph",
                "distinctipy"):
    d, b, h = collect_all(package, filter_submodules=used)
    datas += d
    binaries += b
    hiddenimports += h
# Not the caches of Numba of this machine's install (compiled for its processor)
datas = [(src, dest) for src, dest in datas if not src.endswith((".nbi", ".nbc"))]
# Their versions (Help > About, --version, and packages that check them)
for distribution in ("dissect-gui", "dissect", "imu-analysis-python", "PySide6", "numpy",
                     "pandas", "scipy", "scikit-learn", "umap-learn", "pynndescent", "numba",
                     "llvmlite", "joblib", "pyarrow", "matplotlib", "ruptures"):
    datas += copy_metadata(distribution)
# Licences: of the interface, and of what it bundles (Qt is LGPL)
datas += [(str(ROOT / "LICENSE"), "."), (str(ROOT / "packaging" / "THIRD_PARTY_NOTICES.md"), ".")]

a = Analysis(  # noqa: F821
    [str(ROOT / "packaging" / "launch.py")],
    pathex=[str(ROOT / "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=["tkinter", "PyQt5", "PyQt6", "IPython", "jupyter", "notebook", "pytest",
              "pytestqt"],
    noarchive=False,
)
pyz = PYZ(a.pure)  # noqa: F821


def executable(name, console):
    return EXE(  # noqa: F821
        pyz, a.scripts, [], exclude_binaries=True, name=name, console=console,
        upx=False, argv_emulation=False)


window = executable("DISSeCT", console=False)
terminal = executable("dissect-gui", console=True)
folder = COLLECT(window, terminal, a.binaries, a.datas, upx=False, name="DISSeCT")  # noqa: F821

if sys.platform == "darwin":
    BUNDLE(  # noqa: F821
        folder, name="DISSeCT.app", bundle_identifier="org.thespatialbrain.dissect-gui",
        info_plist={"CFBundleShortVersionString": "0.1.0", "NSHighResolutionCapable": True})
