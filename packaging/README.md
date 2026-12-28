# The executables

`dissect-gui.spec` bundles the interface with PyInstaller: Python, Qt and all the packages it uses, in one folder per system, so that it runs without installing anything. The folder holds two executables sharing the same files: `DISSeCT` (the window; `DISSeCT.exe` on Windows) and `dissect-gui` (the same from a terminal, which prints: `--version`, `--self-test`). On macOS, the folder is the application `DISSeCT.app`.

The workflow `.github/workflows/executables.yml` builds them on GitHub for Linux, Windows and macOS (Apple silicon and Intel), checks each one with `--self-test`, and attaches the archives to each published release.

To build them on your computer (for its system only), from the root of the repository:

```bash
uv sync --group packaging
uv run pyinstaller --noconfirm packaging/dissect-gui.spec
dist/DISSeCT/dissect-gui --self-test      # macOS: dist/DISSeCT.app/Contents/MacOS/dissect-gui
```

On Linux, Qt needs the system library `libxcb-cursor0` (Ubuntu, Debian: `sudo apt install libxcb-cursor0`), which is then bundled.

## How the bundle works

- `launch.py` is its entry point. The pool of processes of the change point detection and of the features (joblib's loky) starts its workers by running the executable as a Python interpreter, with `-c` or `-m`: `launch.py` runs these as Python would, before anything else (without it, each worker would open the interface). On Windows, loky starts its workers as `--multiprocessing-fork <pipe handle>`, without the process ID of the parent that they need to read the pipe: `launch.py` adds it, and runs them with loky's `main()`; `multiprocessing.freeze_support()` handles multiprocessing's own.
- UMAP is compiled by Numba the first time it runs (about a minute), then cached in the user's cache folder (`~/.cache/dissect-gui/numba`, `~/Library/Caches/dissect-gui/numba`, `%LOCALAPPDATA%\dissect-gui\numba`), not in the bundle, which may not be writable.
- `THIRD_PARTY_NOTICES.md` lists the licences of what is bundled; Qt (LGPL) is bundled as separate, replaceable shared libraries.
- `--self-test` (`dissect_gui.selftest`) runs the pipeline on two synthetic recordings (2 processes, wavelets, clusters, UMAP, saving) and builds the window offscreen: what a bundle is most likely to miss.
