"""Entry point of the bundled interface (see dissect-gui.spec).

The pool of processes (joblib's loky, multiprocessing) starts its workers by
running this executable as it would a Python interpreter: with `-c <code>`
or `-m <module>`, after options such as -B -S -I (loky on Linux and macOS),
or with --multiprocessing-fork (loky and multiprocessing on Windows). A bundled
executable is not an interpreter: these are handled here, first.
"""
import multiprocessing
import sys

INTERPRETER_OPTIONS = {"-B", "-S", "-I", "-E", "-s", "-u", "-O", "-OO", "-b", "-bb", "-q"}


def run_as_interpreter(argv):
    """Run `-c code` or `-m module` as Python would; False if neither."""
    args = list(argv[1:])
    while args and args[0] in INTERPRETER_OPTIONS:
        args.pop(0)
    if len(args) >= 2 and args[0] == "-c":
        sys.argv = ["-c", *args[2:]]
        exec(compile(args[1], "<string>", "exec"), {"__name__": "__main__"})  # noqa: S102
        return True
    if len(args) >= 2 and args[0] == "-m":
        import runpy

        sys.argv = [args[1], *args[2:]]
        runpy.run_module(args[1], run_name="__main__", alter_sys=True)
        return True
    return False


LOKY = "loky"  # marks loky's workers on Windows (see patch_loky_windows)


def patch_loky_windows():
    """On Windows, loky starts a worker of a bundled interface as `<exe>
    --multiprocessing-fork <pipe handle>`, without the process ID of the
    parent, which the worker needs to read the pipe: add it."""
    if sys.platform != "win32":
        return
    from joblib.externals.loky.backend import popen_loky_win32

    def get_command_line(pipe_handle, parent_pid, **kwds):
        return [sys.executable, "--multiprocessing-fork", LOKY, str(pipe_handle), str(parent_pid)]

    popen_loky_win32.get_command_line = get_command_line


def run_loky_worker_windows(argv):
    """Run a worker started by `patch_loky_windows`; False if not one.
    (multiprocessing's own handler, of PyInstaller, expects `key=value`
    arguments after --multiprocessing-fork.)"""
    if sys.platform == "win32" and len(argv) == 5 and argv[1:3] == ["--multiprocessing-fork", LOKY]:
        from joblib.externals.loky.backend.popen_loky_win32 import main

        main(int(argv[3]), parent_pid=int(argv[4]))
        return True
    return False


def numba_cache():
    """Numba compiles UMAP's functions once and caches them next to their code,
    which a bundle may not be allowed to write to: cache them in the user's
    cache folder. The bundle gives the code of its modules relative paths
    (`umap/umap_.py`), which Numba does not find: they are made absolute (the
    sources are in the bundle, see dissect-gui.spec)."""
    import os
    from pathlib import Path

    base = os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_CACHE_HOME") or (
        Path.home() / ("Library/Caches" if sys.platform == "darwin" else ".cache"))
    os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(base) / "dissect-gui" / "numba"))
    from numba.core import caching

    locate = caching.UserProvidedCacheLocator.from_function.__func__

    def from_function(cls, py_func, py_file):
        if not os.path.isabs(py_file):
            py_file = os.path.join(sys._MEIPASS, py_file)
        return locate(cls, py_func, py_file)

    caching.UserProvidedCacheLocator.from_function = classmethod(from_function)


if __name__ == "__main__":
    if getattr(sys, "frozen", False) and run_loky_worker_windows(sys.argv):
        sys.exit(0)
    multiprocessing.freeze_support()  # --multiprocessing-fork: runs the worker and exits
    if getattr(sys, "frozen", False):
        numba_cache()
        if run_as_interpreter(sys.argv):
            sys.exit(0)
        patch_loky_windows()
    from dissect_gui.app import main

    sys.exit(main())
