"""Tests of what the executables need: the launcher and the self-test."""
import importlib.util
import sys
from pathlib import Path

import pytest

from dissect_gui import selftest
from dissect_gui.app import main

LAUNCH = Path(__file__).parents[1] / "packaging" / "launch.py"


@pytest.fixture
def launch(monkeypatch):
    spec = importlib.util.spec_from_file_location("launch", LAUNCH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(sys, "argv", list(sys.argv))  # restored after
    return module


def test_the_launcher_runs_python_code_and_modules(launch, tmp_path):
    out = tmp_path / "out.txt"
    code = f"import sys; open({str(out)!r}, 'w').write(' '.join(sys.argv))"
    assert launch.run_as_interpreter(["exe", "-B", "-S", "-I", "-c", code, "a", "b"])
    assert out.read_text() == "-c a b"
    module = tmp_path / "some_module.py"
    module.write_text(f"import sys\nif __name__ == '__main__':\n    open({str(out)!r}, 'w').write(sys.argv[1])\n")
    sys.path.insert(0, str(tmp_path))
    try:
        assert launch.run_as_interpreter(["exe", "-m", "some_module", "--pipe", "3"])
    finally:
        sys.path.remove(str(tmp_path))
    assert out.read_text() == "--pipe"
    assert not launch.run_as_interpreter(["exe"])
    assert not launch.run_as_interpreter(["exe", "--self-test"])


def test_version_and_self_test(capsys):
    assert main(["dissect-gui", "--version"]) == 0
    assert "dissect-gui" in capsys.readouterr().out
    assert selftest.main() == 0
    assert "Self-test passed: 5 steps." in capsys.readouterr().out


def test_the_launcher_leaves_other_arguments_to_multiprocessing(launch, monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    # multiprocessing's own form (key=value), and loky's without the parent, are not ours
    assert not launch.run_loky_worker_windows(["exe", "--multiprocessing-fork", "parent_pid=1"])
    assert not launch.run_loky_worker_windows(["exe", "--multiprocessing-fork", "123"])
    assert not launch.run_loky_worker_windows(["exe", "--self-test"])
