"""Wheel build and isolated-install smoke test."""

from pathlib import Path
import subprocess
import sys
import venv


def test_wheel_builds_and_installs_in_isolated_environment(tmp_path: Path) -> None:
    project_root = Path(__file__).resolve().parents[1]
    wheel_dir = tmp_path / "wheelhouse"

    subprocess.run(
        [sys.executable, "-m", "build", "--wheel", "--outdir", str(wheel_dir)],
        cwd=project_root,
        check=True,
    )

    wheels = list(wheel_dir.glob("secureprotocol-*.whl"))
    assert len(wheels) == 1

    environment_dir = tmp_path / "installed"
    venv.EnvBuilder(with_pip=True).create(environment_dir)
    environment_python = environment_dir / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")

    subprocess.run(
        [
            str(environment_python),
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "--no-deps",
            str(wheels[0]),
        ],
        check=True,
    )
    imported = subprocess.run(
        [
            str(environment_python),
            "-c",
            "import secureprotocol; print(secureprotocol.__version__)",
        ],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )

    assert imported.stdout.strip() == "0.1.0"
