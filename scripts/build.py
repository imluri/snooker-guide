"""Build the portable Windows x64 app from a clean requirements-dev.txt venv."""

import argparse
import os
import platform
import shutil
import subprocess
import sys
import sysconfig
from importlib.metadata import distribution, version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = "SnookerGuide"


def copy_notices(app: Path) -> None:
    """Ship the exact installed wheels' notices and matching source locations."""
    from PySide6.QtCore import qVersion

    for name in ("LICENSE", "THIRD_PARTY.md"):
        shutil.copyfile(ROOT / name, app / name)
    licenses = app / "licenses"
    shutil.copytree(ROOT / "scripts" / "licenses", licenses / "Qt")
    shutil.copyfile(Path(sys.base_prefix) / "LICENSE.txt", licenses / "CPython.txt")

    python = platform.python_version()
    qt = qVersion()
    qt_series = qt.rsplit(".", 1)[0]
    pyside = version("PySide6-Essentials")
    if version("shiboken6") != pyside:
        raise RuntimeError("Install matching PySide6-Essentials and Shiboken versions.")
    sources = [
        f"Qt {qt}",
        f"https://download.qt.io/official_releases/qt/{qt_series}/{qt}/single/"
        f"qt-everywhere-src-{qt}.tar.xz",
        f"PySide6-Essentials and Shiboken6 {pyside}",
        f"https://download.qt.io/official_releases/QtForPython/pyside6/"
        f"PySide6-{pyside}-src/pyside-setup-everywhere-src-{pyside}.tar.xz",
        f"CPython {python}",
        f"https://www.python.org/ftp/python/{python}/Python-{python}.tar.xz",
    ]
    for name in ("mss", "opencv-python-headless", "numpy", "PyInstaller"):
        dist = distribution(name)
        sources.extend([
            f"{name} {dist.version}",
            f"https://pypi.org/project/{name}/{dist.version}/#files",
        ])
        # Modern wheels use .dist-info/licenses/**. OpenCV uses .dist-info/LICENSE*.
        for entry in dist.files or ():
            if not entry.parts[0].endswith(".dist-info"):
                continue
            relative = entry.parts[1:]
            if not relative or not relative[0].lower().startswith(("license", "copying")):
                continue
            if relative[0].lower() == "licenses":
                relative = relative[1:]
            target = licenses.joinpath(name, *relative)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(dist.locate_file(entry), target)
        if not (licenses / name).is_dir():
            raise RuntimeError(f"No license files found in {name} {dist.version}")
    (app / "SOURCES.txt").write_text("\n".join(sources) + "\n", encoding="utf-8")


def build(out: Path) -> None:
    if sysconfig.get_platform() != "win-amd64":
        raise SystemExit("Build with Windows x64 Python.")
    app = out / NAME
    if app.exists() and not (app / f"{NAME}.exe").is_file():
        raise SystemExit(f"Refusing to overwrite an unrecognized folder at {app}")

    work = out / "build"
    work.mkdir(parents=True, exist_ok=True)
    icon = ROOT / "assets" / "guide.ico"
    subprocess.run(
        [
            sys.executable, "-m", "PyInstaller",
            "--noconfirm", "--clean", "--onedir", "--windowed", "--noupx",
            "--name", NAME,
            "--icon", str(icon),
            "--add-data", f"{icon}:assets",
            "--distpath", str(out),
            "--specpath", str(work),
            "--workpath", str(work),
            "--exclude-module", "pytest",
            "--exclude-module", "tkinter",
            str(ROOT / "launcher.py"),
        ],
        cwd=ROOT,
        env={**os.environ, "PYINSTALLER_CONFIG_DIR": str(work / "cache")},
        check=True,
    )

    # The default hooks collect video codecs and software OpenGL. This app
    # uses screen pixels and QWidget raster painting, neither video nor 3D.
    for pattern in ("opencv_videoio_ffmpeg*.dll", "opengl32sw.dll"):
        for dll in (app / "_internal").rglob(pattern):
            dll.unlink()
    copy_notices(app)
    archive = shutil.make_archive(str(out / f"{NAME}-windows-x64"), "zip", out, NAME)
    print(f"Built {archive}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "dist", help="Output folder")
    build(parser.parse_args().out.resolve())
