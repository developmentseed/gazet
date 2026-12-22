"""Python packages the plugin needs, installed without pip.

QGIS's Python often has no pip (Debian's python3-qgis, for one), so the DuckDB wheel is fetched from PyPI and
unpacked into the plugin's data folder, which goes on sys.path. A wheel is a zip file; DuckDB's has no dependencies.
"""
from __future__ import annotations

import importlib
import json
import platform
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable

# The DuckDB version the SQL model was trained and checked on (gazet's demo pins it; the spatial SQL dialect and
# GEOMETRY('<crs>') types differ between 1.x and 2.x).
DUCKDB_VERSION = "2.0.0"


def _platform_tags() -> list[str]:
    machine = platform.machine().lower()
    arch = {"x86_64": "x86_64", "amd64": "x86_64", "aarch64": "aarch64", "arm64": "arm64"}.get(machine, machine)
    if sys.platform.startswith("linux"):
        a = "aarch64" if arch in ("aarch64", "arm64") else arch
        return [f"manylinux_2_28_{a}", f"manylinux_2_27_{a}", f"manylinux_2_26_{a}", f"manylinux_2_17_{a}"]
    if sys.platform == "darwin":
        return ["macosx_11_0_arm64"] if arch in ("aarch64", "arm64") else ["macosx_10_13_x86_64", "macosx_10_9_x86_64"]
    if sys.platform == "win32":
        return ["win_arm64"] if arch in ("aarch64", "arm64") else ["win_amd64"]
    raise RuntimeError(f"unsupported platform {sys.platform}/{machine}")


def pick_wheel(files: list[dict]) -> dict:
    """The wheel for this Python and platform: an exact cpXY build first, else the cp312 stable-ABI one."""
    py = f"cp{sys.version_info.major}{sys.version_info.minor}"
    plats = _platform_tags()
    for abi in ([f"{py}-{py}"] + (["cp312-abi3"] if sys.version_info >= (3, 12) else [])):
        for f in files:
            name = f["filename"]
            if name.endswith(".whl") and f"-{abi}-" in name and any(p in name for p in plats):
                return f
    raise RuntimeError(f"no DuckDB {DUCKDB_VERSION} wheel for Python {py} on {plats[0]}")


def ensure_duckdb(base: Path, log: Callable[[str], None] = print):
    """Import duckdb, installing the pinned wheel into `base` first when it is missing or another version."""
    target = base / f"duckdb-{DUCKDB_VERSION}"
    if str(target) not in sys.path:
        sys.path.insert(0, str(target))
    if not (target / "duckdb").is_dir():
        log(f"Installing DuckDB {DUCKDB_VERSION} (one time)")
        with urllib.request.urlopen(f"https://pypi.org/pypi/duckdb/{DUCKDB_VERSION}/json", timeout=30) as r:
            files = json.load(r)["urls"]
        wheel = pick_wheel(files)
        tmp = base / wheel["filename"]
        base.mkdir(parents=True, exist_ok=True)
        _download(wheel["url"], tmp, log, wheel.get("size"))
        part = target.with_name(target.name + ".part")
        with zipfile.ZipFile(tmp) as z:
            z.extractall(part)
        part.rename(target)
        tmp.unlink()
    sys.path_importer_cache.pop(str(target), None)  # cached as missing if looked at before the unpack
    importlib.invalidate_caches()
    import duckdb

    if duckdb.__version__ != DUCKDB_VERSION:
        raise RuntimeError(
            f"DuckDB {duckdb.__version__} is already loaded from {duckdb.__file__}; the plugin needs {DUCKDB_VERSION}. "
            "Restart QGIS, or remove the other DuckDB from QGIS's Python."
        )
    return duckdb


def _download(url: str, dest: Path, log: Callable[[str], None], size: int | None = None) -> None:
    """Download to `dest` through a .part file, logging progress every 10%."""
    part = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "gazet-qgis"})
    with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as out:
        total = size or int(r.headers.get("content-length") or 0)
        done, step = 0, 0.1
        while chunk := r.read(1 << 20):
            out.write(chunk)
            done += len(chunk)
            if total and done / total >= step:
                log(f"  {dest.name}: {done / 1e6:.0f} / {total / 1e6:.0f} MB")
                step += 0.1
    part.rename(dest)


download = _download
