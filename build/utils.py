"""Helpers shared by the build scripts."""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

# The build scripts read the configuration (config/) through core/.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "core"))
from fv3_utils import PYUFS_DIR as REPO
from fv3_utils import dump_yaml, load_config  # noqa: F401 (dump_yaml is re-exported)

BUILD_CONFIG = load_config(Path(__file__).with_name("build.yaml"))
BUILD_ROOT = Path(BUILD_CONFIG["build_root"]) / (
    os.environ.get("USER") or Path.home().name
)


def machine_config(path: Path) -> dict:
    """Repository defaults with the settings of a machine file."""
    return load_config(REPO / "config" / "run_config.yaml") | load_config(path)


def bash(script: str, cwd: Path | None = None, capture: bool = False) -> str:
    """Run a bash script, raising on failure. With `capture`, return its output."""
    stdout = subprocess.PIPE if capture else None
    command = ["bash", "-c", script]
    return subprocess.run(command, cwd=cwd, check=True, text=True, stdout=stdout).stdout


def latest(url: str) -> str:
    """Newest release tag of a git repository; release candidates are skipped."""
    refs = bash(shlex.join(["git", "ls-remote", "--tags", "--refs", url]), capture=True)
    tags = re.findall(
        r"refs/tags/((?:v|version-|hdf5[-_])?\d+(?:\.\d+)+)$", refs, re.MULTILINE
    )
    return max(
        tags, key=lambda t: [int(n) for n in re.findall(r"\d+", t.removeprefix("hdf5"))]
    )


def version_record(
    lines: list[str], modules: list[str], build_modules: list[str] | None = None
) -> dict:
    """Version fields of a build manifest from the ``key: value`` lines of a toolchain
    script: ``gfortran``, ``cmake`` (optional) and ``loaded modules``."""
    printed = dict(line.split(": ", 1) for line in lines if ": " in line)
    # Spack appends a four-character hash to every module version, e.g. 4.9.3-kuxq.
    loaded = {
        name: re.sub(r"-[a-z0-9]{4}$", "", version)
        for name, _, version in (
            item.partition("/")
            for item in printed.get("loaded modules", "").replace(":", " ").split()
        )
    }
    if (modules and not loaded) or "gfortran" not in printed:
        sys.exit("the toolchain check printed no module list or gfortran version")
    record = {
        key: {name: loaded.get(name.split("/")[0], "unknown") for name in names}
        for key, names in (("modules", modules), ("build_modules", build_modules))
        if names is not None
    }
    record["toolchain"] = {"gfortran": printed["gfortran"].strip()}
    if "cmake" in printed:
        cmake = printed["cmake"].removeprefix("cmake version ").strip()
        record["toolchain"]["cmake"] = cmake
    requested = {name.split("/")[0] for name in [*modules, *(build_modules or [])]}
    record["dependencies"] = {k: v for k, v in loaded.items() if k not in requested}
    return record


def module_script(modules: list[str]) -> str:
    """Shell lines that load `modules` in a fresh bash. Without modules they source
    bin/deps/env.sh of build_basics.py, if it is there."""
    deps = REPO / "bin" / "deps"
    if not modules:
        env = deps / "env.sh"
        return f"source {shlex.quote(str(env))}\n" if env.is_file() else ""
    loads = "".join(f"module load {shlex.quote(name)} || exit 1\n" for name in modules)
    init = (
        "if [[ -z ${MODULESHOME:-} || ! -f $MODULESHOME/init/sh ]]; then\n"
        "  echo 'Missing $MODULESHOME/init/sh' >&2; exit 1\n"
        "fi\n"
        'source "$MODULESHOME/init/sh"\n'
    )
    # Last on PATH: what build_basics.py added for the machine, e.g. NCO.
    return init + loads + f'export PATH="$PATH:{deps}/bin"\n'


def clone(url: str, ref: str, dest: Path) -> str:
    """Shallow clone of a tag or branch; returns the commit."""
    cmd = ["git", "clone", "-q", "--depth", "1", "--branch", ref, url, str(dest)]
    script = f"{shlex.join(cmd)} && git -C {shlex.quote(str(dest))} rev-parse HEAD"
    return bash(script, capture=True).strip()


def install_dir(exec_dir: Path, dest: Path) -> None:
    """Replace `dest` with a copy of `exec_dir` (the two are on different filesystems)."""
    new = dest.with_name(f".{dest.name}.new")
    old = dest.with_name(f".{dest.name}.old")
    for path in (new, old):
        shutil.rmtree(path, ignore_errors=True)
    shutil.copytree(exec_dir, new)
    if dest.exists():
        dest.rename(old)
    new.rename(dest)
    shutil.rmtree(old, ignore_errors=True)


def unresolved_libraries(modules: list[str], exec_dir: Path) -> list[str]:
    """ldd lines of files in `exec_dir` whose libraries `modules` alone do not provide."""
    ldd = bash(
        module_script(modules)
        + f"cd {shlex.quote(str(exec_dir))} && for f in *; do"
        + ' ldd "$f" 2>/dev/null | sed "s|^|$f: |"; done',
        capture=True,
    )
    return [line for line in ldd.splitlines() if "not found" in line]
