#!/usr/bin/env python3
"""Build the libraries the other build scripts need into bin/deps. Nothing runs this for you.

    python build/build_basics.py all
    python build/build_basics.py hdf5 netcdf-c netcdf-fortran -j 16
    python build/build_basics.py nco --machine-config config/machines/oscar.yaml

Each package is built from its newest release unless build.yaml pins one, and packages it depends on are built too if
bin/deps lacks them. bin/deps/libs.yaml records the versions and paths, and bin/deps/env.sh
is sourced by the builds, and by jobs whose env_script names it. With a --machine-config that has modules,
only the named packages are built, against those modules.

The system must provide gcc, g++, gfortran, CMake (3.26 or later), make, m4, perl,
pkg-config, git and curl, flex and bison, which NCO needs, are
built if missing.
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from pyufs_links import link_parent_dir
from utils import (
    BUILD_CONFIG,
    BUILD_ROOT,
    REPO,
    bash,
    dump_yaml,
    latest,
    load_config,
    machine_config,
    module_script,
)

PREFIX = REPO / "bin" / "deps"
TREE = BUILD_ROOT / "basics"
RECORD = PREFIX / "libs.yaml"

# Succeeds if a C program links with the libraries.
LINKS = "echo 'int main(void) {{ return 0; }}' | gcc -xc - -o /dev/null {}"

PACKAGES: dict[str, dict] = BUILD_CONFIG["dependencies"]

log = logging.getLogger(__name__)


def check(name: str) -> str:
    """Shell command that succeeds if the environment provides the package."""
    pkg = PACKAGES[name]
    return pkg["check"] or " || ".join(LINKS.format(lib) for lib in pkg["link"])


def lacks(env: str, name: str) -> bool:
    """Whether `env` does not provide the package."""
    # Some modules only set CMAKE_PREFIX_PATH, which the link checks do not search.
    search = 'for p in ${CMAKE_PREFIX_PATH//:/ }; do export LIBRARY_PATH="${LIBRARY_PATH:+$LIBRARY_PATH:}$p/lib:$p/lib64"; done\n'
    command = ["bash", "-c", env + search + check(name)]
    return subprocess.run(command, capture_output=True, check=False).returncode != 0


def require(
    env: str, modules: list[str], names: list[str], machine_file: Path | None = None
) -> None:
    """Exit with the command to run if `env` lacks any of the packages `names`."""
    subprocess.run(["bash", "-c", env], check=True)  # a module that fails to load
    # Modules bring their own zlib and libjpeg, which need not be on the search path.
    if modules:
        names = [name for name in names if name not in ("zlib", "libjpeg")]
    missing = {name for name in names if lacks(env, name)}
    for name in reversed(PACKAGES):
        if name in missing:
            deps = PACKAGES[name]["deps"] or []
            missing.update(dep for dep in deps if lacks(env, dep))
    if missing:
        packages = " ".join(name for name in PACKAGES if name in missing)
        option = f" --machine-config {machine_file}" if machine_file else ""
        command = f"{sys.executable} {__file__} {packages}{option}"
        sys.exit(
            f"missing: {packages}\nload modules that provide them, or run:\n  {command}"
        )


def env_script(record: dict) -> str:
    """Shell lines that put the packages of bin/deps in use."""
    paths = {
        "PATH": "bin",
        "CPATH": "include",
        "LIBRARY_PATH": "lib",
        "LD_RUN_PATH": "lib",
        "PKG_CONFIG_PATH": "lib/pkgconfig",
        "CMAKE_PREFIX_PATH": "",
    }
    lines = [
        f'export {name}="{PREFIX / path}${{{name}:+:${name}}}"\n'
        for name, path in paths.items()
    ]
    if "hdf5" in record:
        lines.append(f'export HDF5_DIR="{PREFIX}"\n')
    if "netcdf-c" in record:
        lines.append(f'export NETCDF="{PREFIX}"\n')
    if "esmf" in record:
        lines.append(f'export ESMFMKFILE="{PREFIX}/lib/esmf.mk"\n')
    return "".join(lines)


def configure(pkg: dict, src: Path, env: str, jobs: int) -> None:
    options = shlex.join(pkg["options"] or [])
    bash(f"{env}./configure --prefix={PREFIX} {options} && make -j {jobs} install", src)


def cmake(pkg: dict, src: Path, env: str, jobs: int) -> None:
    command = [
        "cmake", "-S", ".", "-B", f"{src}-build",
        f"-DCMAKE_C_COMPILER={pkg['cc']}",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DBUILD_SHARED_LIBS=ON",
        "-DBUILD_TESTING=OFF",
        "-DCMAKE_INSTALL_LIBDIR=lib",
        f"-DCMAKE_INSTALL_PREFIX={PREFIX}",
        f"-DCMAKE_PREFIX_PATH={PREFIX}",
        f"-DCMAKE_INSTALL_RPATH={PREFIX}/lib",
        *(pkg["options"] or []),
    ]  # fmt: skip
    build = f"cmake --build {src}-build -j {jobs} && cmake --install {src}-build"
    shutil.rmtree(f"{src}-build", ignore_errors=True)
    bash(f"{env}{shlex.join(command)} && {build}", src)
    shutil.rmtree(f"{src}-build")


def make(pkg: dict, src: Path, env: str, jobs: int) -> None:
    command = f"make {shlex.join(pkg['options'] or [])}"
    bash(f"{env}{command} -j {jobs} && {command} PREFIX={PREFIX} install", src)


def esmf(pkg: dict, src: Path, env: str, jobs: int) -> None:
    settings = [
        f"ESMF_DIR={src}",
        f"ESMF_INSTALL_PREFIX={PREFIX}",
        "ESMF_INSTALL_LIBDIR=lib",
        "ESMF_INSTALL_BINDIR=bin",
        "ESMF_INSTALL_MODDIR=mod",
        "ESMF_INSTALL_HEADERDIR=include",
        *pkg["options"],
    ]
    exports = f"export {shlex.join(settings)}\n"
    bash(f"{env}{exports}make -j {jobs} lib && make install", src)


METHODS = {"configure": configure, "cmake": cmake, "make": make, "esmf": esmf}


def newest(name: str) -> str:
    """Newest release of a package: a GitHub tag, or a version of its download page."""
    pkg = PACKAGES[name]
    if not pkg["index"]:
        return latest(pkg["url"])
    page = bash(f"curl -fsSL {pkg['index']}", capture=True)
    versions = re.findall(rf'href="{name}-(\d+(?:\.\d+)+)\.tar\.gz"', page)
    return max(versions, key=lambda v: [int(n) for n in v.split(".")])


def install(name: str, tag: str, env: str, jobs: int) -> str:
    """Fetch the release `tag` of a package and build it; returns the source URL."""
    pkg = PACKAGES[name]
    if pkg["index"]:
        url = f"{pkg['index']}{name}-{tag}.tar.gz"
    else:
        url = pkg["url"]
    if pkg["tarball"]:
        url += "/" + pkg["tarball"].format(tag=tag, version=tag.removeprefix("v"))
    src = TREE / name
    shutil.rmtree(src, ignore_errors=True)
    if pkg["tarball"] or pkg["index"]:
        src.mkdir(parents=True)
        bash(f"curl -fsSL {url} | tar -xz --strip-components=1", src)
    else:
        bash(f"git clone -q --depth 1 --branch {tag} {url} {src}")
    METHODS[pkg["method"]](pkg, src, env, jobs)
    shutil.rmtree(src)
    return url


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("packages", nargs="+", choices=[*PACKAGES, "all"])
    parser.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=len(os.sched_getaffinity(0)),
        help="Parallel build jobs (default: the available cores)",
    )
    parser.add_argument(
        "--machine-config", type=Path, help="Machine file, to build against modules"
    )
    args = parser.parse_args()

    modules = (
        (machine_config(args.machine_config)["modules"] or [])
        if args.machine_config
        else []
    )
    requested = set(args.packages)
    if "all" in requested:
        requested = set(PACKAGES) - {"flex", "bison"}
    wanted = set(requested)
    if not modules:
        for name in reversed(PACKAGES):
            if name in wanted:
                wanted.update(PACKAGES[name]["deps"] or [])

    for name in list(wanted):
        tools = PACKAGES[name]["tools"] or []
        wanted.update(tool for tool in tools if not shutil.which(tool))

    link_parent_dir("bin", create=True)
    PREFIX.mkdir(exist_ok=True)
    record = load_config(RECORD) if RECORD.is_file() else {}
    rebuilt = set()
    for name, pkg in PACKAGES.items():
        # An installed package is rebuilt when one that it depends on was.
        stale = name in record and bool(rebuilt & set(pkg["deps"] or []))
        new = name in wanted and name not in record
        if not (stale or new or name in requested):
            continue
        tag = pkg["tag"] or newest(name)
        if not stale and record.get(name, {}).get("tag") == tag:
            log.info("%s %s is installed", name, tag)
            continue
        log.info("building %s %s", name, tag)
        env = module_script(modules) if modules else env_script(record)
        url = install(name, tag, env, args.jobs)
        record[name] = {
            "version": re.search(r"\d+(?:\.\d+)+$", tag)[0],
            "tag": tag,
            "url": url,
            "prefix": str(PREFIX),
            "bin": str(PREFIX / "bin"),
            "include": str(PREFIX / "include"),
            "lib": str(PREFIX / "lib"),
        }
        dump_yaml(record, RECORD)
        (PREFIX / "env.sh").write_text(env_script(record))
        rebuilt.add(name)


if __name__ == "__main__":
    main()
