#!/usr/bin/env python3
"""Build the libraries the other build scripts need into bin/deps. Nothing runs this for you.

    python build/build_basics.py all
    python build/build_basics.py hdf5 netcdf-c netcdf-fortran -j 16
    python build/build_basics.py nco --site config/site/oscar.yaml

Each package is built from its newest release, and packages it depends on are built too if
bin/deps lacks them. bin/deps/libs.yaml records the versions and paths, and bin/deps/env.sh
is sourced by the builds and jobs of sites without modules. With a --site that has modules,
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
    BUILD_ROOT,
    REPO,
    bash,
    dump_yaml,
    latest,
    load_config,
    module_script,
    site_config,
)

GITHUB = "https://github.com"
PREFIX = REPO / "bin" / "deps"
TREE = BUILD_ROOT / "basics"
RECORD = PREFIX / "libs.yaml"

# Succeeds if a C program links with the libraries.
LINKS = "echo 'int main(void) {{ return 0; }}' | gcc -xc - -o /dev/null {}"

# In build order. `check` tells whether the environment already provides the package;
# `tarball` is used where a clone would first need autotools.
PACKAGES: dict[str, dict] = {
    # Build tools of NCO, built only if the system lacks them.
    "flex": {
        "repo": "westes/flex",
        "tarball": "releases/download/{tag}/flex-{version}.tar.gz",
        "check": "type flex",
    },
    "bison": {"index": "https://ftp.gnu.org/gnu/bison/", "check": "type bison"},
    "libyaml": {
        "repo": "yaml/libyaml",
        "tarball": "releases/download/{tag}/yaml-{version}.tar.gz",
        "check": LINKS.format("-lyaml"),
    },
    "mpich": {
        "repo": "pmodels/mpich",
        "tarball": "releases/download/{tag}/mpich-{version}.tar.gz",
        "options": ["--with-device=ch4:ofi", "--disable-doc"],
        "check": "type mpicc mpif90",
    },
    "zlib": {"repo": "madler/zlib", "method": "cmake", "check": LINKS.format("-lz")},
    "libpng": {
        "repo": "pnggroup/libpng",
        "method": "cmake",
        "deps": ["zlib"],
        "options": ["-DPNG_TESTS=OFF"],
        "check": LINKS.format("-lpng"),
    },
    "libjpeg": {
        "repo": "libjpeg-turbo/libjpeg-turbo",
        "method": "cmake",
        "check": LINKS.format("-ljpeg"),
    },
    "jasper": {
        "repo": "jasper-software/jasper",
        "method": "cmake",
        "deps": ["libjpeg"],
        "options": ["-DJAS_ENABLE_DOC=OFF"],
        "check": LINKS.format("-ljasper"),
    },
    "openblas": {
        "repo": "OpenMathLib/OpenBLAS",
        "method": "make",
        "options": ["TARGET=HASWELL", "USE_THREAD=0"],
        "check": f"{LINKS.format('-lopenblas')} || {LINKS.format('-llapack -lblas')}",
    },
    "hdf5": {
        "repo": "HDFGroup/hdf5",
        "method": "cmake",
        "deps": ["mpich", "zlib"],
        "cc": "mpicc",
        "options": [
            "-DHDF5_ENABLE_PARALLEL=ON",
            "-DHDF5_ENABLE_ZLIB_SUPPORT=ON",
            "-DHDF5_BUILD_EXAMPLES=OFF",
        ],
        "check": "type h5pcc",
    },
    "netcdf-c": {
        "repo": "Unidata/netcdf-c",
        "method": "cmake",
        "deps": ["hdf5"],
        "cc": "mpicc",
        "options": [
            "-DNETCDF_ENABLE_DAP=OFF",
            "-DNETCDF_ENABLE_BYTERANGE=OFF",
            "-DNETCDF_ENABLE_NCZARR=OFF",
            "-DNETCDF_ENABLE_LIBXML2=OFF",
            "-DNETCDF_ENABLE_TESTS=OFF",
        ],
        # netcdf-c drops parallel I/O silently over a serial HDF5.
        "check": "[[ $(nc-config --has-parallel4) == yes ]]",
    },
    "netcdf-fortran": {
        "repo": "Unidata/netcdf-fortran",
        "method": "cmake",
        "deps": ["netcdf-c"],
        "cc": "mpicc",
        "options": ["-DCMAKE_Fortran_COMPILER=mpif90", "-DENABLE_TESTS=OFF"],
        "check": "type nf-config",
    },
    "esmf": {
        "repo": "esmf-org/esmf",
        "method": "esmf",
        "deps": ["netcdf-fortran"],
        "options": [
            "ESMF_COMPILER=gfortran",
            "ESMF_COMM=mpich",
            "ESMF_NETCDF=nc-config",
            "ESMF_NFCONFIG=nf-config",
            "ESMF_PIO=internal",
        ],
        "check": "[[ -f ${ESMFMKFILE:-} ]]",
    },
    "nco": {
        "repo": "nco/nco",
        "tarball": "archive/refs/tags/{tag}.tar.gz",
        "deps": ["netcdf-c"],
        "tools": ["flex", "bison"],
        "options": [
            "--disable-shared",
            "--disable-ncap2",
            "--disable-udunits",  # --disable-udunits2 is overridden by configure
            "--disable-gsl",
            "--disable-doc",
            "LIBS=-lm",  # not linked into the static libnco otherwise
        ],
        "check": "type ncks ncrcat ncatted",
    },
}

log = logging.getLogger(__name__)


def require(env: str, modules: list[str], names: list[str]) -> None:
    """Exit with the command to run if `env` lacks any of the packages `names`."""
    # Libraries of modules may be visible to CMake only, so just these are checked there.
    if modules:
        names = [name for name in names if name in ("netcdf-c", "nco")]
    missing = [
        name
        for name in names
        if subprocess.run(
            ["bash", "-c", env + PACKAGES[name]["check"]],
            capture_output=True,
            check=False,
        ).returncode
    ]
    if missing:
        site = " --site <your site file>" if modules else ""
        command = f"python build/build_basics.py {' '.join(missing)}{site}"
        sys.exit(f"missing: {', '.join(missing)}\nload a module, or run: {command}")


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
    options = shlex.join(pkg.get("options", []))
    bash(f"{env}./configure --prefix={PREFIX} {options} && make -j {jobs} install", src)


def cmake(pkg: dict, src: Path, env: str, jobs: int) -> None:
    command = [
        "cmake", "-S", ".", "-B", f"{src}-build",
        f"-DCMAKE_C_COMPILER={pkg.get('cc', 'gcc')}",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DBUILD_SHARED_LIBS=ON",
        "-DBUILD_TESTING=OFF",
        "-DCMAKE_INSTALL_LIBDIR=lib",
        f"-DCMAKE_INSTALL_PREFIX={PREFIX}",
        f"-DCMAKE_PREFIX_PATH={PREFIX}",
        f"-DCMAKE_INSTALL_RPATH={PREFIX}/lib",
        *pkg.get("options", []),
    ]  # fmt: skip
    build = f"cmake --build {src}-build -j {jobs} && cmake --install {src}-build"
    shutil.rmtree(f"{src}-build", ignore_errors=True)
    bash(f"{env}{shlex.join(command)} && {build}", src)
    shutil.rmtree(f"{src}-build")


def make(pkg: dict, src: Path, env: str, jobs: int) -> None:
    command = f"make {shlex.join(pkg.get('options', []))}"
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
    if "index" not in pkg:
        return latest(f"{GITHUB}/{pkg['repo']}")
    page = bash(f"curl -fsSL {pkg['index']}", capture=True)
    versions = re.findall(rf'href="{name}-(\d+(?:\.\d+)+)\.tar\.gz"', page)
    return max(versions, key=lambda v: [int(n) for n in v.split(".")])


def install(name: str, tag: str, env: str, jobs: int) -> str:
    """Fetch the release `tag` of a package and build it; returns the source URL."""
    pkg = PACKAGES[name]
    if "index" in pkg:
        url = f"{pkg['index']}{name}-{tag}.tar.gz"
    else:
        url = f"{GITHUB}/{pkg['repo']}"
    if "tarball" in pkg:
        url += "/" + pkg["tarball"].format(tag=tag, version=tag.removeprefix("v"))
    src = TREE / name
    shutil.rmtree(src, ignore_errors=True)
    if "tarball" in pkg or "index" in pkg:
        src.mkdir(parents=True)
        bash(f"curl -fsSL {url} | tar -xz --strip-components=1", src)
    else:
        bash(f"git clone -q --depth 1 --branch {tag} {url} {src}")
    METHODS[pkg.get("method", "configure")](pkg, src, env, jobs)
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
    parser.add_argument("--site", type=Path, help="Site file, to build against modules")
    args = parser.parse_args()

    modules = (site_config(args.site)["modules"] or []) if args.site else []
    requested = set(args.packages)
    if "all" in requested:
        requested = set(PACKAGES) - {"flex", "bison"}
    wanted = set(requested)
    if not modules:
        for name in reversed(PACKAGES):
            if name in wanted:
                wanted.update(PACKAGES[name].get("deps", []))

    for name in list(wanted):
        tools = PACKAGES[name].get("tools", [])
        wanted.update(tool for tool in tools if not shutil.which(tool))

    link_parent_dir("bin", create=True)
    PREFIX.mkdir(exist_ok=True)
    record = load_config(RECORD) if RECORD.is_file() else {}
    rebuilt = set()
    for name, pkg in PACKAGES.items():
        # An installed package is rebuilt when one that it depends on was.
        stale = name in record and bool(rebuilt & set(pkg.get("deps", [])))
        new = name in wanted and name not in record
        if not (stale or new or name in requested):
            continue
        tag = newest(name)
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
