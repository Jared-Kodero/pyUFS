#!/usr/bin/env python3
"""Build all UFS_UTILS tools, natively.

    python build/build_ufs.py
    python build/build_ufs.py --machine-config config/machines/generic.yaml -j 16

Build the UFS_UTILS release set in build.yaml. Load the `modules` of the machine file and
its build_modules (without modules, use the software of the current environment),
build the NCEPLIBS libraries and every UFS_UTILS tool in /tmp/$USER/ufs_utils-<tag>,
and replace bin/preprocessing with the result. The executables carry the library paths
(RPATH) of the build, so a run needs only the `modules`. Set ufs_bin_dir in
run_config.yaml to the path that the script prints.

What the script does, in order:
 1. Load the modules of the machine and check the toolchain.
 2. Build the NCEPLIBS libraries that UFS_UTILS needs (bacio, sp, ip, ...), each at a
    pinned tag, into a private prefix.
 3. Build UFS_UTILS against those libraries and the loaded modules.
 4. Check that every executable that pyUFS calls exists, and that each one finds all of
    its shared libraries with only the host modules loaded (the run-time situation).
 5. Write bin/preprocessing/manifest.yaml (UFS_UTILS release, module and library versions,
    source tags and commits) and replace bin/preprocessing with the new build.
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import shlex
import shutil
import sys
import time
from pathlib import Path

from build_basics import require
from pyufs_links import link_parent_dir
from utils import (
    BUILD_CONFIG,
    BUILD_ROOT,
    REPO,
    bash,
    clone,
    dump_yaml,
    install_dir,
    machine_config,
    module_script,
    unresolved_libraries,
    version_record,
)

CONFIG = BUILD_CONFIG["ufs_utils"]

PREFLIGHT = (
    f"for tool in {' '.join(CONFIG['tools'])}; do"
    + """
  command -v "$tool" >/dev/null || { echo "MISSING $tool" >&2; missing=1; }
done
[ -n "${NETCDF:-}" ] || { echo "MISSING NETCDF (NetCDF install prefix)" >&2; missing=1; }
[ -n "${ESMFMKFILE:-}" ] || { echo "MISSING ESMFMKFILE (path of esmf.mk of an ESMF install)" >&2; missing=1; }
[ -z "$missing" ] || exit 1
echo "gfortran: $(gfortran -dumpfullversion)"
echo "mpif90: $(command -v mpif90)"
echo "cmake: $(cmake --version | head -1)"
echo "netcdf: $NETCDF"
echo "esmf: $ESMFMKFILE"
echo "loaded modules: ${LOADEDMODULES//:/ }"
"""
)


log = logging.getLogger(__name__)


def link_dirs(env: str) -> str:
    """Library directories of the loaded build modules, as a CMake list.

    CMAKE_INSTALL_RPATH_USE_LINK_PATH adds only the directories of libraries that are
    linked by full path and that are not implicit link directories. Libraries that reach
    the link line as -l flags (libpioc and others through esmf.mk) or whose directories
    are in LIBRARY_PATH (Jasper, OpenBLAS) are missed, so the directories are passed
    explicitly. They come from LD_LIBRARY_PATH, LIBRARY_PATH and the -L paths of esmf.mk.
    """
    out = bash(
        env
        + 'printf "%s\\n" "${LD_LIBRARY_PATH:-}" "${LIBRARY_PATH:-}"\n'
        + 'grep -hE "^ESMF_F90(ESMF)?LINKPATHS" "$ESMFMKFILE" | grep -oE -- "-L[^ ]+" | cut -c3-\n',
        capture=True,
    )
    dirs = dict.fromkeys(d.strip() for d in re.split(r"[:\n]", out))
    return ";".join(
        d
        for d in dirs
        if d and Path(d).is_dir() and not d.startswith(("/usr/", "/lib"))
    )


def cmake_install(
    env: str,
    src: Path,
    build: Path,
    prefix: Path,
    deps: Path,
    options: list[str],
    jobs: int,
) -> None:
    configure = [
        "cmake", "-S", str(src), "-B", str(build),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DBUILD_TESTING=OFF",
        "-DBUILD_SHARED_LIBS=OFF",
        f"-DCMAKE_INSTALL_PREFIX={prefix}",
        f"-DCMAKE_PREFIX_PATH={deps}",
        *options,
    ]  # fmt: skip
    bash(
        env
        + f"{shlex.join(configure)} && cmake --build {shlex.quote(str(build))} -j {jobs}"
        + f" && cmake --install {shlex.quote(str(build))}"
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=min(os.cpu_count() or 4, CONFIG["max_jobs"]),
        help="Parallel build jobs",
    )
    parser.add_argument(
        "--machine-config",
        type=Path,
        default=REPO / "config" / "machines" / "oscar.yaml",
        help="Machine file with the modules to build with (default: config/machines/oscar.yaml)",
    )
    args = parser.parse_args()

    # Step 1: host modules plus the build-only modules; none without modules.
    config = machine_config(args.machine_config)
    modules = config["modules"] or []
    build_modules = CONFIG["build_modules"] if modules else []
    build_env = (
        module_script(modules + build_modules)
        + 'export CC=mpicc CXX=mpicxx FC=mpif90 NetCDF_ROOT="$NETCDF"\n'
    )

    require(
        build_env,
        modules,
        ["mpich", "zlib", "libpng", "libjpeg", "jasper", "openblas", "netcdf-c"]
        + ["netcdf-fortran", "esmf"],
    )
    log.info(f"modules: {', '.join(modules)}; build only: {', '.join(build_modules)}")
    toolchain = bash(build_env + PREFLIGHT, capture=True).strip().splitlines()
    for line in toolchain:
        log.info(f"    {line}")

    tree = BUILD_ROOT / f"ufs_utils-{CONFIG['tag']}"
    deps, prefix = tree / "deps", tree / "install"
    shutil.rmtree(tree, ignore_errors=True)
    deps.mkdir(parents=True)

    # Step 2: build each NCEPLIBS library at its pinned tag, installed in deps.
    sources = {}
    for name, lib in CONFIG["libs"].items():
        tag, options = lib["tag"], lib["options"] or []
        log.info(f"building {name} {tag}")
        src = tree / "src" / name
        url = CONFIG["nceplibs_url"].format(name=name)
        sources[name] = {"tag": tag, "commit": clone(url, tag, src)}
        cmake_install(
            build_env, src, tree / "build" / name, deps, deps, options, args.jobs
        )

    # Step 3: build UFS_UTILS (some tools need its ccpp-physics submodule).
    log.info(f"building UFS_UTILS {CONFIG['tag']}")
    src = tree / "src" / "UFS_UTILS"
    sources["UFS_UTILS"] = {
        "tag": CONFIG["tag"],
        "commit": clone(CONFIG["url"], CONFIG["tag"], src),
    }
    bash("git submodule update -q --init --depth 1 ccpp-physics", cwd=src)
    # The RPATH lets the executables find their libraries without the build modules.
    rpath = link_dirs(build_env)
    log.info(f"    install RPATH: {rpath}")
    options = [
        "-DCMAKE_INSTALL_BINDIR=exec",
        "-DCMAKE_INSTALL_RPATH_USE_LINK_PATH=ON",
        f"-DCMAKE_INSTALL_RPATH={rpath}",
    ]
    build = tree / "build" / "UFS_UTILS"
    cmake_install(build_env, src, build, prefix, deps, options, args.jobs)

    # Step 4: check the result.
    exec_dir = prefix / "exec"
    missing = [
        name for name in CONFIG["executables"] if not (exec_dir / name).is_file()
    ]
    if missing:
        sys.exit(f"not built: {', '.join(missing)}")

    # Only the run_config.yaml modules are loaded at run time, so nothing may be missing.
    log.info("checking shared libraries with the run-time modules")
    unresolved = unresolved_libraries(modules, exec_dir)
    if unresolved:
        sys.exit("\n".join(["unresolved libraries:", *unresolved]))

    # Step 5: record the build, then replace bin/preprocessing with it.
    manifest = {
        "ufs_utils": CONFIG["tag"],  # pyUFS logs it in every run
        "built": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **version_record(toolchain, modules, build_modules),
        "sources": sources,
    }
    dump_yaml(manifest, exec_dir / "manifest.yaml")
    dest = link_parent_dir("bin", create=True) / "preprocessing"
    install_dir(exec_dir, dest)
    log.info(f"installed {dest}")
    log.info(f"    set ufs_bin_dir: {dest}")


if __name__ == "__main__":
    main()
