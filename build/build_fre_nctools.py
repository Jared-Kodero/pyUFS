#!/usr/bin/env python3
"""Build FRE-NCtools, natively.

    python build/build_fre_nctools.py
    python build/build_fre_nctools.py --machine-config config/machines/generic.yaml -j 16

Build FRE-NCtools (the tag in build.yaml, else the newest release) with MPI into bin/fre_nctools. These tools are for
interactive use: the pyUFS jobs use those of UFS_UTILS and do not have them on PATH.

What the script does, in order:
 1. Load the modules of the machine file (without modules, use the software of the current
    environment) and the nco module if there is one, and check the toolchain.
 2. Clone the release in /tmp/$USER/fre_nctools-<tag>, which is deleted first.
 3. Run autoreconf, configure, make and make install into a staging directory.
 4. Check the executables and their shared libraries.
 5. Write manifest.yaml and replace bin/fre_nctools with the new build.
"""

from __future__ import annotations

import argparse
import logging
import os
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
    latest,
    machine_config,
    module_script,
    unresolved_libraries,
    version_record,
)

CONFIG = BUILD_CONFIG["fre_nctools"]

PREFLIGHT = (
    f"for tool in {' '.join(CONFIG['tools'])}; do"
    + """
  command -v "$tool" >/dev/null || { echo "MISSING $tool" >&2; missing=1; }
done
[ -z "$missing" ] || exit 1
echo "gfortran: $(gfortran -dumpfullversion)"
echo "loaded modules: ${LOADEDMODULES//:/ }"
"""
)

log = logging.getLogger(__name__)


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

    modules = machine_config(args.machine_config)["modules"] or []
    env = module_script(modules)
    if modules:
        env += "module load nco 2>/dev/null\n"
    require(env, modules, ["mpich", "netcdf-c", "netcdf-fortran", "nco"])
    toolchain = bash(env + PREFLIGHT, capture=True).strip().splitlines()

    tag = CONFIG["tag"] or latest(CONFIG["url"])
    tree = BUILD_ROOT / f"fre_nctools-{tag}"
    src, stage = tree / "FRE-NCtools", tree / "stage"
    shutil.rmtree(tree, ignore_errors=True)
    tree.mkdir(parents=True)
    commit = clone(CONFIG["url"], tag, src)

    # The scripts of FRE-NCtools hold the prefix, so it is staged with DESTDIR.
    dest = link_parent_dir("bin", create=True) / "fre_nctools"
    log.info(f"building FRE-NCtools {tag}")
    configure = f"../configure --prefix={shlex.quote(str(dest))} {shlex.join(CONFIG['options'])}"
    bash(
        f"{env}autoreconf -i && mkdir build && cd build && {configure}"
        f" && make -j {args.jobs} && make install DESTDIR={shlex.quote(str(stage))}",
        cwd=src,
    )

    install = stage / dest.relative_to("/")
    missing = [
        name for name in CONFIG["executables"] if not (install / "bin" / name).is_file()
    ]
    if missing:
        sys.exit(f"not built: {', '.join(missing)}")
    unresolved = unresolved_libraries(modules, install / "bin")
    if unresolved:
        sys.exit("\n".join(["unresolved libraries:", *unresolved]))

    manifest = {
        "fre_nctools": tag,
        "commit": commit,
        "built": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **version_record(toolchain, modules),
    }
    dump_yaml(manifest, install / "manifest.yaml")
    install_dir(install, dest)
    log.info(f"installed {dest}")


if __name__ == "__main__":
    main()
