import logging
import os
from pathlib import Path

from fv3_scheduler import scheduler
from fv3_state import state

log = logging.getLogger("PREPROCESS")


def gen_shield_run_sh() -> None:
    log.debug("Writing SHiELD run script")
    native_modules = state.modules
    native_launcher = " ".join(
        scheduler.get_launcher(state.total_pes, state.mpi_launcher)
    )
    container_launcher = f"mpirun -np {state.total_pes}"

    gen_shield_container_scripts(native_modules, native_launcher, container_launcher)


def gen_shield_container_scripts(
    native_modules: list, native_launcher: str, container_launcher: str
) -> None:
    if state.multi_node and state.shield_use_container:
        raise RuntimeError(
            "The SHiELD container is single node only. Set `shield_use_container: false` "
            + "and `shield_exe` in run_config.yaml for multi-node runs."
        )
    preprocess_logs = state.logs / "preprocess"
    preprocess_logs.mkdir(parents=True, exist_ok=True)
    for log_path in state.logs.glob("*.log"):
        log_path.replace(preprocess_logs / log_path.name)

    restart_no = state.get("restart_no", 0)
    log_file = state.logs / "shield" / f"shield_{restart_no:03d}.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    modules = ""

    if state.shield_use_container:
        cfg = {
            "log_file": log_file,
            "exe": "SHiELD_nh.prod.64bit.x",
            "modules": modules,
            "launcher": container_launcher,
        }

    else:
        modules = (
            "\n".join(f"module load {m}" for m in native_modules)
            if native_modules
            else ""
        )

        cfg = {
            "log_file": log_file,
            "exe": state.shield_exe,
            "modules": modules,
            "launcher": native_launcher,
        }

    write_shield_sh(
        exit_code=state.case_dir / "exit_code",
        **cfg,
    )


def write_shield_sh(
    exe: str, log_file: Path, exit_code: Path, modules: str, launcher: str
) -> None:
    output_path = state.case_dir / "shield"
    output_path.write_text(f"""#!/bin/sh

{modules}

export OMP_NUM_THREADS=1
export OMP_DYNAMIC=FALSE

cd {state.case_dir}

{launcher} {exe} > {log_file} 2>&1
exit_code=$?
echo "$exit_code" > {exit_code}
exit "$exit_code"
""")

    # make executable
    os.chmod(output_path, 0o755)
