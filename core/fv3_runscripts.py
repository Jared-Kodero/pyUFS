import logging
import os
from pathlib import Path

from fv3_scheduler import scheduler
from fv3_state import state

log = logging.getLogger("PREPROCESS")


def gen_shield_run_sh() -> None:
    log.debug("Writing SHiELD run script")
    preprocess_logs = state.logs / "preprocess"
    preprocess_logs.mkdir(parents=True, exist_ok=True)
    for log_path in state.logs.glob("*.log"):
        log_path.replace(preprocess_logs / log_path.name)

    restart_no = state.get("restart_no", 0)
    log_file = state.logs / "shield" / f"shield_{restart_no:03d}.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    write_shield_sh(
        exit_code=state.case_dir / "exit_code",
        log_file=log_file,
        exe=state.shield_exe,
        modules="\n".join(f"module load {m}" for m in state.modules or []),
        launcher=" ".join(scheduler.get_launcher(state.total_pes, state.mpi_launcher)),
    )


def gen_regrid_run_sh() -> None:
    """Write the launcher of the regrid: one rank per node, one in the container."""
    if state.preprocess_use_container:
        launcher = ["mpirun", "-n", "1", "--host", "localhost:1"]
    else:
        launcher = scheduler.get_launcher(state.n_nodes, per_node=True)
    output_path = state.case_dir / "regrid"
    output_path.write_text(f"""#!/bin/sh

unset SLURM_CPUS_PER_TASK
unset SLURM_CPUS_PER_TASK
exec {" ".join(launcher)} "$@"


""")
    os.chmod(output_path, 0o755)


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
