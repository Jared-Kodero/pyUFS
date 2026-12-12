"""Batch scheduler of a case, as the stages running inside its job see it.

``scheduler`` in run_config.yaml (slurm, pbs or none) is exported by
case_submit.py as CASE_SCHEDULER and inherited by every stage of the job; unset means
slurm. Submission is done by launchers/schedulers/<name>, not here.
"""

import os
import shlex
from dataclasses import dataclass


@dataclass(frozen=True)
class Scheduler:
    jobname_var: str
    default_launcher: tuple[str, ...]

    def get_jobname(self) -> str | None:
        """Name the scheduler gave this job, or None outside a job."""
        return os.environ.get(self.jobname_var) or None

    def get_launcher(self, n_procs: int, mpi_launcher: str | None = None) -> list[str]:
        """Command prefix that starts an MPI program on ``n_procs`` ranks: the
        ``mpi_launcher`` of run_config.yaml when set, else the default of the scheduler."""
        prefix = shlex.split(mpi_launcher) if mpi_launcher else self.default_launcher
        return [*prefix, "-n", str(n_procs)]


# Variables that name the job inside it, and the default MPI launch prefix.
SCHEDULERS = {
    "slurm": {
        "jobname_var": "SLURM_JOB_NAME",
        "default_launcher": (
            "srun",
            "--mpi=pmix",
            "--distribution=block:block",
            "--cpu-bind=cores",
            "--ntasks-per-core=1",
            "--kill-on-bad-exit=1",
        ),
    },
    "pbs": {
        "jobname_var": "PBS_JOBNAME",
        "default_launcher": ("mpiexec",),
    },
    "none": {
        "jobname_var": "CASE_JOB_NAME",
        "default_launcher": ("mpiexec",),
    },
}

# The scheduler of this job.
scheduler = Scheduler(**SCHEDULERS[os.environ.get("CASE_SCHEDULER") or "slurm"])
