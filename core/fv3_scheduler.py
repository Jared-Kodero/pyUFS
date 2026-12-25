import os
import shlex
from dataclasses import dataclass
from pathlib import Path

from fv3_utils import load_config


@dataclass(frozen=True)
class Scheduler:
    jobname_var: str
    launcher: tuple[str, ...]
    rank_opts: tuple[str, ...]  # MPI programs
    node_opts: tuple[str, ...]  # one process per node, with all its CPUs
    size_vars: tuple[str, ...]
    rank_vars: tuple[str, ...]

    def get_jobname(self) -> str | None:
        """Name the scheduler gave this job, or None outside a job."""
        return os.environ.get(self.jobname_var) or None

    def get_launcher(
        self, n_procs: int, mpi_launcher: str | None = None, per_node: bool = False
    ) -> list[str]:
        """Command prefix that starts an MPI program on ``n_procs`` ranks: the
        ``mpi_launcher`` of run_config.yaml when set, else the default of the scheduler.

        With ``per_node`` it starts one process on each of ``n_procs`` nodes and
        ``mpi_launcher`` is not used. The options may hold shell variables, so the
        command belongs in a shell script.
        """
        if mpi_launcher and not per_node:
            prefix = shlex.split(mpi_launcher)
        else:
            prefix = [*self.launcher, *(self.node_opts if per_node else self.rank_opts)]
        return [*prefix, "-n", str(n_procs)]


# Variables that name the job inside it, and the default MPI launch prefix.

SCHEDULERS: dict[str, dict] = load_config(
    Path(__file__).resolve().parent.parent
    / "launchers"
    / "schedulers"
    / "schedulers.yaml"
)

# The scheduler of this job.
scheduler = Scheduler(**SCHEDULERS[os.environ.get("CASE_SCHEDULER") or "slurm"])


def mpi_size() -> int:
    return int(next(filter(None, map(os.environ.get, scheduler.size_vars)), 1))


def mpi_rank() -> int:
    return int(next(filter(None, map(os.environ.get, scheduler.rank_vars)), 0))
