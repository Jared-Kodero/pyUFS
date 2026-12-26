"""MPI ranks of the regrid, one per node, coordinated through files (no MPI library)."""

import os
import time

from fv3_scheduler import scheduler
from fv3_state import state

# Number of ranks and this rank, from the variables of the launcher
MPI_SIZE = int(next(filter(None, map(os.environ.get, scheduler.size_vars)), 1))
MPI_RANK = int(next(filter(None, map(os.environ.get, scheduler.rank_vars)), 0))
MPI_ROOT = MPI_RANK == 0


def mpi_barrier(name: str) -> None:
    """Wait until every rank has reached `name`, using one marker file per rank.

    The markers are in TMP, on the shared case directory, which each job empties.
    """
    folder = state.tmp / "mpi" / f"{state.restart_no}.{name}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / str(MPI_RANK)).touch()
    while len(os.listdir(folder)) < MPI_SIZE:
        if (folder.parent / "failed").exists():
            raise RuntimeError(f"A rank failed before barrier {name}; see LOGS/regrid")
        time.sleep(1)


def mpi_mark_failed() -> None:
    """Release the ranks that are waiting in mpi_barrier()."""
    (state.tmp / "mpi").mkdir(parents=True, exist_ok=True)
    (state.tmp / "mpi" / "failed").touch()


def mpi_rank_share(items: list) -> list:
    """The items of this rank, dealt back and forth (0 1 1 0), so that no rank gets
    all the large ones that come first."""
    turn = 2 * MPI_SIZE
    return items[MPI_RANK::turn] + items[turn - 1 - MPI_RANK :: turn]
