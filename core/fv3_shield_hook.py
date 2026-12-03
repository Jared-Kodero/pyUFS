"""Log the SHiELD step of a segment and record it in state.yaml.

Run by launchers/shield_hook, which case_run.sh calls with ``0`` before the
SHiELD launcher and ``-1`` after it. ``-1`` reads the model exit code from
the exit_code file written by the launcher. Nothing here changes the exit code.
"""

import logging
import sys
import time

from fv3_state import (
    load_fv3_state,
    save_fv3_state,
    setup_logging,
    state,
)
from fv3_utils import hours_since, parse_datetime

log = logging.getLogger("SHIELD")


def main(step: str) -> None:
    n = state.restart_no
    label = f"Segment {n}/{state.total_restarts - 1}" if state.resubmit else "Run"
    begin = parse_datetime(state.model_start_time[n], cycle=False)
    end = parse_datetime(state.model_end_time[n], cycle=False)

    if step == "0":
        state.shield_start_time = time.time()
        save_fv3_state()
        log.info(
            "%s Running (%s - %s)",
            label,
            f"{begin:%Y-%m-%d %HZ}",
            f"{end:%Y-%m-%d %HZ}",
        )
        return

    code = int((state.case_dir / "exit_code").read_text())
    hours = hours_since(state.shield_start_time)
    if code != 0:
        log_file = state.logs / "shield" / f"shield_{n:03d}.log"
        log.error(
            "%s Failed after %.2f h (exit %d); see %s", label, hours, code, log_file
        )
        state.exit_code[n] = code
        save_fv3_state()
        return

    days = (end - begin).total_seconds() / 86400
    # CPMIP (Balaji et al. 2017): SYPD = simulated years / wall-clock days,
    # CHSY = 24 * cores / SYPD.
    sypd = (days / 365) / (hours / 24)
    state.exit_code[n] = code
    state.shield_run_hours[n] = round(hours, 2)
    state.sypd[n] = round(sypd, 2)
    save_fv3_state()
    log.info(
        "%s Finished in %.2f h: %.1f days simulated, SYPD %.2f, CHSY %.0f",
        label,
        hours,
        days,
        sypd,
        24 * state.n_cpus * state.n_cpus_per_task / sypd,
    )


if __name__ == "__main__":
    setup_logging()
    load_fv3_state()
    main(sys.argv[1])
