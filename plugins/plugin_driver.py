"""Driver of the optional experiments.

``plugins_config`` of run_config.yaml names the plugins file. launchers/case_submit.py
checks it with ``load``. Run as a script, this module reads the key from state.yaml and
applies the file to a case that the core driver has staged. ``main`` calls each plugin
by name, in a fixed order.
"""

import logging
import os
import sys
from dataclasses import asdict
from difflib import get_close_matches
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "core"))

import pamip
import sm_perturbations
import sst_perturbation
from fv3_dirs import configure_directories
from fv3_fixed_files import update_fixed_files
from fv3_namelists import update_nml
from fv3_state import load_fv3_state, setup_logging, state
from fv3_utils import dump_yaml, load_config, runtime_env_vars

log = logging.getLogger("PLUGINS")

CONFIGS = {
    "pamip": pamip.Config,
    "sst_perturbation": sst_perturbation.Config,
    "sm_perturbations": sm_perturbations.Config,
}


def load_plug(path: str | Path) -> dict[str, dict]:
    """Read a plugins file into ``{plugin: settings}`` with the defaults filled in.

    A section ``true`` enables a plugin with its defaults; null, false and empty
    sections are dropped. An unknown plugin or setting stops the run.
    """
    path = Path(os.path.expandvars(path)).expanduser()
    plugins = {}
    for name, settings in load_config(path).items():
        if name not in CONFIGS:
            message = f"Unknown plugin `{name}` in {path}. Known: {tuple(CONFIGS)}."
            if match := get_close_matches(name, CONFIGS, n=1):
                message += f" Did you mean {match[0]!r}?"
            raise ValueError(message)
        if settings is True:
            settings = {}
        elif not settings:
            continue
        if not isinstance(settings, dict):
            raise TypeError(f"Plugin `{name}` in {path} must be a mapping.")
        try:
            plugins[name] = asdict(CONFIGS[name](**settings))
        except TypeError as error:
            raise TypeError(f"Plugin `{name}`: {error}") from error
    return plugins


def main() -> None:
    setup_logging()
    load_fv3_state()
    saved = state.case_dir / "plugins.yaml"
    # A case started from restart files is a cold start that ends at segment N.
    cold = state.restart_no == 0 or bool(os.environ.get("CASE_RESTART_DIR"))
    if cold:
        dump_yaml(
            load_plug(state.plugins_config) if state.plugins_config else {}, saved
        )
    elif state.plugins_config and not saved.exists():
        raise FileNotFoundError(f"{saved} not found; it is written at the cold start")
    active = load_plug(saved) if saved.exists() else {}
    if not active:
        return

    log.info("Plugins: %s", ", ".join(active))
    state.update(runtime_env_vars())
    configure_directories(state)

    if cold and "pamip" in active:
        config = pamip.Config(**active["pamip"])
        update_nml(pamip.main(config, state))

    if cold and "sst_perturbation" in active:
        # After pamip: perturbs the SST climatology that pamip may have set
        config = sst_perturbation.Config(**active["sst_perturbation"])
        update_nml(sst_perturbation.main(config, state))

    if "sm_perturbations" in active:
        # After pamip: sees the sea-ice mask and soil temperature that pamip sets
        config = sm_perturbations.Config(**active["sm_perturbations"])
        sm_perturbations.main(config, state)

    update_fixed_files()  # the CO2 table follows ictm, which pamip sets


if __name__ == "__main__":
    main()
