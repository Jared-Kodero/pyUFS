"""Driver of the optional experiments.

``plugins_config`` of run_config.yaml names the plugins file. launchers/case_submit.py
checks it with ``load_plug``. Run as a script, this module reads the key from state.yaml and
applies the file to a case that the core driver has staged. ``main`` calls each built-in
plugin by name, in a fixed order, and then the user plugins of ``plugins/`` in the submit
directory, in the order of the plugins file, on the segments of their ``apply_on_restarts``.
"""

import importlib
import logging
import os
import sys
from dataclasses import asdict
from difflib import get_close_matches
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "core"))

import sm_perturbations
import sst_perturbation
import sst_sic_forcing
from fv3_fixed_files import update_fixed_files
from fv3_namelists import update_nml
from fv3_state import load_fv3_state, setup_logging, state
from fv3_utils import dump_yaml, load_config, runtime_env_vars

log = logging.getLogger("PLUGINS")

CONFIGS = {
    "sst_sic_forcing": sst_sic_forcing.Config,
    "sst_perturbation": sst_perturbation.Config,
    "sm_perturbations": sm_perturbations.Config,
}


def load_plug(path: str | Path, submit_dir: Path) -> dict[str, dict]:
    """Read a plugins file into ``{plugin: settings}`` with the defaults filled in.

    A section ``true`` enables a plugin with its defaults; null, false and empty
    sections are dropped. An unknown plugin or setting stops the run.
    """
    user_dir = submit_dir / "plugins"
    sys.path.append(str(user_dir))
    path = submit_dir / Path(os.path.expandvars(path)).expanduser()
    plugins = {}
    known = [*CONFIGS, *sorted(file.stem for file in user_dir.glob("*.py"))]
    for name, settings in load_config(path).items():
        if name not in known:
            message = f"Unknown plugin `{name}` in {path}. Known: {tuple(known)}."
            if match := get_close_matches(name, known, n=1):
                message += f" Did you mean {match[0]!r}?"
            raise ValueError(message)
        if settings is True:
            settings = {}
        elif not settings:
            continue
        if not isinstance(settings, dict):
            raise TypeError(f"Plugin `{name}` in {path} must be a mapping.")
        extra = {}
        if name not in CONFIGS:  # the driver selects the segments of user plugins
            segments = settings.pop("apply_on_restarts", [])
            if segments != "all":
                segments = [segments] if isinstance(segments, int) else segments or []
                segments = [int(s) for s in segments]
            extra = {"apply_on_restarts": segments}
        config = CONFIGS.get(name) or importlib.import_module(name).Config
        try:
            plugins[name] = asdict(config(**settings)) | extra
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
        plugins = state.plugins_config
        dump_yaml(load_plug(plugins, state.submit_dir) if plugins else {}, saved)
    elif state.plugins_config and not saved.exists():
        raise FileNotFoundError(f"{saved} not found; it is written at the cold start")
    active = load_plug(saved, state.submit_dir) if saved.exists() else {}
    if not active:
        return

    state.update(runtime_env_vars())

    if cold and "sst_sic_forcing" in active:
        config = sst_sic_forcing.Config(**active["sst_sic_forcing"])
        updates = sst_sic_forcing.main(config, state)
        update_nml(updates)
        if any(updates.values()):
            log.info("Applied sst_sic_forcing")

    if cold and "sst_perturbation" in active:
        # After sst_sic_forcing: perturbs the SST climatology that sst_sic_forcing may have set
        config = sst_perturbation.Config(**active["sst_perturbation"])
        updates = sst_perturbation.main(config, state)
        update_nml(updates)

    if "sm_perturbations" in active:
        # After sst_sic_forcing: sees the sea-ice mask and soil temperature that sst_sic_forcing sets
        config = sm_perturbations.Config(**active["sm_perturbations"])
        updates = sm_perturbations.main(config, state)
        update_nml(updates)

    for name, settings in active.items():
        if name in CONFIGS:
            continue
        segments = settings.pop("apply_on_restarts")
        # As for sst_sic_forcing, 0 includes the cold start of a case from restart files
        if (
            segments == "all"
            or state.restart_no in segments
            or (cold and 0 in segments)
        ):
            module = importlib.import_module(name)
            config = module.Config(**settings)
            updates = module.main(config, state)
            update_nml(updates)
            log.info("Applied %s", name)

    update_fixed_files()  # the CO2 table follows ictm, which sst_sic_forcing sets


if __name__ == "__main__":
    main()
