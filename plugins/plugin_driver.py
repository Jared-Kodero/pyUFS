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
from difflib import get_close_matches
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "core"))

import sm_perturbations
import sst_sic_forcing
from fv3_fixed_files import update_fixed_files
from fv3_namelists import update_nml
from fv3_state import load_fv3_state, setup_logging, state
from fv3_utils import dump_yaml, load_config, runtime_env_vars

log = logging.getLogger("PLUGINS")

# The built-in plugins; the YAML of a plugin holds its settings with their defaults.
BUILTIN = ("sst_sic_forcing", "sm_perturbations")


def load_plug(path: str | Path, submit_dir: Path) -> dict[str, dict]:
    """Read a plugins file into ``{plugin: settings}`` with the defaults filled in.

    A section ``true`` enables a plugin with its defaults; null, false and empty
    sections are dropped. An unknown plugin or setting stops the run.
    """
    user_dir = submit_dir / "plugins"
    sys.path.append(str(user_dir))
    path = submit_dir / Path(os.path.expandvars(path)).expanduser()
    specs = {
        file.stem: load_config(file) for file in sorted(user_dir.glob("*.yaml"))
    } | {
        name: load_config(Path(__file__).with_name(f"{name}.yaml")) for name in BUILTIN
    }
    plugins = {}
    for name, settings in load_config(path).items():
        if name not in specs:
            message = f"Unknown plugin `{name}` in {path}. Known: {tuple(specs)}."
            if match := get_close_matches(name, specs, n=1):
                message += f" Did you mean {match[0]!r}?"
            raise ValueError(message)
        if settings is True:
            settings = {}
        elif not settings:
            continue
        if not isinstance(settings, dict):
            raise TypeError(f"Plugin `{name}` in {path} must be a mapping.")
        if unknown := settings.keys() - specs[name].keys():
            message = f"Unknown setting {sorted(unknown)} of plugin `{name}`."
            raise ValueError(f"{message} Known: {tuple(specs[name])}.")
        plugins[name] = specs[name] | settings
        if name not in BUILTIN and "apply_on_restarts" in plugins[name]:
            segments = plugins[name]["apply_on_restarts"] or []
            if segments != "all":
                segments = [segments] if isinstance(segments, int) else segments
                segments = [int(s) for s in segments]
            plugins[name]["apply_on_restarts"] = segments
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
        updates = sst_sic_forcing.main(active["sst_sic_forcing"], state)
        update_nml(updates)
        if any(updates.values()):
            log.info("Applied sst_sic_forcing")

    if "sm_perturbations" in active:
        # After sst_sic_forcing: sees the sea-ice mask and soil temperature that sst_sic_forcing sets
        updates = sm_perturbations.main(active["sm_perturbations"], state)
        update_nml(updates)

    for name, settings in active.items():
        if name in BUILTIN:
            continue
        segments = settings.pop("apply_on_restarts", "all")
        # As for sst_sic_forcing, 0 includes the cold start of a case from restart files
        if (
            segments == "all"
            or state.restart_no in segments
            or (cold and 0 in segments)
        ):
            module = importlib.import_module(name)
            updates = module.main(settings, state)
            update_nml(updates)
            log.info("Applied %s", name)

    update_fixed_files()  # the CO2 table follows ictm, which a plugin may set


if __name__ == "__main__":
    main()
