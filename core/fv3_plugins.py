"""The plugins file and the plugins of pyUFS.

``plugins_config`` in run_config.yaml names a YAML file whose sections are the plugins
of core/plugins and their settings. The cold start reads it with ``load``, which
checks it and stores the settings with their defaults in ``state.plugins``; restarts
and the regridding stage never read the file again. ``apply_plugins`` runs the active
plugins in a fixed order, at the cold start and at each restart segment, after the
namelists are written. The settings of a plugin are the ``Config`` dataclass of its
module. See core/plugins/README.md.
"""

from __future__ import annotations

from dataclasses import asdict
from difflib import get_close_matches
from pathlib import Path

from fv3_namelists import update_nml
from fv3_state import state
from fv3_utils import load_config
from plugins.pamip import Config as pamip_config
from plugins.pamip import main as apply_pamip
from plugins.sm_perturbations import Config as sm_perturbations_config
from plugins.sm_perturbations import main as apply_sm_perturbations
from plugins.sst_perturbation import Config as sst_perturbation_config
from plugins.sst_perturbation import main as apply_sst_perturbation

CONFIGS = {
    "pamip": pamip_config,
    "sst_perturbation": sst_perturbation_config,
    "sm_perturbations": sm_perturbations_config,
}


def load(path: Path, includes: list[str] | None = None) -> dict[str, dict]:
    """Read the plugins file into ``{plugin: settings}`` with the defaults filled in,
    the form stored in state.plugins. A section ``true`` enables a plugin with its
    defaults; null, false and empty sections are dropped. An unknown plugin or setting
    stops the run. The resolved paths of the files it includes are appended to
    ``includes`` when it is given."""
    plugins = {}
    for name, settings in load_config(path, includes=includes).items():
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


def apply_plugins() -> None:
    """Run the active plugins in a fixed order, at the cold start and at each restart
    segment, after the namelists are written and before the tables, fixed files and
    run script."""
    active = state.plugins

    if state.restart_no == 0 and "pamip" in active:
        settings = apply_pamip(pamip_config(**active["pamip"]), state)
        update_nml(settings)

    if state.restart_no == 0 and "sst_perturbation" in active:
        # After pamip: perturbs the SST climatology that pamip may have set
        config = sst_perturbation_config(**active["sst_perturbation"])
        settings = apply_sst_perturbation(config, state)
        update_nml(settings)

    if "sm_perturbations" in active:
        # After pamip: sees the sea-ice mask and soil temperature that pamip sets
        config = sm_perturbations_config(**active["sm_perturbations"])
        apply_sm_perturbations(config, state)
