"""Backward compatibility for configuration names renamed in LEAT V1.2.0.

V1.2.0 renamed "emission factors" to "emission indices" (as in the GMD paper).
A config.py from an older version still works: the old names are mapped to the
new ones and a FutureWarning is shown. Options added after V1.0.0 that are missing
in an older config.py get their default value (see CONFIG_DEFAULTS) with a warning.
Import this module before ``from input_data.config import *`` (see main.py).
"""
import os
import warnings

import input_data.config as config

# Old config name -> new config name
DEPRECATED_CONFIG_NAMES = {
    "use_emission_factors": "use_emission_indices",
    "emission_factor_method": "emission_index_method",
    "file_name_emission_factors": "file_name_emission_indices",
    "sheet_name_emission_factors": "sheet_name_emission_indices",
}

# Old input file and sheet names, tried when the configured ones are not found
DEPRECATED_FILE_NAMES = {"emission_factors.xlsx": "emission_indices.xlsx"}
DEPRECATED_SHEET_NAMES = {"Emission_Factors": "Emission_Indices"}


# Options added after V1.0.0 and their defaults (same values as in input_data/config.py).
# Used only if an older config.py does not define them.
CONFIG_DEFAULTS = {
    "use_emission_indices": True,
    "emission_index_method": "Barker2024_seco",
    "file_name_emission_indices": "emission_indices.xlsx",
    "sheet_name_emission_indices": "Emission_Indices",
    "cea_backend": os.environ.get("LEAT_CEA_BACKEND", "open"),
    "cea_open_folder_path": os.path.join("NASA_CEA", "open"),
    "cantera_skip_failed_engines": False,
    "calculate_recovery": False,
    "recovery_shock": True,
    "recovery_nox_t_min": 800.0,
    "problem_hotgas_calculation": "shock",
    "shock_flags": "inc eq",
    "shock_state": "inc_eq",
    "shock_ions": False,
    "shock_debug": False,
    "shock_mach_min": 1.05,
    "shock_input": "u1",
    "afterburning_state": "static",
    "recovery_site_aliases": {"VS-SLC4E": "VSFBS-SLC4E", "VSFVS-SLC4E": "VSFBS-SLC4E", "SB-OLPA": "STB-OLP1"},
    "launch_vehicle_aliases": {},
    "boltzmann_constant": 1.380649e-23,
    "universal_gas_constant": 8.314462618,
    "monatomic_species": {"O", "He", "H", "Ar", "N"},
    "afterburning_temperature_per_engine": False,
    "afterburning_balance": "gross",
}


def deprecation_warning(message):
    warnings.warn(message + " This fallback will be removed in a future version.", FutureWarning, stacklevel=3)


def apply_deprecated_config_names(cfg=config):
    """Copy values of old config names to the new names and warn."""
    for old_name, new_name in DEPRECATED_CONFIG_NAMES.items():
        if not hasattr(cfg, old_name):
            continue
        old_value = getattr(cfg, old_name)
        if hasattr(cfg, new_name):
            if getattr(cfg, new_name) != old_value:
                deprecation_warning(
                    f"config.py defines both '{old_name}' (deprecated) and '{new_name}'; "
                    f"'{new_name}' = {getattr(cfg, new_name)!r} is used, '{old_name}' = {old_value!r} is ignored.")
            continue
        setattr(cfg, new_name, old_value)
        deprecation_warning(f"config.py: '{old_name}' is deprecated, rename it to '{new_name}'.")


def resolve_input_file(folder, file_name):
    """Return the path of an input file; fall back to the renamed or old file name with a warning."""
    import os
    path = os.path.join(folder, file_name)
    if os.path.exists(path):
        return path
    renames = {**DEPRECATED_FILE_NAMES, **{new: old for old, new in DEPRECATED_FILE_NAMES.items()}}
    if file_name in renames:
        alternative = os.path.join(folder, renames[file_name])
        if os.path.exists(alternative):
            deprecation_warning(f"Input file '{file_name}' not found, using '{renames[file_name]}' instead; "
                                f"update file_name_emission_indices in config.py.")
            return alternative
    raise FileNotFoundError(f"Input file '{path}' not found. Since LEAT V1.2.0 the emission index input "
                            f"file is called 'emission_indices.xlsx' (formerly 'emission_factors.xlsx').")


def resolve_sheet_name(path, sheet_name):
    """Return the sheet name to read; fall back to the renamed or old sheet name with a warning."""
    import pandas as pd
    sheets = pd.ExcelFile(path).sheet_names
    if sheet_name in sheets:
        return sheet_name
    renames = {**DEPRECATED_SHEET_NAMES, **{new: old for old, new in DEPRECATED_SHEET_NAMES.items()}}
    if sheet_name in renames and renames[sheet_name] in sheets:
        deprecation_warning(f"Sheet '{sheet_name}' not found in '{path}', using '{renames[sheet_name]}' instead; "
                            f"update sheet_name_emission_indices in config.py.")
        return renames[sheet_name]
    raise ValueError(f"Sheet '{sheet_name}' not found in '{path}' (available: {sheets}). Since LEAT V1.2.0 "
                     f"the sheet is called 'Emission_Indices' (formerly 'Emission_Factors').")


def apply_config_defaults(cfg=config):
    """Set options missing in an older config.py to their default value and warn once."""
    missing = [name for name in CONFIG_DEFAULTS if not hasattr(cfg, name)]
    for name in missing:
        setattr(cfg, name, CONFIG_DEFAULTS[name])
    if missing:
        warnings.warn("config.py does not define " + ", ".join(missing) + "; their default values "
                      "are used (see scripts/config_compat.py and the current input_data/config.py).",
                      UserWarning, stacklevel=2)


apply_deprecated_config_names()
apply_config_defaults()
