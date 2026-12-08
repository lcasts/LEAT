"""Runs one LEAT calculation for the GUI (gui.py) in its own process.

Usage: python scripts/gui_runner.py <run_folder>

<run_folder>/run_settings.json holds the config values set in the GUI. The
scenario is read from <run_folder>/scenarios.xlsx and all results are written
into <run_folder>. Values that the GUI does not set keep the value of
input_data/config.py. An own trajectory (<run_folder>/user_trajectory.csv)
replaces the trajectory calculation.
"""
import json
import os
import runpy
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main(run_folder):
    run_folder = os.path.abspath(run_folder)
    os.chdir(ROOT)
    sys.path.insert(0, ROOT)

    with open(os.path.join(run_folder, "run_settings.json"), encoding="utf-8") as f:
        settings = json.load(f)

    # 1) Config of input_data/config.py plus the GUI values
    from scripts import config_compat  # noqa: F401  (also applies the defaults)
    from input_data import config

    for name, value in settings.get("config", {}).items():
        setattr(config, name, value)
    config.t_span = (0, config.t_max)

    out = {
        "output_data_folder_path_trajectory": "trajectory",
        "output_data_folder_path_nasa_cea": "emissions",
        "output_data_folder_path_excel": os.path.join("data_raw", "excel"),
        "output_data_folder_path_raw": os.path.join("data_raw", "txt"),
    }
    for name, sub in out.items():
        path = os.path.join(run_folder, sub)
        os.makedirs(path, exist_ok=True)
        setattr(config, name, path + os.sep)
    config.file_name_scenarios = os.path.join(run_folder, "scenarios.xlsx")
    config.all_scenarios = True
    config.user_defined_scenarios = []

    # 2) Own trajectory: complete the LEAT input format if required
    user_trajectory = os.path.join(run_folder, "user_trajectory.csv")
    if settings.get("use_user_trajectory"):
        config.use_external_trajectory_data = True
        config.file_name_ext_trajectory = prepare_user_trajectory(user_trajectory, run_folder, settings)
        if "scripts.data_processing" in sys.modules:   # imported above with the former file name
            sys.modules["scripts.data_processing"].file_name_ext_trajectory = config.file_name_ext_trajectory
    else:
        config.use_external_trajectory_data = False

    # 3) Own booster return template for this run
    template = os.path.join(run_folder, "recovery_template.csv")
    if settings.get("use_recovery_template") and os.path.exists(template):
        from scripts import trajectory_recovery
        trajectory_recovery.recovery_template_file = template
        print(f"Own booster return template: {template}")

    # 4) Run main.py with this config
    runpy.run_path(os.path.join(ROOT, "main.py"), run_name="__main__")
    print("LEAT GUI run finished.")


def prepare_user_trajectory(path, run_folder, settings):
    """Returns a trajectory file in the LEAT input format.

    Required columns: t [s], h [km], lon [deg], lat [deg], v [m/s], d_m [kg]
    (propellant burnt since the previous row; with fill_d_m it is taken from
    the nominal mass flow of the phases). Optional: date. The columns
    active_phases and time_interval are derived from the phases of the
    scenario's launch vehicle if they are missing.
    """
    import pandas as pd
    from scripts import data_processing

    df = pd.read_csv(path)
    required = ["t", "h", "lon", "lat", "v"] + ([] if settings.get("fill_d_m") else ["d_m"])
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Own trajectory: missing columns {missing} (required: {required})")
    if "active_phases" in df.columns and "time_interval" in df.columns and "d_m" in df.columns:
        return path

    df_emission_indices, df_scenarios, df_launch_sites, df_launch_vehicles, _ = data_processing.get_input_data()
    scenario_name = df_scenarios.index[0]
    df_phases = data_processing.phases(scenario_name, df_scenarios, df_launch_vehicles)
    df = df.sort_values("t").reset_index(drop=True)
    if "d_m" not in df.columns:
        # Nominal mass flow of each phase (no throttling): burnt mass / burn time, times the overlap with the row
        t = df["t"].to_numpy(float)
        d_m = [0.0]
        for t0, t1 in zip(t[:-1], t[1:]):
            m = 0.0
            for _, ph in df_phases.iterrows():
                overlap = min(t1, ph["time_end"]) - max(t0, ph["time_start"])
                if overlap > 0:
                    m += (ph["mass_start"] - ph["mass_burnout"]) / (ph["time_end"] - ph["time_start"]) * overlap
            d_m.append(m)
        df["d_m"] = d_m
        print(f"Own trajectory: d_m from the nominal mass flow of the phases, {df['d_m'].sum():.0f} kg in total.")
    if "date" not in df.columns:
        start = pd.to_datetime(df_scenarios.loc[scenario_name, "date"])
        df["date"] = (start + pd.to_timedelta(df["t"] - df["t"].iloc[0], unit="s")).dt.strftime("%Y-%m-%d %H:%M:%S")
    df_clean = data_processing.emission_preprocessing_data(df, df_phases)
    target = os.path.join(run_folder, "trajectory", "user_trajectory_input.csv")
    df_clean.to_csv(target, index=False)
    print(f"Own trajectory: {len(df_clean)} rows, phases assigned from {df_scenarios.loc[scenario_name, 'launch_vehicle']}.")
    return target


if __name__ == "__main__":
    main(sys.argv[1])
