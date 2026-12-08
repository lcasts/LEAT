"""LEAT GUI (beta test): input of one launch, run of LEAT and display of the results.

Start from the LEAT folder with
    streamlit run gui.py
The GUI writes each run into output_data/gui/<date>_<scenario>/ and leaves
input_data/config.py and the input files unchanged.
"""
import ast
import datetime as dt
import glob
import json
import os
import re
import subprocess
import sys
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = os.path.dirname(os.path.abspath(__file__))
INPUT = os.path.join(ROOT, "input_data")
GUI_RUNS = os.path.join(ROOT, "output_data", "gui")
RUNNER = os.path.join(ROOT, "scripts", "gui_runner.py")
COASTLINE = os.path.join(ROOT, "scripts", "gui_data", "coastline_110m.json")
R_EARTH_KM = 6378.388

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# Plot style of the LEAT/REAT figures of the dissertation (matplotlib): fixed colour per species
# (Paul Tol vibrant), other species in the fixed Okabe-Ito order, open axes, light major grid.
SPECIES_COLORS = {
    "CO2": "#0077BB", "H2O": "#33BBEE", "CO": "#EE7733", "H2": "#009988",
    "OH": "#CC3311", "O2": "#EE3377", "O": "#000000", "HO2": "#AA3377",
    "H2O2": "#997700", "AL2O3(a)": "#882255", "AL2O3(L)": "#CC6677", "HCL": "#117733",
    "C(gr)": "#332288",
}
SERIES = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000", "#7B3294"]
FONT = "TeX Gyre Heros, Nimbus Sans, Helvetica, Arial, sans-serif"
EMISSION_SCALE = [[0.0, "#FFF7BC"], [0.25, "#FEC44F"], [0.5, "#FB9A29"], [0.75, "#CC4C02"], [1.0, "#662506"]]  # Tol YlOrBr
TRAJECTORY_COLOR = "#0077BB"
RECOVERY_COLOR = "#EE3377"
GRID = "rgba(0, 0, 0, 0.14)"
TEXT2 = "#666666"

TRAJECTORY_COLUMNS = ["t", "h", "date", "lon", "lat", "v", "d_m", "active_phases", "time_interval"]
NON_SPECIES = set(TRAJECTORY_COLUMNS) | {"total_sum_species", "x", "s", "m", "gamma", "p", "rho", "temp", "F", "kappa", "r_mix"}
SCENARIO_COLUMNS = ["launch_vehicle", "date", "launch_site", "azimuth", "mass_payload", "h_gt_start", "h_gt_end",
                    "gamma_gt_total", "t_startup", "t_fr_start", "t_fr_end", "force_reduced"]
OPTIONAL_SCENARIO_COLUMNS = ["h_break_km", "t_recovery_end", "recovery_landing_burn"]
EMISSION_TYPES = {"Emission_Indices": "Emission indices", "NASA_CEA_Equilibrium": "NASA CEA equilibrium",
                  "NASA_CEA_Frozen": "NASA CEA frozen", "Cantera": "Cantera"}

st.set_page_config(page_title="LEAT (GUI beta)", layout="wide")


# ---------------------------------------------------------------- input data
@st.cache_resource
def load_config():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from scripts import config_compat  # noqa: F401
        from input_data import config
    return config


@st.cache_data
def read_sheet(path, sheet, index_col=0):
    return pd.read_excel(path, sheet_name=sheet, index_col=index_col)


@st.cache_data
def emission_index_methods():
    df = pd.read_excel(os.path.join(INPUT, "emission_indices.xlsx"), sheet_name="Emission_Indices")
    return sorted(df["method"].dropna().astype(str).unique())


@st.cache_data
def coastlines():
    with open(COASTLINE, encoding="utf-8") as f:
        return json.load(f)["lines"]


def input_files(pattern):
    return sorted(os.path.basename(p) for p in glob.glob(os.path.join(INPUT, pattern)))


# ---------------------------------------------------------------- geometry
def to_xyz(lon, lat, h_km, exaggeration=1.0):
    lon, lat = np.radians(np.asarray(lon, float)), np.radians(np.asarray(lat, float))
    r = 1.0 + np.asarray(h_km, float) * exaggeration / R_EARTH_KM
    return r * np.cos(lat) * np.cos(lon), r * np.cos(lat) * np.sin(lon), r * np.sin(lat)


def path_length_km(df):
    """Length of each row's trajectory segment (ground distance and altitude change) [km]."""
    lon, lat, h = np.radians(df["lon"].to_numpy(float)), np.radians(df["lat"].to_numpy(float)), df["h"].to_numpy(float)
    dlat, dlon = np.diff(lat, prepend=lat[0]), np.diff(lon, prepend=lon[0])
    a = np.sin(dlat / 2) ** 2 + np.cos(lat) * np.cos(np.roll(lat, 1)) * np.sin(dlon / 2) ** 2
    a[0] = 0.0
    ground = 2 * (R_EARTH_KM + h) * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    return np.hypot(ground, np.diff(h, prepend=h[0]))


SCENE_SCALE = 0.5   # plotly scene units per Earth radius (aspectmode "data")


def camera(frames, exaggeration, zoom):
    """View from the south, tilted onto the trajectory: north up, altitude towards the viewer."""
    pts = np.vstack([np.column_stack(to_xyz(f["lon"], f["lat"], f["h"], exaggeration)) for f in frames])
    c = pts.mean(axis=0)
    n = c / np.linalg.norm(c)
    north = np.array([0.0, 0.0, 1.0]) - n[2] * n
    north = north / np.linalg.norm(north) if np.linalg.norm(north) > 1e-9 else np.array([1.0, 0.0, 0.0])
    view = 0.8 * n - 0.6 * north
    extent = max(np.linalg.norm(pts - c, axis=1).max(), 0.01)
    eye = c + view * 3.0 * extent / zoom
    as_dict = lambda v: dict(x=float(v[0] * SCENE_SCALE), y=float(v[1] * SCENE_SCALE), z=float(v[2] * SCENE_SCALE))
    return dict(eye=as_dict(eye), center=as_dict(c), up=as_dict(n))


def globe_figure(cam):
    fig = go.Figure()
    u, v = np.linspace(0, 2 * np.pi, 120), np.linspace(-np.pi / 2, np.pi / 2, 60)
    uu, vv = np.meshgrid(u, v)
    r = 0.998
    fig.add_trace(go.Surface(x=r * np.cos(vv) * np.cos(uu), y=r * np.cos(vv) * np.sin(uu), z=r * np.sin(vv),
                             surfacecolor=np.zeros_like(uu), colorscale=[[0, "#dde8f2"], [1, "#dde8f2"]],
                             showscale=False, hoverinfo="skip", lighting=dict(ambient=0.85, diffuse=0.3, specular=0.05)))
    xs, ys, zs = [], [], []
    for line in coastlines():
        arr = np.array(line)
        x, y, z = to_xyz(arr[:, 0], arr[:, 1], 0.0)
        xs += list(x) + [None]; ys += list(y) + [None]; zs += list(z) + [None]
    fig.add_trace(go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", line=dict(color="#7d8a96", width=1.5),
                               hoverinfo="skip", showlegend=False))
    xs, ys, zs = [], [], []
    for lon in range(-180, 180, 30):
        x, y, z = to_xyz(np.full(91, lon), np.linspace(-90, 90, 91), 0.0)
        xs += list(x) + [None]; ys += list(y) + [None]; zs += list(z) + [None]
    for lat in range(-60, 90, 30):
        x, y, z = to_xyz(np.linspace(-180, 180, 181), np.full(181, lat), 0.0)
        xs += list(x) + [None]; ys += list(y) + [None]; zs += list(z) + [None]
    fig.add_trace(go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", line=dict(color="#c3ced8", width=1),
                               hoverinfo="skip", showlegend=False))
    fig.update_layout(
        scene=dict(xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False),
                   aspectmode="data", bgcolor="white",
                   camera=cam),
        margin=dict(l=0, r=0, t=10, b=0), height=640, paper_bgcolor="white", font=dict(family=FONT, size=13, color="black"),
        legend=dict(orientation="h", yanchor="bottom", y=0.01, xanchor="left", x=0.01))
    return fig


def with_previous(frame, cols):
    """Adds <col>_prev: the value of the previous row (row i covers the step from row i-1 to row i)."""
    out = frame.copy()
    for c in cols:
        out[c + "_prev"] = out[c].shift(1).fillna(out[c].iloc[0])
    return out


def binned(data, coord, edges, species):
    """Distributes each row's emission evenly over the interval [coord_prev, coord] it covers and sums per bin."""
    a = np.minimum(data[coord + "_prev"].to_numpy(float), data[coord].to_numpy(float))
    b = np.maximum(data[coord + "_prev"].to_numpy(float), data[coord].to_numpy(float))
    width = np.diff(edges)
    point = (b - a) < 1e-9 * max(edges[-1] - edges[0], 1e-9)
    lo, hi = edges[:-1][None, :], edges[1:][None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        share = np.clip(np.minimum(b[:, None], hi) - np.maximum(a[:, None], lo), 0, None) / (b - a)[:, None]
    idx = np.clip(np.searchsorted(edges, a, side="right") - 1, 0, len(width) - 1)
    share[point] = 0.0
    share[point, idx[point]] = 1.0
    mass = data[species].to_numpy(float)
    return pd.DataFrame(share.T @ mass / width[:, None], index=edges[:-1] + width / 2, columns=species)


def pdf_button(box, make_pdf, file_name, key):
    """Download button for the matplotlib PDF of a plot (dissertation format); the PDF is made on click."""
    box.download_button("PDF (160 mm, dissertation format)", data=make_pdf, file_name=file_name,
                        mime="application/pdf", key=key, icon=":material/download:")


def species_colors(species):
    """Fixed colour per species as in the dissertation figures; others take the Okabe-Ito order."""
    fallback = iter(c for c in SERIES if c not in SPECIES_COLORS.values())
    return {s: SPECIES_COLORS.get(s) or next(fallback, "#555555") for s in species}


def base_layout(fig, xtitle, ytitle, height=380, xlog=False):
    """Matplotlib look of the dissertation: open axes, outside ticks, light major grid, legend without frame."""
    axis = dict(showline=True, linecolor="black", linewidth=0.8, mirror=False, ticks="outside", tickcolor="black",
                ticklen=4, tickwidth=0.8, showgrid=True, gridcolor=GRID, gridwidth=0.5, zeroline=False,
                title_font=dict(size=14), tickfont=dict(size=13), exponentformat="power")
    fig.update_layout(template="none", height=height, margin=dict(l=70, r=20, t=30, b=55),
                      font=dict(family=FONT, size=13, color="black"), hovermode="closest",
                      paper_bgcolor="white", plot_bgcolor="white",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
                                  bgcolor="rgba(0,0,0,0)", borderwidth=0))
    fig.update_xaxes(title=xtitle, type="log" if xlog else "linear", **axis)
    if xlog:
        fig.update_xaxes(dtick=1, minor=dict(ticks="outside", ticklen=2, tickcolor="black", showgrid=False))
    fig.update_yaxes(title=ytitle, **axis)
    return fig


# ---------------------------------------------------------------- runs
def run_folders():
    folders = [p for p in glob.glob(os.path.join(GUI_RUNS, "*")) if os.path.isdir(p)]
    return sorted(folders, reverse=True)


def emission_files(folder):
    files = {}
    for path in sorted(glob.glob(os.path.join(folder, "emissions", "EMIS_*.csv"))):
        name = os.path.basename(path)[5:-4]
        name = re.sub(r"\(\d+\)$", "", name)
        for key, label in EMISSION_TYPES.items():
            if name.endswith("_" + key):
                files[f"{name[:-len(key) - 1]}  |  {label}"] = path
    return files


def strip_ansi(text):
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


def new_run_folder(scenario_name):
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", scenario_name)
    return os.path.join(GUI_RUNS, dt.datetime.now().strftime("%Y-%m-%d_%H%M%S") + "_" + name)


def start_run(scenario_row, settings, user_trajectory, recovery_template=None, folder=None):
    folder = folder or new_run_folder(scenario_row["scenario"])
    os.makedirs(folder, exist_ok=True)
    df = pd.DataFrame([scenario_row]).set_index("scenario")
    df["note"] = "LEAT GUI"
    df.to_excel(os.path.join(folder, "scenarios.xlsx"), sheet_name="scenarios")
    if user_trajectory is not None:
        user_trajectory.to_csv(os.path.join(folder, "user_trajectory.csv"), index=False)
    if recovery_template is not None:
        recovery_template.to_csv(os.path.join(folder, "recovery_template.csv"), index=False)
    with open(os.path.join(folder, "run_settings.json"), "w", encoding="utf-8") as f:
        json.dump(settings, f, indent=2)
    return folder


def run_leat(folder, log_box):
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    lines = []
    with open(os.path.join(folder, "run.log"), "w", encoding="utf-8") as log:
        proc = subprocess.Popen([sys.executable, "-u", RUNNER, folder], cwd=ROOT, env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace")
        for line in proc.stdout:
            line = strip_ansi(line.rstrip())
            log.write(line + "\n")
            lines.append(line)
            log_box.code("\n".join(lines[-40:]), language=None)
        proc.wait()
    return proc.returncode


def beta_note():
    st.warning("Beta test: the GUI is new in LEAT V1.2.0 and still in testing. The results come from the same "
               "LEAT code as python main.py; please check important results against a main.py run.", icon="⚠️")


# ---------------------------------------------------------------- input page
def scenario_tab(cfg):
    c1, c2, c3 = st.columns(3)
    scen_files = input_files("scenarios*.xlsx")
    lv_files = input_files("LV_Database*.xlsx")
    scen_file = c1.selectbox("Scenario file (template)", scen_files,
                             index=scen_files.index(cfg.file_name_scenarios) if cfg.file_name_scenarios in scen_files else 0)
    lv_file = c2.selectbox("Launch vehicle database", lv_files,
                           index=lv_files.index(cfg.file_name_launch_vehicle) if cfg.file_name_launch_vehicle in lv_files else 0)
    df_scen = read_sheet(os.path.join(INPUT, scen_file), "scenarios")
    template = c3.selectbox("Template scenario", list(df_scen.index))
    row = df_scen.loc[template]

    df_lv = read_sheet(os.path.join(INPUT, lv_file), "LV_Database")
    vehicles = [v for v in df_lv.index.astype(str) if v and v != "nan"]
    sites = list(read_sheet(os.path.join(INPUT, "launch_sites.xlsx"), "launch_sites").index.astype(str))

    def val(col, default=0.0):
        x = row.get(col, default)
        return default if pd.isna(x) else x

    key = f"{scen_file}|{template}|"
    st.markdown("**Launch**")
    a1, a2, a3, a4 = st.columns(4)
    scenario = {"scenario": a1.text_input("Scenario name", f"{template}_gui", key=key + "name")}
    lv = str(val("launch_vehicle", vehicles[0]))
    scenario["launch_vehicle"] = a2.selectbox("Launch vehicle", vehicles, index=vehicles.index(lv) if lv in vehicles else 0, key=key + "lv")
    site = str(val("launch_site", sites[0]))
    scenario["launch_site"] = a3.selectbox("Launch site", sites, index=sites.index(site) if site in sites else 0, key=key + "site")
    date = pd.to_datetime(val("date", "2025-01-01T00:00:00"))
    scenario["date"] = a4.text_input("Launch date (UTC)", date.strftime("%Y-%m-%dT%H:%M:%S"), key=key + "date")
    b1, b2, b3, b4 = st.columns(4)
    scenario["azimuth"] = b1.number_input("Azimuth [deg]", 0.0, 360.0, float(val("azimuth")), key=key + "az")
    scenario["mass_payload"] = b2.number_input("Payload mass [kg]", 0.0, None, float(val("mass_payload")), step=100.0, key=key + "mp")
    st.markdown("**Gravity turn and throttling**")
    g1, g2, g3, g4 = st.columns(4)
    scenario["h_gt_start"] = g1.number_input("Gravity turn start [m]", 0.0, None, float(val("h_gt_start")), key=key + "gts")
    scenario["h_gt_end"] = g2.number_input("Gravity turn end [m]", 0.0, None, float(val("h_gt_end")), key=key + "gte")
    scenario["gamma_gt_total"] = g3.number_input("Gravity turn angle [deg]", 0.0, 90.0, float(val("gamma_gt_total")), key=key + "gtg")
    scenario["t_startup"] = g4.number_input("Engine start-up time [s]", 0.0, None, float(val("t_startup")), key=key + "tsu")
    f1, f2, f3, _ = st.columns(4)
    scenario["t_fr_start"] = f1.number_input("Throttling start [s]", 0.0, None, float(val("t_fr_start")), key=key + "frs")
    scenario["t_fr_end"] = f2.number_input("Throttling end [s]", 0.0, None, float(val("t_fr_end")), key=key + "fre")
    scenario["force_reduced"] = f3.number_input("Throttled thrust [-]", 0.0, 1.0, float(val("force_reduced", 1.0)), key=key + "frf")
    with st.expander("Optional: shortened flight and booster return"):
        o1, o2, o3 = st.columns(3)
        for col, box, label in zip(OPTIONAL_SCENARIO_COLUMNS, (o1, o2, o3),
                                   ("Ascent stops at [km]", "Booster return stops at [s]", "Landing burn (1 = yes, 0 = no)")):
            x = row.get(col, np.nan)
            text = box.text_input(label + " (empty = nominal)", "" if pd.isna(x) else str(x), key=key + col)
            if text.strip():
                scenario[col] = float(text)
    return scenario, scen_file, lv_file


def trajectory_tab(cfg):
    source = st.radio("Trajectory", ["Calculate with LEAT", "Own trajectory (CSV)"], horizontal=True)
    settings, user_df = {}, None
    if source == "Calculate with LEAT":
        c1, c2, c3, c4 = st.columns(4)
        settings["t_max"] = c1.number_input("Max. simulation time [s]", 10.0, None, float(cfg.t_max), step=10.0)
        methods = ["RK45", "RK23", "DOP853", "BDF"]
        settings["numeric_method"] = c2.selectbox("Solver", methods, index=methods.index(cfg.numeric_method))
        settings["max_step"] = c3.number_input("Max. step [s]", 0.001, None, float(cfg.max_step), format="%.3f")
        settings["use_ode_break"] = c4.checkbox("Stop at altitude", bool(cfg.use_ode_break))
        d1, d2, d3, d4 = st.columns(4)
        settings["atol"] = d1.number_input("Absolute tolerance", 0.0, None, float(cfg.atol), format="%g")
        settings["rtol"] = d2.number_input("Relative tolerance", 0.0, None, float(cfg.rtol), format="%g")
        settings["height_ode_break"] = d3.number_input("Stop altitude [km]", 1.0, None, cfg.height_ode_break / 1e3) * 1e3
        st.markdown("**Data compression** (fewer rows for the emission calculation)")
        e1, e2, e3, e4 = st.columns(4)
        settings["compress_data"] = e1.checkbox("Compress", bool(cfg.compress_data))
        settings["compress_method"] = e2.selectbox("Interval by", ["height", "time"], index=["height", "time"].index(cfg.compress_method))
        settings["compress_interval"] = e3.number_input("Interval [km or s]", 0.01, None, float(cfg.compress_interval))
        settings["compress_atmosphere"] = e4.selectbox("Atmosphere", ["averages", "latest"], index=["averages", "latest"].index(cfg.compress_atmosphere))
    else:
        st.markdown(
            "CSV with one row per time step. Required columns: `t` [s], `h` [km], `lon` [deg], `lat` [deg], "
            "`v` [m/s] and `d_m` [kg] (propellant burnt since the previous row). Optional: `date`; without it the "
            "launch date of the scenario plus `t` is used. The active stages per row (`active_phases`, "
            "`time_interval`) are taken from the launch vehicle of the scenario unless the file contains them. "
            "LEAT trajectory files (`trajectory_*_input.csv`) can be used directly.")
        up = st.file_uploader("Trajectory file", type=["csv"])
        example = os.path.join(INPUT, "trajectory_2023-013_Starlink5492_input.csv")
        use_example = st.checkbox("Use the example input_data/trajectory_2023-013_Starlink5492_input.csv", value=up is None)
        if up is not None:
            user_df = pd.read_csv(up)
        elif use_example:
            user_df = pd.read_csv(example)
        if user_df is not None:
            if "d_m" not in user_df.columns and st.checkbox(
                    "No d_m column: use the nominal mass flow of the active stages (no throttling, so too high for throttled flights; Starlink example: +9 %)", value=True):
                user_df.attrs["fill_d_m"] = True
            st.dataframe(user_df.head(8), width="stretch")
            missing = [c for c in ["t", "h", "lon", "lat", "v"] if c not in user_df.columns]
            if missing:
                st.error(f"Missing columns: {missing}")
                user_df = None
    return settings, user_df


def emission_tab(cfg):
    settings = {}
    settings["calculate_emissions"] = st.checkbox("Calculate emissions", bool(cfg.calculate_emissions))
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Emission indices**")
        settings["use_emission_indices"] = st.checkbox("Use emission indices", bool(cfg.use_emission_indices))
        methods = emission_index_methods()
        settings["emission_index_method"] = st.selectbox(
            "Method", methods, index=methods.index(cfg.emission_index_method) if cfg.emission_index_method in methods else 0)
        settings["calculate_black_carbon"] = st.checkbox("Black carbon (James et al. 2021)", bool(cfg.calculate_black_carbon))
    with c2:
        st.markdown("**NASA CEA**")
        settings["use_nasa_cea"] = st.checkbox("Use NASA CEA", bool(cfg.use_nasa_cea))
        settings["cea_backend"] = st.selectbox("CEA program", ["open", "fcea2"], index=["open", "fcea2"].index(cfg.cea_backend),
                                               help="open: NASA CEA v3.3.4 (included for Windows x64), fcea2: FCEA2.exe in NASA_CEA/")
        settings["rocket_equilibrium"] = st.checkbox("Equilibrium", bool(cfg.rocket_equilibrium))
        settings["rocket_frozen"] = st.checkbox("Frozen", bool(cfg.rocket_frozen))
        settings["frozen_nfz"] = st.selectbox("Freezing point (frozen)", [1, 2, 3], index=[1, 2, 3].index(cfg.frozen_nfz),
                                              help="1 = chamber, 2 = throat, 3 = exit")
    with c3:
        st.markdown("**Cantera**")
        settings["use_cantera"] = st.checkbox("Use Cantera", bool(cfg.use_cantera))
        settings["cantera_skip_failed_engines"] = st.checkbox(
            "Skip engines Cantera cannot solve (solid propellants)", bool(cfg.cantera_skip_failed_engines))
    st.markdown("**Afterburning** (NASA CEA and Cantera)")
    a1, a2, a3, a4 = st.columns(4)
    settings["afterburning"] = a1.checkbox("Afterburning", bool(cfg.afterburning))
    probs = ["hp", "tp", "uv"]
    settings["problem_afterburning"] = a2.selectbox("CEA problem", probs, index=probs.index(cfg.problem_afterburning))
    xab_text = a3.text_input("Uncertainty factor x_ab (one or more, comma separated)", f"{cfg.x_ab:g}",
                             help="Several values, e.g. 1, 2, 4, 8: LEAT runs once per value; the results can be compared "
                                  "in the result window. x_ab only changes NASA CEA and Cantera with afterburning.")
    try:
        values = sorted({float(v) for v in re.split(r"[,; ]+", xab_text.strip()) if v})
    except ValueError:
        a3.error("Numbers separated by commas, e.g. 1, 2, 4")
        values = [float(cfg.x_ab)]
    values = [v for v in values if v > 0] or [float(cfg.x_ab)]
    settings["x_ab"] = values[0]
    settings["x_ab_values"] = values
    bal = ["gross", "net"]
    settings["afterburning_balance"] = a4.selectbox("Air balance", bal, index=bal.index(cfg.afterburning_balance))
    return settings


TEMPLATE_REQUIRED = ["t", "h", "v", "downrange_km", "d_m"]


@st.cache_resource
def recovery_module():
    load_config()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from scripts import trajectory_recovery
    return trajectory_recovery


def complete_template(df):
    """Checks an own booster return template and adds active_phases/time_interval if missing."""
    missing = [c for c in TEMPLATE_REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns {missing} (required: {TEMPLATE_REQUIRED})")
    df = df.sort_values("t").reset_index(drop=True)
    if "active_phases" not in df.columns or "time_interval" not in df.columns:
        t_prev = df["t"].shift(1).fillna(df["t"].iloc[0])
        burning = df["d_m"] > 0
        df["active_phases"] = np.where(burning, "['Phase_1']", "[]")
        df["time_interval"] = [f"[[{a}, {b}]]" if on else "[]" for a, b, on in zip(t_prev, df["t"], burning)]
    for col in ("lon", "lat", "date"):      # recalculated from the launch site, azimuth and launch date
        if col not in df.columns:
            df[col] = 0.0 if col != "date" else ""
    return df


def template_preview(df, title):
    burn = df[df["d_m"] > 0]
    c1, c2 = st.columns(2)
    for box, x, xlabel in ((c1, "t", "Time / s"), (c2, "downrange_km", "Downrange / km")):
        fig = go.Figure(go.Scatter(x=df[x], y=df["h"], mode="lines", name="Booster", line=dict(color=RECOVERY_COLOR, width=1.6)))
        fig.add_trace(go.Scatter(x=burn[x], y=burn["h"], mode="markers", name="Burning (d_m > 0)",
                                 marker=dict(color="#EE7733", size=5)))
        box.plotly_chart(base_layout(fig, xlabel, "Altitude / km", 300), width="stretch")
    st.caption(f"{title}: {len(df)} rows, t = {df['t'].min():.0f} to {df['t'].max():.0f} s, "
               f"max. altitude {df['h'].max():.0f} km, downrange {df['downrange_km'].max():.0f} km, "
               f"propellant {df['d_m'].sum() / 1e3:,.1f} t (one booster).")


def recovery_tab(cfg, scenario):
    st.markdown("Booster return of RTLS, ADSL and SEA scenarios. The return leg is taken from a telemetry template "
                "(`input_data/recovery/`), turned onto the launch azimuth and moved onto the launch date.")
    settings = {"calculate_recovery": st.checkbox("Calculate booster return", bool(cfg.calculate_recovery))}
    c1, c2, c3 = st.columns(3)
    settings["recovery_shock"] = c1.checkbox("Afterburning behind the bow shock", bool(cfg.recovery_shock))
    settings["recovery_nox_t_min"] = c2.number_input("Min. post-shock temperature for air NOx [K]", 0.0, None, float(cfg.recovery_nox_t_min))
    states = ["static", "total"]
    settings["afterburning_state"] = c3.selectbox("Shock state for afterburning", states, index=states.index(cfg.afterburning_state))

    st.markdown("**Template**")
    rec = recovery_module()
    vehicle, site = scenario["launch_vehicle"], scenario["launch_site"]
    rtype = rec.get_recovery_type(vehicle)
    template_df = None
    if rtype is None:
        st.info(f"'{vehicle}' has no RTLS, ADSL or SEA in its name: no booster return is calculated for this launch vehicle.")
        return settings, None
    default_path = None
    try:
        default_path = rec._find_template_path(vehicle, site, rtype, folder=os.path.join(INPUT, "recovery"))
    except FileNotFoundError:
        pass
    own = st.radio("Template", ["Default template", "Own template (CSV)"], horizontal=True, key="rec_template_source")
    if own == "Default template":
        if default_path is None:
            st.warning(f"No template for {vehicle} / {site} / {rtype} in input_data/recovery/. "
                       f"Expected a file '<family>_{rec.recovery_site_aliases.get(site, site)}_{rtype}_telemetry.csv' "
                       "whose family is the start of the vehicle name, or upload an own template.")
            return settings, None
        st.markdown(f"{rtype} return of **{vehicle}** from **{site}**: `input_data/recovery/{os.path.basename(default_path)}`")
        df_default = pd.read_csv(default_path)
        template_preview(df_default, "Default template")
        st.download_button("Download this template as a starting point for an own one", df_default.to_csv(index=False).encode("utf-8"),
                           os.path.basename(default_path), "text/csv")
    else:
        st.markdown(
            "CSV with one row per time step of the booster: `t` [s], `h` [km], `v` [m/s], `downrange_km` [km from the "
            "launch site along the launch azimuth] and `d_m` [kg propellant since the previous row]. Rows with `d_m` > 0 "
            "burn with the booster engine; `active_phases` and `time_interval` are added if missing. `lon`, `lat` and "
            "`date` are calculated from the launch site, the azimuth and the launch date. The template is used for this "
            f"run only ({rtype} return); input_data/recovery/ is not changed.")
        up = st.file_uploader("Booster return template", type=["csv"], key="rec_template_upload")
        if up is not None:
            try:
                template_df = complete_template(pd.read_csv(up))
                template_preview(template_df, "Own template")
            except Exception as e:
                st.error(f"Template not usable: {e}")
                template_df = None
        elif default_path is None:
            st.warning("No default template either: upload a template or switch the booster return off.")
    return settings, template_df


def input_page():
    cfg = load_config()
    st.title("LEAT: Launch Emission Assessment Tool")
    beta_note()
    st.caption("Enter the launch, choose the trajectory and emission settings and start the run. "
               "Values not shown here keep their value from input_data/config.py.")
    t1, t2, t3, t4, t5 = st.tabs(["1 Scenario", "2 Trajectory", "3 Emissions", "4 Booster return", "5 Run"])
    with t1:
        scenario, scen_file, lv_file = scenario_tab(cfg)
    with t2:
        traj_settings, user_df = trajectory_tab(cfg)
    with t3:
        em_settings = emission_tab(cfg)
    with t4:
        rec_settings, rec_template = recovery_tab(cfg, scenario)
    with t5:
        own = user_df is not None
        st.markdown(f"**Scenario:** {scenario['scenario']} ({scenario['launch_vehicle']}, {scenario['launch_site']}, {scenario['date']})")
        st.markdown(f"**Trajectory:** {'own file' if own else 'calculated by LEAT'}")
        methods = [k for k, on in [("emission indices", em_settings["use_emission_indices"]),
                                   ("NASA CEA", em_settings["use_nasa_cea"]), ("Cantera", em_settings["use_cantera"])] if on]
        st.markdown(f"**Emissions:** {', '.join(methods) if em_settings['calculate_emissions'] and methods else 'none'}"
                    f"{'; booster return' if rec_settings['calculate_recovery'] else ''}"
                    f"{' with own template' if rec_settings['calculate_recovery'] and rec_template is not None else ''}")
        if (rec_settings["calculate_recovery"] and rec_template is None
                and st.session_state.get("rec_template_source") == "Own template (CSV)"):
            st.warning("Own booster return template chosen but not uploaded: the default template is used.")
        xab_values = em_settings["x_ab_values"]
        if len(xab_values) > 1:
            st.markdown(f"**x_ab:** {', '.join(f'{v:g}' for v in xab_values)} ({len(xab_values)} runs, compared in the result window)")
            if not (em_settings["afterburning"] and (em_settings["use_nasa_cea"] or em_settings["use_cantera"])):
                st.warning("x_ab only changes NASA CEA and Cantera with afterburning; with the current settings all runs are equal.")
        if st.button("Run LEAT", type="primary", disabled=st.session_state.get("running", False)):
            em = {k: v for k, v in em_settings.items() if k != "x_ab_values"}
            parent = new_run_folder(scenario["scenario"]) if len(xab_values) > 1 else None
            if parent:
                os.makedirs(parent, exist_ok=True)
                with open(os.path.join(parent, "x_ab_group.json"), "w", encoding="utf-8") as f:
                    json.dump({"x_ab": xab_values, "scenario": scenario["scenario"]}, f, indent=2)
            st.info(f"Run folder: {os.path.relpath(parent or new_run_folder(scenario['scenario']), ROOT)}")
            st.session_state["running"] = True
            ok = True
            with st.status("LEAT is running ...", expanded=True) as status:
                for i, xab in enumerate(xab_values, start=1):
                    config_values = {**traj_settings, **em, **rec_settings, "x_ab": xab, "file_name_launch_vehicle": lv_file}
                    settings = {"config": config_values, "use_user_trajectory": own,
                                "fill_d_m": bool(own and user_df.attrs.get("fill_d_m")), "template_file": scen_file,
                                "use_recovery_template": rec_template is not None}
                    sub = os.path.join(parent, f"x_ab_{xab:g}") if parent else None
                    folder = start_run(scenario, settings, user_df, rec_template, sub)
                    if parent:
                        status.update(label=f"LEAT is running: x_ab = {xab:g} ({i}/{len(xab_values)}) ...")
                    code = run_leat(folder, st.empty())
                    ok = ok and (code == 0 and bool(emission_files(folder)) or (code == 0 and not em["calculate_emissions"]))
                    if not ok:
                        break
                status.update(label="LEAT finished" if ok else f"LEAT stopped (exit code {code}), see the log",
                              state="complete" if ok else "error")
            folder = parent or folder
            st.session_state["running"] = False
            if ok:
                st.session_state["result_folder"] = folder
                st.session_state["goto"] = "Results"
                st.rerun()


# ---------------------------------------------------------------- result page
def load_result(path):
    df = pd.read_csv(path)
    species = [c for c in df.columns if c not in NON_SPECIES and not c.startswith("T_ab")
               and pd.api.types.is_numeric_dtype(df[c]) and df[c].abs().sum() > 0]
    return df, species


DASHES = ["solid", "dash", "dot", "dashdot", "longdash", "longdashdot"]


def species_of(frame):
    return [c for c in frame.columns if c not in NON_SPECIES and not c.startswith("T_ab")
            and pd.api.types.is_numeric_dtype(frame[c])]


def results_excel(runs, dh, dl, info):
    """Excel workbook of the shown results: totals, data per row, binned altitude/longitude/latitude distributions."""
    import io
    sp_all = []
    for a, r in runs.values():
        for f in [a] + ([r] if r is not None else []):
            sp_all += [s for s in species_of(f) if s not in sp_all and f[s].abs().sum() > 0]
    combined = {}
    for lab, (a, r) in runs.items():
        fr = [a] + ([r] if r is not None else [])
        combined[lab or "run"] = pd.concat([with_previous(f.reindex(columns=["h", "lon", "lat"] + sp_all), ["h", "lon", "lat"])
                                            for f in fr], ignore_index=True).fillna(0)
    allc = pd.concat([d[["h", "lon", "lat"]] for d in combined.values()])
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        pd.DataFrame(list(info.items()), columns=["Item", "Value"]).to_excel(xw, sheet_name="Info", index=False)
        totals = pd.DataFrame({f"{lab} / t": d[sp_all].sum() / 1e3 for lab, d in combined.items()})
        totals.rename_axis("Species").sort_values(totals.columns[0], ascending=False).to_excel(xw, sheet_name="Totals")
        for coord, width, unit, sheet in (("h", dh, "kg/km", "Altitude profile"), ("lon", dl, "kg/deg", "Longitude distribution"),
                                          ("lat", dl, "kg/deg", "Latitude distribution")):
            lo, hi = allc[coord].min(), allc[coord].max()
            edges = np.arange(np.floor(lo / width) * width, hi + width, width)
            if len(edges) < 2:
                edges = np.array([lo - width / 2, lo + width / 2])
            parts = []
            for lab, d in combined.items():
                b = binned(d, coord, edges, sp_all)
                b.columns = [f"{s} / {unit}" + (f" ({lab})" if len(combined) > 1 else "") for s in sp_all]
                parts.append(b)
            out = pd.concat(parts, axis=1)
            out.insert(0, "bin start", edges[:-1])
            out.insert(1, "bin end", edges[1:])
            out.index.name = {"h": "altitude bin centre / km", "lon": "longitude bin centre / deg", "lat": "latitude bin centre / deg"}[coord]
            out.to_excel(xw, sheet_name=sheet)
        for lab, (a, r) in runs.items():
            suffix = f" {lab.replace('x_ab = ', 'xab')}" if lab else ""
            a.to_excel(xw, sheet_name=f"Ascent rows{suffix}"[:31], index=False)
            if r is not None:
                r.to_excel(xw, sheet_name=f"Return rows{suffix}"[:31], index=False)
    return buf.getvalue()


def variants(folder):
    """x_ab runs of a folder: {label: subfolder}; a single run gives {"": folder}."""
    subs = [p for p in glob.glob(os.path.join(folder, "x_ab_*")) if os.path.isdir(p)]
    if not subs:
        return {"": folder}
    subs.sort(key=lambda p: float(os.path.basename(p)[5:]))
    return {f"x_ab = {os.path.basename(p)[5:]}": p for p in subs}


def companion_recovery(files, key):
    scen, label = key.split("  |  ")
    for k, p in files.items():
        s, l = k.split("  |  ")
        if l == label and s != scen and s.startswith(scen) and "recovery" in s:
            return p
    return None


def results_page():
    st.title("LEAT results")
    beta_note()
    folders = run_folders()
    labels = [os.path.basename(f) for f in folders]
    current = st.session_state.get("result_folder")
    c1, c2 = st.columns([2, 3])
    choice = c1.selectbox("GUI run", labels, index=labels.index(os.path.basename(current)) if current and os.path.basename(current) in labels else 0) if labels else None
    other = c2.text_input("Or another LEAT output folder (with emissions/ and trajectory/)", "")
    folder = other.strip() or (os.path.join(GUI_RUNS, choice) if choice else None)
    if not folder or not os.path.isdir(folder):
        st.info("No results yet. Start a run on the input page.")
        return
    var = variants(folder)
    if len(var) > 1:
        chosen = st.multiselect("x_ab runs to show (several are drawn together in the profiles and the totals)",
                                list(var), default=list(var))
        if not chosen:
            st.info("Choose at least one x_ab run.")
            return
    else:
        chosen = list(var)
    folder = var[chosen[0]]
    files = emission_files(folder)
    if not files:
        st.warning("No emission files in this folder.")
        log = os.path.join(folder, "run.log")
        if os.path.exists(log):
            st.code(open(log, encoding="utf-8").read()[-6000:], language=None)
        return
    main_keys = [k for k in files if "recovery" not in k.split("  |  ")[0]] or list(files)
    key = st.selectbox("Result", main_keys)
    df, species = load_result(files[key])
    rec_path = companion_recovery(files, key)
    df_rec, rec_species = load_result(rec_path) if rec_path else (None, [])
    show_rec = df_rec is not None and st.checkbox("Include booster return", value=True)
    # Same result of the other chosen x_ab runs: {label: (ascent, return)}
    runs = {}
    for lab in chosen:
        f_v = emission_files(var[lab])
        if key in f_v:
            r_v = companion_recovery(f_v, key)
            runs[lab] = (pd.read_csv(f_v[key]), pd.read_csv(r_v) if (r_v and show_rec) else None)
    if len(chosen) > 1:
        st.caption(f"Key figures, 3D views and per-row data: {chosen[0]}. Profiles, distributions and totals: all chosen x_ab runs.")
    if df_rec is not None:
        log = os.path.join(folder, "run.log")
        used = re.findall(r"\[Recovery\] Loaded template: (.+)", open(log, encoding="utf-8").read()) if os.path.exists(log) else []
        if used:
            path = used[-1].strip()
            st.caption("Booster return template: " + (os.path.relpath(path, ROOT) if os.path.isabs(path) else path))

    # Totals
    totals = df[species].sum()
    if show_rec:
        totals = totals.add(df_rec[[s for s in rec_species]].sum(), fill_value=0)
    totals = totals[totals > 0].sort_values(ascending=False)
    default_sp = [s for s in ["CO2", "H2O", "CO", "NO", "BC", "AL2O3", "HCL"] if s in totals.index][:3] or list(totals.index[:3])
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Propellant burnt", f"{(df['d_m'].sum() + (df_rec['d_m'].sum() if show_rec else 0)) / 1e3:,.1f} t")
    total = df["total_sum_species"].sum() + (df_rec["total_sum_species"].sum() if show_rec else 0) if "total_sum_species" in df else totals.sum()
    k2.metric("Emissions (total_sum_species)", f"{total / 1e3:,.1f} t")
    k3.metric("Max. altitude", f"{df['h'].max():,.1f} km")
    k4.metric("Flight time in file", f"{df['t'].max():,.0f} s")

    from scripts import gui_pdf
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", key.split("  |  ")[0] + "_" + key.split("  |  ")[1])
    tab_traj, tab_em, tab_prof, tab_tab = st.tabs(["Trajectory (3D Earth)", "Emissions along the trajectory",
                                                   "Altitude, longitude and latitude distribution", "Totals and data"])
    lon0, lat0 = float(df["lon"].iloc[0]), float(df["lat"].iloc[0])

    with tab_traj:
        a1, a2, a3 = st.columns(3)
        exag = a1.slider("Altitude exaggeration", 1, 50, 10, key="ex1")
        zoom = a2.slider("Zoom (1 = whole trajectory)", 0.05, 4.0, 1.0, 0.05, key="z1")
        colour = a3.selectbox("Colour", ["Altitude", "Velocity", "Time"], key="c1")
        fig = globe_figure(camera([df] + ([df_rec] if show_rec else []), exag, zoom))
        col = {"Altitude": ("h", "Altitude / km"), "Velocity": ("v", "Velocity / m s<sup>−1</sup>"), "Time": ("t", "Time / s")}[colour]
        x, y, z = to_xyz(df["lon"], df["lat"], df["h"], exag)
        fig.add_trace(go.Scatter3d(
            x=x, y=y, z=z, mode="lines+markers", name="Ascent",
            line=dict(color=df[col[0]], colorscale="Blues", width=5),
            marker=dict(size=2.5, color=df[col[0]], colorscale="Blues", colorbar=dict(title=col[1], len=0.6, thickness=14)),
            customdata=np.c_[df["t"], df["h"], df["v"], df["lon"], df["lat"]],
            hovertemplate="t = %{customdata[0]:.1f} s<br>h = %{customdata[1]:.1f} km<br>v = %{customdata[2]:.0f} m/s"
                          "<br>lon %{customdata[3]:.2f}°, lat %{customdata[4]:.2f}°<extra>Ascent</extra>"))
        if show_rec:
            x, y, z = to_xyz(df_rec["lon"], df_rec["lat"], df_rec["h"], exag)
            fig.add_trace(go.Scatter3d(x=x, y=y, z=z, mode="lines", name="Booster return",
                                       line=dict(color=RECOVERY_COLOR, width=4),
                                       customdata=np.c_[df_rec["t"], df_rec["h"]],
                                       hovertemplate="t = %{customdata[0]:.1f} s<br>h = %{customdata[1]:.1f} km<extra>Booster return</extra>"))
        sx, sy, sz = to_xyz([lon0], [lat0], [0])
        fig.add_trace(go.Scatter3d(x=sx, y=sy, z=sz, mode="markers", name="Launch site",
                                   marker=dict(size=6, color="#191919", symbol="diamond"), hoverinfo="name"))
        st.plotly_chart(fig, width="stretch")
        st.caption(f"Altitude drawn {exag}x exaggerated. Drag to rotate, scroll to zoom. Coastlines: Natural Earth 1:110m.")
        c1, c2 = st.columns(2)
        f1 = go.Figure(go.Scatter(x=df["t"], y=df["h"], mode="lines", line=dict(color=TRAJECTORY_COLOR, width=1.6), name="Ascent"))
        f2 = go.Figure(go.Scatter(x=df["t"], y=df["v"], mode="lines", line=dict(color=TRAJECTORY_COLOR, width=1.6), name="Ascent"))
        if show_rec:
            f1.add_trace(go.Scatter(x=df_rec["t"], y=df_rec["h"], mode="lines", line=dict(color=RECOVERY_COLOR, width=1.6), name="Booster return"))
            f2.add_trace(go.Scatter(x=df_rec["t"], y=df_rec["v"], mode="lines", line=dict(color=RECOVERY_COLOR, width=1.6), name="Booster return"))
        c1.plotly_chart(base_layout(f1, "Time / s", "Altitude / km"), width="stretch")
        c2.plotly_chart(base_layout(f2, "Time / s", "Velocity / m s<sup>−1</sup>"), width="stretch")
        legs = [("Ascent", df, TRAJECTORY_COLOR)] + ([("Booster return", df_rec, RECOVERY_COLOR)] if show_rec else [])
        for box, ycol, ylabel, name in ((c1, "h", "Altitude / km", "altitude"), (c2, "v", r"Velocity / m$\,$s$^{-1}$", "velocity")):
            series = [dict(x=d["t"].to_numpy(), y=d[ycol].to_numpy(), label=n, color=c) for n, d, c in legs]
            pdf_button(box, lambda s=series, yl=ylabel: gui_pdf.lines_pdf(s, "Time / s", yl), f"{stem}_{name}.pdf", f"pdf_{name}")

    with tab_em:
        b1, b2, b3, b4 = st.columns(4)
        sp = b1.selectbox("Species", list(totals.index), index=list(totals.index).index(default_sp[0]) if default_sp else 0)
        exag2 = b2.slider("Altitude exaggeration", 1, 50, 10, key="ex2")
        zoom2 = b3.slider("Zoom (1 = whole trajectory)", 0.05, 4.0, 1.0, 0.05, key="z2")
        logc = b4.checkbox("Logarithmic colour scale", True)
        fig = globe_figure(camera([df] + ([df_rec] if show_rec else []), exag2, zoom2))
        parts = [("Ascent", df)] + ([("Booster return", df_rec)] if show_rec and sp in df_rec.columns else [])
        dens_all = []
        for name, d in parts:
            ds = path_length_km(d)
            with np.errstate(divide="ignore", invalid="ignore"):
                dens = np.where(ds > 1e-6, d[sp].to_numpy(float) / ds, np.nan)
            dens_all.append(dens)
        vals = np.concatenate(dens_all)
        vals = vals[np.isfinite(vals) & (vals > 0)]
        if logc and len(vals):
            cmax = np.log10(vals.max())
            cmin = max(np.log10(vals.min()), cmax - 6)     # six decades below the maximum
        else:
            cmin, cmax = (0, vals.max()) if len(vals) else (0, 1)
        for (name, d), dens in zip(parts, dens_all):
            x, y, z = to_xyz(d["lon"], d["lat"], d["h"], exag2)
            c = np.log10(np.where(dens > 0, dens, np.nan)) if logc else dens
            fig.add_trace(go.Scatter3d(
                x=x, y=y, z=z, mode="markers", name=name,
                marker=dict(size=4 if name == "Ascent" else 3, color=c, colorscale=EMISSION_SCALE, cmin=cmin, cmax=cmax,
                            colorbar=dict(title=(f"log<sub>10</sub>({sp} / kg km<sup>−1</sup>)" if logc else f"{sp} / kg km<sup>−1</sup>"), len=0.6, thickness=14) if name == "Ascent" else None,
                            showscale=name == "Ascent", symbol="circle" if name == "Ascent" else "diamond"),
                customdata=np.c_[d["t"], d["h"], d[sp], dens],
                hovertemplate="t = %{customdata[0]:.1f} s<br>h = %{customdata[1]:.1f} km<br>"
                              f"{sp}: " + "%{customdata[2]:.4g} kg in this row<br>%{customdata[3]:.4g} kg/km<extra>" + name + "</extra>"))
        st.plotly_chart(fig, width="stretch")
        st.caption(f"{sp} emitted per km of flight path. Rows without propellant (coasting) stay empty. "
                   f"Total {sp}: {totals.get(sp, 0) / 1e3:,.2f} t.")

    with tab_prof:
        p1, p2, p3 = st.columns([3, 1, 1])
        sel = p1.multiselect("Species (up to 8)", list(totals.index), default=default_sp, max_selections=8)
        dh = p2.number_input("Altitude bin [km]", 0.5, 20.0, 1.0, 0.5)
        frames0 = [df] + ([df_rec] if show_rec else [])
        span = max(max(f["lon"].max() - f["lon"].min(), f["lat"].max() - f["lat"].min()) for f in frames0)
        dl = p3.number_input("Lon/lat bin [deg]", 0.01, 10.0, float(min(max(round(span / 30, 2), 0.01), 10.0)), 0.01)
        frames = [df] + ([df_rec] if show_rec else [])
        data = pd.concat([with_previous(f[["h", "lon", "lat"] + [s for s in sel if s in f.columns]], ["h", "lon", "lat"])
                          for f in frames], ignore_index=True).fillna(0)
        datas = {}
        for lab, (a, r) in runs.items():
            fr = [a] + ([r] if r is not None else [])
            datas[lab] = pd.concat([with_previous(f[["h", "lon", "lat"] + [s for s in sel if s in f.columns]], ["h", "lon", "lat"])
                                    for f in fr], ignore_index=True).reindex(columns=["h", "lon", "lat", "h_prev", "lon_prev", "lat_prev"] + sel).fillna(0)
        multi = len(datas) > 1
        allh = pd.concat([d[["h", "lon", "lat"]] for d in datas.values()])

        def trace_name(s, lab):
            return f"{s}, {lab}" if multi else s

        if not sel:
            st.info("Choose at least one species.")
        else:
            logx = st.checkbox("Logarithmic emission axis", True)
            if multi:
                st.caption("Colour: species; line style: x_ab run (" + ", ".join(f"{lab}: {DASHES[j % len(DASHES)]}" for j, lab in enumerate(datas)) + ").")
            # Altitude profile
            edges = np.arange(np.floor(allh["h"].min() / dh) * dh, allh["h"].max() + dh, dh)
            col_of = species_colors(sel)
            fig = go.Figure()
            pdf_series = []
            for j, (lab, d) in enumerate(datas.items()):
                prof = binned(d, "h", edges, sel)
                for s in sel:
                    y = prof.index.astype(float)
                    xv = prof[s].where(prof[s] > 1e-6 * prof[s].max()) if logx else prof[s]
                    fig.add_trace(go.Scatter(x=xv, y=y, mode="lines", name=trace_name(s, lab),
                                             line=dict(color=col_of[s], width=1.6, shape="vhv", dash=DASHES[j % len(DASHES)]),
                                             hovertemplate=f"{trace_name(s, lab)}: " + "%{x:.4g} kg/km<br>h = %{y:.1f} km<extra></extra>"))
                    pdf_series.append(dict(values=prof[s].to_numpy(), label=trace_name(s, lab), color=col_of[s], linestyle_index=j))
            st.plotly_chart(base_layout(fig, "Emission per altitude / kg km<sup>−1</sup>", "Altitude / km", 480, logx), width="stretch")
            pdf_button(st, lambda e=edges, sr=pdf_series, lg=logx: gui_pdf.stairs_pdf(
                e, sr, r"Emission per altitude / kg$\,$km$^{-1}$", "Altitude / km", lg, horizontal=True),
                f"{stem}_altitude_profile.pdf", "pdf_profile")
            c1, c2 = st.columns(2)
            for box, coord, label in ((c1, "lon", "Longitude / °"), (c2, "lat", "Latitude / °")):
                lo, hi = allh[coord].min(), allh[coord].max()
                edges = np.arange(np.floor(lo / dl) * dl, hi + dl, dl)
                if len(edges) < 2:
                    edges = np.array([lo - dl / 2, lo + dl / 2])
                fig = go.Figure()
                pdf_series = []
                for j, (lab, d) in enumerate(datas.items()):
                    dist = binned(d, coord, edges, sel)
                    for s in sel:
                        yv = dist[s].where(dist[s] > 1e-6 * dist[s].max()) if logx else dist[s]
                        fig.add_trace(go.Scatter(x=dist.index.astype(float), y=yv, mode="lines", name=trace_name(s, lab),
                                                 line=dict(color=col_of[s], width=1.6, shape="hvh", dash=DASHES[j % len(DASHES)]),
                                                 hovertemplate=f"{trace_name(s, lab)}: " + "%{y:.4g} kg/deg<br>" + coord + " %{x:.2f}°<extra></extra>"))
                        pdf_series.append(dict(values=dist[s].to_numpy(), label=trace_name(s, lab), color=col_of[s], linestyle_index=j))
                fig = base_layout(fig, label, "Emission per degree / kg °<sup>−1</sup>", 380)
                fig.update_layout(legend=dict(orientation="v", yanchor="top", y=1, xanchor="left", x=1.02),
                                  margin=dict(l=70, r=10, t=20, b=55))
                fig.update_yaxes(type="log" if logx else "linear")
                if logx:
                    fig.update_yaxes(dtick=1, minor=dict(ticks="outside", ticklen=2, tickcolor="black", showgrid=False))
                box.plotly_chart(fig, width="stretch")
                pdf_button(box, lambda e=edges, sr=pdf_series, lg=logx, xl=label: gui_pdf.stairs_pdf(
                    e, sr, xl, r"Emission per degree / kg$\,$deg$^{-1}$", lg, legend_outside=True), f"{stem}_{coord}_distribution.pdf", f"pdf_{coord}")
            # Ground track map
            sp_map = sel[0]
            fig = go.Figure()
            for line in coastlines():
                arr = np.array(line)
                fig.add_trace(go.Scatter(x=arr[:, 0], y=arr[:, 1], mode="lines", line=dict(color="#b5bec7", width=1),
                                         hoverinfo="skip", showlegend=False))
            m = data[data[sp_map] > 0]
            fig.add_trace(go.Scatter(x=m["lon"], y=m["lat"], mode="markers", name=sp_map,
                                     marker=dict(size=7, color=np.log10(m[sp_map]), colorscale=EMISSION_SCALE,
                                                 colorbar=dict(title=f"log<sub>10</sub>({sp_map} / kg per row)", thickness=14)),
                                     customdata=np.c_[m["h"], m[sp_map]],
                                     hovertemplate="lon %{x:.2f}°, lat %{y:.2f}°<br>h = %{customdata[0]:.1f} km<br>"
                                                   + sp_map + ": %{customdata[1]:.4g} kg<extra></extra>"))
            pad = max(2.0, 0.15 * max(data["lon"].max() - data["lon"].min(), data["lat"].max() - data["lat"].min()))
            fig = base_layout(fig, "Longitude / °", "Latitude / °", 480)
            fig.update_xaxes(range=[data["lon"].min() - pad, data["lon"].max() + pad])
            fig.update_yaxes(range=[data["lat"].min() - pad, data["lat"].max() + pad], scaleanchor="x", scaleratio=1)
            st.markdown(f"**Ground track: {sp_map} per row**")
            st.plotly_chart(fig, width="stretch")
            pdf_button(st, lambda lo=m["lon"].to_numpy(), la=m["lat"].to_numpy(), v=m[sp_map].to_numpy(), s=sp_map, pd_=pad: gui_pdf.ground_track_pdf(
                coastlines(), lo, la, v, f"log$_{{10}}$({s} / kg per row)", pd_), f"{stem}_ground_track_{sp_map}.pdf", "pdf_ground")

    with tab_tab:
        tab = pd.DataFrame({"Species": totals.index, "Mass [t]": totals.values / 1e3,
                            "Share of total_sum_species [%]": 100 * totals.values / total})
        st.dataframe(tab, width="stretch", hide_index=True,
                     column_config={"Mass [t]": st.column_config.NumberColumn(format="%.4g"),
                                    "Share of total_sum_species [%]": st.column_config.NumberColumn(format="%.3g")})
        if len(runs) > 1:
            comp = {}
            for lab, (a, r) in runs.items():
                s_ = a.drop(columns=[c for c in a.columns if c in NON_SPECIES or c.startswith("T_ab")], errors="ignore").select_dtypes("number").sum()
                if r is not None:
                    s_ = s_.add(r.drop(columns=[c for c in r.columns if c in NON_SPECIES or c.startswith("T_ab")], errors="ignore").select_dtypes("number").sum(), fill_value=0)
                comp[f"{lab} / t"] = s_ / 1e3
            tab = pd.DataFrame(comp).loc[lambda x: x.max(axis=1) > 0].sort_values(list(comp)[0], ascending=False)
            tab = tab.rename_axis("Species").reset_index()
            st.markdown("**Totals of the chosen x_ab runs**")
            st.dataframe(tab, width="stretch", hide_index=True,
                         column_config={c: st.column_config.NumberColumn(format="%.4g") for c in comp})
        b1, b2 = st.columns(2)
        b1.download_button("Download totals (CSV)", tab.to_csv(index=False).encode("utf-8"), "totals.csv", "text/csv")
        info = {"Scenario | method": key, "Run folder": os.path.relpath(folder, ROOT) if os.path.isabs(folder) else folder,
                "Runs": ", ".join(lab or "single run" for lab in runs), "Booster return included": "yes" if show_rec else "no",
                "Altitude bin / km": dh, "Longitude/latitude bin / deg": dl,
                "Binning": "each row's emission is spread evenly over the altitude or coordinate interval it covers",
                "Units": "masses in kg per row; totals in t; distributions in kg per km altitude or kg per degree",
                "Created with": "LEAT V1.2.0 GUI (beta)"}
        b2.download_button("Download results (Excel)", data=lambda r=runs, a=dh, b=dl, i=info: results_excel(r, a, b, i),
                           file_name=f"{stem}_results.xlsx", key="xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        st.caption("Excel: sheets Info, Totals, Altitude profile, Longitude distribution, Latitude distribution (all species, "
                   "bins as in the distribution tab) and the data per row of the ascent and the booster return of each shown run.")
        with st.expander("Emission data per row"):
            st.dataframe(df, width="stretch")
        st.caption(f"File: {os.path.relpath(files[key], ROOT)}" + (f"; booster return: {os.path.relpath(rec_path, ROOT)}" if show_rec else ""))


# ---------------------------------------------------------------- main
if "goto" in st.session_state:
    st.session_state["page"] = st.session_state.pop("goto")
elif "page" not in st.session_state and st.query_params.get("page") in ("Input", "Results"):
    st.session_state["page"] = st.query_params["page"]     # e.g. http://localhost:8501/?page=Results
page = st.sidebar.radio("Window", ["Input", "Results"], key="page")
st.sidebar.markdown("---")
st.sidebar.caption("LEAT V1.2.0, GUI beta test. Runs are stored in output_data/gui/.")
if page == "Input":
    input_page()
else:
    results_page()
