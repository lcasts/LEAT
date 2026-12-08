"""LEAT GUI (beta test): input of one launch, run of LEAT and display of the results.

Start from the LEAT folder with
    streamlit run gui.py
The GUI writes each run into output_data/gui/<date>_<scenario>/ and leaves
input_data/config.py and the input files unchanged.
"""
import datetime as dt
import glob
import importlib.util
import io
import json
import math
import os
import queue
import re
import subprocess
import sys
import threading
import time
import warnings
import zipfile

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

from scripts.gui_i18n import DE  # noqa: E402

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

TRAJECTORY_COLUMNS = ["t", "h", "date", "lon", "lat", "v", "d_m", "active_phases", "time_interval"]
NON_SPECIES = set(TRAJECTORY_COLUMNS) | {"downrange_km", "total_sum_species", "x", "s", "m", "gamma", "p", "rho", "temp", "F", "kappa", "r_mix"}
SCENARIO_COLUMNS = ["launch_vehicle", "date", "launch_site", "azimuth", "mass_payload", "h_gt_start", "h_gt_end",
                    "gamma_gt_total", "t_startup", "t_fr_start", "t_fr_end", "force_reduced"]
OPTIONAL_SCENARIO_COLUMNS = ["h_break_km", "t_recovery_end", "recovery_landing_burn"]
EMISSION_TYPES = {"Emission_Indices": "Emission indices", "NASA_CEA_Equilibrium": "NASA CEA equilibrium",
                  "NASA_CEA_Frozen": "NASA CEA frozen", "Cantera": "Cantera"}
STAGES = ["booster", "stage1", "stage2", "stage3", "stage4"]
SOLID_FUELS = ("HTPB", "PBAN")
# Parameters of a parameter study: name -> (label, unit, where it is set)
STUDY_PARAMS = {
    "mass_payload": ("Payload mass", "kg", "scenario"),
    "azimuth": ("Azimuth", "°", "scenario"),
    "gamma_gt_total": ("Gravity turn angle", "°", "scenario"),
    "h_gt_start": ("Gravity turn start", "m", "scenario"),
    "h_gt_end": ("Gravity turn end", "m", "scenario"),
    "t_fr_start": ("Throttling start", "s", "scenario"),
    "t_fr_end": ("Throttling end", "s", "scenario"),
    "force_reduced": ("Throttled thrust", "–", "scenario"),
    "frozen_nfz": ("Freezing point (frozen)", "–", "config"),
    "recovery_nox_t_min": ("Min. post-shock temperature for air NOx", "K", "config"),
}
# Approximate atmospheric layers for the layer table (mid-latitude standard atmosphere)
LAYERS = [(None, 12.0, "0–12 km (≈ troposphere)"), (12.0, 50.0, "12–50 km (≈ stratosphere)"),
          (50.0, 85.0, "50–85 km (≈ mesosphere)"), (85.0, None, "> 85 km (≈ thermosphere)")]
SIGNATURE_KEYS = ["calculate_emissions", "use_emission_indices", "use_nasa_cea", "rocket_equilibrium", "rocket_frozen",
                  "use_cantera", "afterburning", "calculate_recovery", "compress_data"]

st.set_page_config(page_title="LEAT (GUI beta)", layout="wide")


# ---------------------------------------------------------------- language, theme, loaded settings
def T(text, **kw):
    """Text in the chosen language (English or German); kw fills {placeholders}."""
    if st.session_state.get("lang") == "Deutsch":
        text = DE.get(text, text)
    return text.format(**kw) if kw else text


def dark():
    """Dark theme of the app: theme chosen in the settings menu (known after the first interaction of a session,
    Streamlit issue #11920) or theme.base of the Streamlit configuration."""
    try:
        return st.context.theme.type == "dark" or st.get_option("theme.base") == "dark"
    except Exception:
        return False


def ink():
    """Plot colours for the light or dark Streamlit theme (the PDF export always uses the light print style)."""
    if dark():
        return dict(fg="#FAFAFA", grid="rgba(255, 255, 255, 0.16)", bg="#0E1117", globe="#1d2a36",
                    coast="#8d9aa8", graticule="#34424f", map_coast="#6b7885", site="#FAFAFA")
    return dict(fg="black", grid="rgba(0, 0, 0, 0.14)", bg="white", globe="#dde8f2",
                coast="#7d8a96", graticule="#c3ced8", map_coast="#b5bec7", site="#191919")


def preset():
    """Settings of an earlier run loaded on the input page ({} if none)."""
    return st.session_state.get("preset") or {}


def K(name):
    """Widget key; changes when other settings are loaded, so the widgets take the loaded values."""
    return f"{name}#{st.session_state.get('preset_id', 0)}"


def C(cfg, name):
    """Default of a config value: loaded run, else input_data/config.py."""
    return preset().get("config", {}).get(name, getattr(cfg, name))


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
def emission_index_table():
    return pd.read_excel(os.path.join(INPUT, "emission_indices.xlsx"), sheet_name="Emission_Indices")


def emission_index_methods():
    return sorted(emission_index_table()["method"].dropna().astype(str).unique())


@st.cache_data
def coastlines():
    with open(COASTLINE, encoding="utf-8") as f:
        return json.load(f)["lines"]


def input_files(pattern):
    return sorted(os.path.basename(p) for p in glob.glob(os.path.join(INPUT, pattern)))


def parse_numbers(text):
    """'1, 2; 4' -> [1.0, 2.0, 4.0]; raises ValueError."""
    return [float(v) for v in re.split(r"[,; ]+", text.strip()) if v]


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
    k = ink()
    fig = go.Figure()
    u, v = np.linspace(0, 2 * np.pi, 120), np.linspace(-np.pi / 2, np.pi / 2, 60)
    uu, vv = np.meshgrid(u, v)
    r = 0.998
    fig.add_trace(go.Surface(x=r * np.cos(vv) * np.cos(uu), y=r * np.cos(vv) * np.sin(uu), z=r * np.sin(vv),
                             surfacecolor=np.zeros_like(uu), colorscale=[[0, k["globe"]], [1, k["globe"]]],
                             showscale=False, hoverinfo="skip", lighting=dict(ambient=0.85, diffuse=0.3, specular=0.05)))
    xs, ys, zs = [], [], []
    for line in coastlines():
        arr = np.array(line)
        x, y, z = to_xyz(arr[:, 0], arr[:, 1], 0.0)
        xs += list(x) + [None]; ys += list(y) + [None]; zs += list(z) + [None]
    fig.add_trace(go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", line=dict(color=k["coast"], width=1.5),
                               hoverinfo="skip", showlegend=False))
    xs, ys, zs = [], [], []
    for lon in range(-180, 180, 30):
        x, y, z = to_xyz(np.full(91, lon), np.linspace(-90, 90, 91), 0.0)
        xs += list(x) + [None]; ys += list(y) + [None]; zs += list(z) + [None]
    for lat in range(-60, 90, 30):
        x, y, z = to_xyz(np.linspace(-180, 180, 181), np.full(181, lat), 0.0)
        xs += list(x) + [None]; ys += list(y) + [None]; zs += list(z) + [None]
    fig.add_trace(go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", line=dict(color=k["graticule"], width=1),
                               hoverinfo="skip", showlegend=False))
    fig.update_layout(
        scene=dict(xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False),
                   aspectmode="data", bgcolor=k["bg"], camera=cam),
        margin=dict(l=0, r=0, t=10, b=0), height=640, paper_bgcolor=k["bg"], font=dict(family=FONT, size=13, color=k["fg"]),
        legend=dict(orientation="h", yanchor="bottom", y=0.01, xanchor="left", x=0.01))
    return fig


def with_previous(frame, cols):
    """Adds <col>_prev: the value of the previous row (row i covers the step from row i-1 to row i)."""
    out = frame.copy()
    for c in cols:
        out[c + "_prev"] = out[c].shift(1).fillna(out[c].iloc[0])
    return out


def binned(data, coord, edges, species):
    """Distributes each row's emission evenly over the interval [coord_prev, coord] it covers and sums per bin
    (mass per bin width)."""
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


def layer_masses(data, species):
    """Mass per approximate atmospheric layer [kg]: DataFrame (layers x species)."""
    hmin, hmax = float(data[["h", "h_prev"]].min().min()), float(data[["h", "h_prev"]].max().max())
    edges = np.array([min(hmin, 0.0) - 1e-6] + [hi for _, hi, _ in LAYERS[:-1]] + [max(hmax, LAYERS[-1][0]) + 1e-6])
    dens = binned(data, "h", edges, species)
    return pd.DataFrame(dens.to_numpy() * np.diff(edges)[:, None], index=[T(lab) for _, _, lab in LAYERS], columns=species)


def pdf_button(box, make_pdf, file_name, key):
    """Download button for the matplotlib PDF of a plot (dissertation format); the PDF is made on click."""
    box.download_button(T("PDF (160 mm, dissertation format)"), data=make_pdf, file_name=file_name,
                        mime="application/pdf", key=key, icon=":material/download:")


def species_colors(species):
    """Fixed colour per species as in the dissertation figures; others take the Okabe-Ito order."""
    fallback = iter(c for c in SERIES if c not in SPECIES_COLORS.values())
    k = ink()
    out = {s: SPECIES_COLORS.get(s) or next(fallback, "#555555") for s in species}
    return {s: (k["fg"] if c == "#000000" else c) for s, c in out.items()}    # black species line white on dark


def base_layout(fig, xtitle, ytitle, height=380, xlog=False):
    """Matplotlib look of the dissertation: open axes, outside ticks, light major grid, legend without frame."""
    k = ink()
    axis = dict(showline=True, linecolor=k["fg"], linewidth=0.8, mirror=False, ticks="outside", tickcolor=k["fg"],
                ticklen=4, tickwidth=0.8, showgrid=True, gridcolor=k["grid"], gridwidth=0.5, zeroline=False,
                title_font=dict(size=14), tickfont=dict(size=13), exponentformat="power")
    fig.update_layout(template="none", height=height, margin=dict(l=70, r=20, t=30, b=55),
                      font=dict(family=FONT, size=13, color=k["fg"]), hovermode="closest",
                      paper_bgcolor=k["bg"], plot_bgcolor=k["bg"],
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
                                  bgcolor="rgba(0,0,0,0)", borderwidth=0))
    fig.update_xaxes(title=xtitle, type="log" if xlog else "linear", **axis)
    if xlog:
        fig.update_xaxes(dtick=1, minor=dict(ticks="outside", ticklen=2, tickcolor=k["fg"], showgrid=False))
    fig.update_yaxes(title=ytitle, **axis)
    return fig


# ---------------------------------------------------------------- runs
def run_folders():
    folders = [p for p in glob.glob(os.path.join(GUI_RUNS, "*")) if os.path.isdir(p)]
    return sorted(folders, reverse=True)


def variants(folder):
    """Runs of a folder: {label: subfolder}. Parameter studies (study.json) and x_ab series (x_ab_* subfolders,
    GUI before the parameter studies) give one entry per run, a single run gives {"": folder}."""
    study = os.path.join(folder, "study.json")
    if os.path.exists(study):
        with open(study, encoding="utf-8") as f:
            d = json.load(f)
        out = {v["label"]: os.path.join(folder, v["folder"]) for v in d.get("variants", [])}
        out = {k: p for k, p in out.items() if os.path.isdir(p)}
        if out:
            return out
    subs = [p for p in glob.glob(os.path.join(folder, "x_ab_*")) if os.path.isdir(p)]
    if not subs:
        return {"": folder}
    subs.sort(key=lambda p: float(os.path.basename(p)[5:]))
    return {f"x_ab = {os.path.basename(p)[5:]}": p for p in subs}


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


def signature(settings):
    """Switches that decide the run time of a run."""
    conf = settings.get("config", {})
    sig = {k: bool(conf.get(k)) for k in SIGNATURE_KEYS}
    sig["own_trajectory"] = bool(settings.get("use_user_trajectory"))
    return sig


def kill_tree(proc):
    """Stops the LEAT process and its child processes (CEA)."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
    else:
        proc.kill()


def run_leat(folder, log_box):
    """Runs LEAT for one run folder and streams the log. Stopping the GUI script (cancel button, Streamlit stop,
    or a changed input during the run) stops the LEAT process too."""
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    lines, proc, code, t0 = [], None, None, time.time()
    try:
        with open(os.path.join(folder, "run.log"), "w", encoding="utf-8") as log:
            proc = subprocess.Popen([sys.executable, "-u", RUNNER, folder], cwd=ROOT, env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, encoding="utf-8", errors="replace")
            out = queue.Queue()
            threading.Thread(target=lambda: [out.put(x) for x in proc.stdout] + [out.put(None)], daemon=True).start()
            while True:
                try:
                    line = out.get(timeout=0.5)
                except queue.Empty:     # LEAT is quiet (e.g. during NASA CEA): a GUI call every 0.5 s lets a cancel act
                    log_box.code("\n".join(lines[-40:]) or "...", language=None)
                    continue
                if line is None:
                    break
                line = strip_ansi(line.rstrip())
                log.write(line + "\n")
                lines.append(line)
                log_box.code("\n".join(lines[-40:]), language=None)
            proc.wait()
            code = proc.returncode
    finally:
        if proc is not None and proc.poll() is None:
            kill_tree(proc)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
            # NASA CEA working files of this run in the LEAT folder (LEAT removes them after a full run)
            # (retried for a few seconds: Windows keeps the files locked shortly after the kill)
            for _ in range(10):
                left = [p for pattern in ("thermo.lib", "trans.lib", "*.inp", "*.out", "*.plt")
                        for p in glob.glob(os.path.join(ROOT, pattern)) if os.path.getmtime(p) >= t0 - 1]
                for path in left:
                    try:
                        os.remove(path)
                    except OSError:
                        pass
                if not left:
                    break
                time.sleep(0.3)
        with open(os.path.join(folder, "run_info.json"), "w", encoding="utf-8") as f:
            json.dump({"seconds": round(time.time() - t0, 1), "returncode": code, "cancelled": code is None,
                       "finished": dt.datetime.now().isoformat(timespec="seconds")}, f, indent=2)
    return code


def past_run_times():
    """[(signature, seconds)] of the finished GUI runs. Runs without run_info.json (older GUI) take the time
    between run_settings.json and run.log."""
    out = []
    for path in glob.glob(os.path.join(GUI_RUNS, "**", "run_settings.json"), recursive=True):
        folder = os.path.dirname(path)
        if not emission_files(folder):
            continue
        info = os.path.join(folder, "run_info.json")
        try:
            with open(path, encoding="utf-8") as f:
                sig = signature(json.load(f))
            if os.path.exists(info):
                with open(info, encoding="utf-8") as f:
                    d = json.load(f)
                if d.get("returncode") != 0:
                    continue
                seconds = d["seconds"]
            else:
                log = os.path.join(folder, "run.log")
                with open(log, encoding="utf-8", errors="replace") as f:
                    finished = "LEAT GUI run finished." in f.read()[-2000:]
                seconds = os.path.getmtime(log) - os.path.getmtime(path) if finished else None
            if seconds and seconds > 0:
                out.append((sig, seconds))
        except Exception:
            continue
    return out


def estimate_runtime(sig, n_runs):
    """Median run time of earlier GUI runs with the same switches, times the number of runs; None if unknown."""
    same = [s for g, s in past_run_times() if g == sig]
    if not same:
        return None, 0
    return float(np.median(same)) * n_runs, len(same)


def duration(seconds):
    return f"{seconds / 60:.0f} min" if seconds >= 90 else f"{seconds:.0f} s"


def folder_zip(folder):
    """ZIP of a run folder (all runs of a parameter study)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for base, _, names in os.walk(folder):
            for name in names:
                path = os.path.join(base, name)
                z.write(path, os.path.relpath(path, os.path.dirname(folder)))
    return buf.getvalue()


def beta_note():
    st.warning(T("Beta test: the GUI is new in LEAT V1.2.0 and still in testing. The results come from the same "
                 "LEAT code as python main.py; please check important results against a main.py run."), icon="⚠️")


# ---------------------------------------------------------------- loaded settings
def read_preset(folder):
    """Settings of an earlier GUI run (first run of a parameter study) for the input page."""
    var = variants(folder)
    first = next(iter(var.values()))
    with open(os.path.join(first, "run_settings.json"), encoding="utf-8") as f:
        settings = json.load(f)
    scen = pd.read_excel(os.path.join(first, "scenarios.xlsx"), index_col=0)
    row = {k: (None if pd.isna(v) else v) for k, v in scen.iloc[0].items() if k != "note"}
    row["scenario"] = str(scen.index[0])
    p = {"folder": folder, "config": settings.get("config", {}), "scenario": row,
         "template_file": settings.get("template_file"), "fill_d_m": settings.get("fill_d_m", False)}
    study = {}
    for name in ("study.json", "x_ab_group.json"):
        if os.path.exists(os.path.join(folder, name)):
            with open(os.path.join(folder, name), encoding="utf-8") as f:
                study = json.load(f)
            break
    p["x_ab_values"] = study.get("x_ab") or [p["config"].get("x_ab")]
    p["study_parameter"], p["study_values"] = study.get("parameter"), study.get("values") or []
    if p["study_parameter"] in STUDY_PARAMS and STUDY_PARAMS[p["study_parameter"]][2] == "scenario":
        p["scenario"][p["study_parameter"]] = p["study_values"][0]
    if settings.get("use_user_trajectory") and os.path.exists(os.path.join(first, "user_trajectory.csv")):
        p["user_trajectory"] = os.path.join(first, "user_trajectory.csv")
    if settings.get("use_recovery_template") and os.path.exists(os.path.join(first, "recovery_template.csv")):
        p["recovery_template"] = os.path.join(first, "recovery_template.csv")
    return p


def preset_box():
    folders = [f for f in run_folders() if os.path.exists(os.path.join(next(iter(variants(f).values())), "run_settings.json"))]
    with st.expander(T("Load the settings of an earlier run"), expanded=False):
        if not folders:
            st.caption(T("No GUI runs yet."))
            return
        c1, c2, c3 = st.columns([4, 1, 1], vertical_alignment="bottom")
        name = c1.selectbox(T("GUI run"), [os.path.basename(f) for f in folders], key="preset_pick")
        if c2.button(T("Load"), key="preset_load"):
            st.session_state["preset"] = read_preset(os.path.join(GUI_RUNS, name))
            st.session_state["preset_id"] = st.session_state.get("preset_id", 0) + 1
            st.rerun()
        if preset() and c3.button(T("Clear loaded settings"), key="preset_clear"):
            st.session_state.pop("preset")
            st.session_state["preset_id"] = st.session_state.get("preset_id", 0) + 1
            st.rerun()
        st.caption(T("Takes the scenario, the trajectory, emission and booster return settings, the x_ab values, "
                     "the parameter study and an own trajectory or template of the run. The new run gets a new folder."))
    if preset():
        st.info(T("Settings loaded from {name}; change them as needed.", name=os.path.basename(preset()["folder"])),
                icon=":material/history:")


# ---------------------------------------------------------------- input page
def scenario_tab(cfg):
    p = preset()
    c1, c2, c3 = st.columns(3)
    scen_files = input_files("scenarios*.xlsx")
    lv_files = input_files("LV_Database*.xlsx")
    scen_default = p.get("template_file") or cfg.file_name_scenarios
    scen_file = c1.selectbox(T("Scenario file (template)"), scen_files, key=K("scen_file"),
                             index=scen_files.index(scen_default) if scen_default in scen_files else 0)
    lv_default = C(cfg, "file_name_launch_vehicle")
    lv_file = c2.selectbox(T("Launch vehicle database"), lv_files, key=K("lv_file"),
                           index=lv_files.index(lv_default) if lv_default in lv_files else 0)
    df_scen = read_sheet(os.path.join(INPUT, scen_file), "scenarios")
    if p:
        c3.text_input(T("Template scenario"), T("loaded run"), disabled=True, key=K("template_loaded"))
        template, row = "loaded", pd.Series(p["scenario"])
    else:
        template = c3.selectbox(T("Template scenario"), list(df_scen.index), key=K("template"))
        row = df_scen.loc[template]

    df_lv = read_sheet(os.path.join(INPUT, lv_file), "LV_Database")
    vehicles = [v for v in df_lv.index.astype(str) if v and v != "nan"]
    sites = list(read_sheet(os.path.join(INPUT, "launch_sites.xlsx"), "launch_sites").index.astype(str))

    def val(col, default=0.0):
        x = row.get(col, default)
        return default if x is None or pd.isna(x) else x

    key = K(f"{scen_file}|{template}|")
    st.markdown(f"**{T('Launch')}**")
    a1, a2, a3, a4 = st.columns(4)
    name = p["scenario"]["scenario"] if p else f"{template}_gui"
    scenario = {"scenario": a1.text_input(T("Scenario name"), name, key=key + "name")}
    lv = str(val("launch_vehicle", vehicles[0]))
    scenario["launch_vehicle"] = a2.selectbox(T("Launch vehicle"), vehicles, index=vehicles.index(lv) if lv in vehicles else 0, key=key + "lv")
    site = str(val("launch_site", sites[0]))
    scenario["launch_site"] = a3.selectbox(T("Launch site"), sites, index=sites.index(site) if site in sites else 0, key=key + "site")
    try:
        date = pd.to_datetime(val("date", "2025-01-01T00:00:00")).strftime("%Y-%m-%dT%H:%M:%S")
    except Exception:
        date = str(val("date", "2025-01-01T00:00:00"))
    scenario["date"] = a4.text_input(T("Launch date (UTC)"), date, key=key + "date")
    b1, b2, b3, b4 = st.columns(4)
    scenario["azimuth"] = b1.number_input(T("Azimuth / °"), 0.0, 360.0, float(val("azimuth")), key=key + "az")
    scenario["mass_payload"] = b2.number_input(T("Payload mass / kg"), 0.0, None, float(val("mass_payload")), step=100.0, key=key + "mp")
    st.markdown(f"**{T('Gravity turn and throttling')}**")
    g1, g2, g3, g4 = st.columns(4)
    scenario["h_gt_start"] = g1.number_input(T("Gravity turn start / m"), 0.0, None, float(val("h_gt_start")), key=key + "gts")
    scenario["h_gt_end"] = g2.number_input(T("Gravity turn end / m"), 0.0, None, float(val("h_gt_end")), key=key + "gte")
    scenario["gamma_gt_total"] = g3.number_input(T("Gravity turn angle / °"), 0.0, 90.0, float(val("gamma_gt_total")), key=key + "gtg")
    scenario["t_startup"] = g4.number_input(T("Engine start-up time / s"), 0.0, None, float(val("t_startup")), key=key + "tsu")
    f1, f2, f3, _ = st.columns(4)
    scenario["t_fr_start"] = f1.number_input(T("Throttling start / s"), 0.0, None, float(val("t_fr_start")), key=key + "frs")
    scenario["t_fr_end"] = f2.number_input(T("Throttling end / s"), 0.0, None, float(val("t_fr_end")), key=key + "fre")
    scenario["force_reduced"] = f3.number_input(T("Throttled thrust / –"), 0.0, 1.0, float(val("force_reduced", 1.0)), key=key + "frf",
                                                help=T("Fraction of the nominal thrust between throttling start and end"))
    with st.expander(T("Optional: shortened flight and booster return")):
        o1, o2, o3 = st.columns(3)
        for col, box, label in zip(OPTIONAL_SCENARIO_COLUMNS, (o1, o2, o3),
                                   ("Ascent stops at / km", "Booster return stops at / s", "Landing burn (1 = yes, 0 = no)")):
            x = row.get(col, np.nan)
            text = box.text_input(T(label) + T(" (empty = nominal)"), "" if x is None or pd.isna(x) else str(x), key=key + col)
            if text.strip():
                try:
                    scenario[col] = float(text)
                except ValueError:
                    box.error(T("Number expected"))
    return scenario, scen_file, lv_file


def trajectory_tab(cfg):
    p = preset()
    options = ["Calculate with LEAT", "Own trajectory (CSV)"]
    source = st.radio(T("Trajectory"), options, horizontal=True, format_func=T, key=K("traj_source"),
                      index=1 if p.get("user_trajectory") else 0)
    settings, user_df = {}, None
    if source == "Calculate with LEAT":
        c1, c2, c3, c4 = st.columns(4)
        settings["t_max"] = c1.number_input(T("Max. simulation time / s"), 10.0, None, float(C(cfg, "t_max")), step=10.0, key=K("t_max"))
        methods = ["RK45", "RK23", "DOP853", "BDF"]
        nm = C(cfg, "numeric_method")
        settings["numeric_method"] = c2.selectbox(T("Solver"), methods, index=methods.index(nm) if nm in methods else 0, key=K("solver"))
        settings["max_step"] = c3.number_input(T("Max. step / s"), 0.001, None, float(C(cfg, "max_step")), format="%.3f", key=K("max_step"))
        settings["use_ode_break"] = c4.checkbox(T("Stop at altitude"), bool(C(cfg, "use_ode_break")), key=K("ode_break"))
        d1, d2, d3, d4 = st.columns(4)
        settings["atol"] = d1.number_input(T("Absolute tolerance"), 0.0, None, float(C(cfg, "atol")), format="%g", key=K("atol"))
        settings["rtol"] = d2.number_input(T("Relative tolerance"), 0.0, None, float(C(cfg, "rtol")), format="%g", key=K("rtol"))
        settings["height_ode_break"] = d3.number_input(T("Stop altitude / km"), 1.0, None, C(cfg, "height_ode_break") / 1e3, key=K("h_break")) * 1e3
        st.markdown(T("**Data compression** (fewer rows for the emission calculation)"))
        e1, e2, e3, e4 = st.columns(4)
        settings["compress_data"] = e1.checkbox(T("Compress"), bool(C(cfg, "compress_data")), key=K("compress"))
        cm, ca = C(cfg, "compress_method"), C(cfg, "compress_atmosphere")
        settings["compress_method"] = e2.selectbox(T("Interval by"), ["height", "time"], index=["height", "time"].index(cm),
                                                   format_func=T, key=K("compress_method"))
        settings["compress_interval"] = e3.number_input(T("Interval / km or s"), 0.01, None, float(C(cfg, "compress_interval")), key=K("compress_interval"))
        settings["compress_atmosphere"] = e4.selectbox(T("Atmosphere"), ["averages", "latest"], index=["averages", "latest"].index(ca),
                                                       format_func=T, key=K("compress_atm"))
    else:
        st.markdown(T(
            "CSV with one row per time step. Required columns: `t` [s], `h` [km], `lon` [deg], `lat` [deg], "
            "`v` [m/s] and `d_m` [kg] (propellant burnt since the previous row). Optional: `date`; without it the "
            "launch date of the scenario plus `t` is used. The active stages per row (`active_phases`, "
            "`time_interval`) are taken from the launch vehicle of the scenario unless the file contains them. "
            "LEAT trajectory files (`trajectory_*_input.csv`) can be used directly."))
        up = st.file_uploader(T("Trajectory file"), type=["csv"], key=K("traj_upload"))
        if p.get("user_trajectory"):
            fallback, fallback_label = p["user_trajectory"], T("Use the trajectory of the loaded run")
        else:
            fallback = os.path.join(INPUT, "trajectory_2023-013_Starlink5492_input.csv")
            fallback_label = T("Use the example input_data/trajectory_2023-013_Starlink5492_input.csv")
        use_fallback = st.checkbox(fallback_label, value=up is None, key=K("traj_fallback"))
        if up is not None:
            user_df = pd.read_csv(up)
        elif use_fallback:
            user_df = pd.read_csv(fallback)
        if user_df is not None:
            if "d_m" not in user_df.columns and st.checkbox(
                    T("No d_m column: use the nominal mass flow of the active stages (no throttling, so too high for "
                      "throttled flights; Starlink example: +9 %)"), value=True, key=K("fill_d_m")):
                user_df.attrs["fill_d_m"] = True
            st.dataframe(user_df.head(8), width="stretch")
            missing = [c for c in ["t", "h", "lon", "lat", "v"] if c not in user_df.columns]
            if missing:
                st.error(T("Missing columns: {cols}", cols=missing))
                user_df = None
    return settings, user_df


def emission_tab(cfg):
    p = preset()
    settings = {}
    settings["calculate_emissions"] = st.checkbox(T("Calculate emissions"), bool(C(cfg, "calculate_emissions")), key=K("calc_em"))
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f"**{T('Emission indices')}**")
        settings["use_emission_indices"] = st.checkbox(T("Use emission indices"), bool(C(cfg, "use_emission_indices")), key=K("use_ei"))
        methods = emission_index_methods()
        m = C(cfg, "emission_index_method")
        settings["emission_index_method"] = st.selectbox(T("Method"), methods, index=methods.index(m) if m in methods else 0, key=K("ei_method"))
        settings["calculate_black_carbon"] = st.checkbox(T("Black carbon (James et al. 2021)"), bool(C(cfg, "calculate_black_carbon")), key=K("bc"))
    with c2:
        st.markdown("**NASA CEA**")
        settings["use_nasa_cea"] = st.checkbox(T("Use NASA CEA"), bool(C(cfg, "use_nasa_cea")), key=K("use_cea"))
        settings["cea_backend"] = st.selectbox(T("CEA program"), ["open", "fcea2"], index=["open", "fcea2"].index(C(cfg, "cea_backend")),
                                               help=T("open: NASA CEA v3.3.4 (included for Windows x64), fcea2: FCEA2.exe in NASA_CEA/"),
                                               key=K("cea_backend"))
        settings["rocket_equilibrium"] = st.checkbox(T("Equilibrium"), bool(C(cfg, "rocket_equilibrium")), key=K("eq"))
        settings["rocket_frozen"] = st.checkbox(T("Frozen"), bool(C(cfg, "rocket_frozen")), key=K("fr"))
        settings["frozen_nfz"] = st.selectbox(T("Freezing point (frozen)"), [1, 2, 3], index=[1, 2, 3].index(int(C(cfg, "frozen_nfz"))),
                                              help=T("1 = chamber, 2 = throat, 3 = exit"), key=K("nfz"))
    with c3:
        st.markdown("**Cantera**")
        settings["use_cantera"] = st.checkbox(T("Use Cantera"), bool(C(cfg, "use_cantera")), key=K("use_ct"))
        settings["cantera_skip_failed_engines"] = st.checkbox(
            T("Skip engines Cantera cannot solve (solid propellants)"), bool(C(cfg, "cantera_skip_failed_engines")), key=K("ct_skip"))
    st.markdown(T("**Afterburning** (NASA CEA and Cantera)"))
    a1, a2, a3, a4 = st.columns(4)
    settings["afterburning"] = a1.checkbox(T("Afterburning"), bool(C(cfg, "afterburning")), key=K("ab"))
    probs = ["hp", "tp", "uv"]
    settings["problem_afterburning"] = a2.selectbox(T("CEA problem"), probs, index=probs.index(C(cfg, "problem_afterburning")), key=K("ab_problem"))
    xab_default = ", ".join(f"{v:g}" for v in p.get("x_ab_values") or [C(cfg, "x_ab")])
    xab_text = a3.text_input(T("Uncertainty factor x_ab (one or more, comma separated)"), xab_default, key=K("xab"),
                             help=T("Several values, e.g. 1, 2, 4, 8: LEAT runs once per value; the results can be compared "
                                    "in the result window. x_ab only changes NASA CEA and Cantera with afterburning."))
    try:
        values = sorted(set(parse_numbers(xab_text)))
    except ValueError:
        a3.error(T("Numbers separated by commas, e.g. 1, 2, 4"))
        values = [float(cfg.x_ab)]
    values = [v for v in values if v > 0] or [float(cfg.x_ab)]
    settings["x_ab"] = values[0]
    settings["x_ab_values"] = values
    bal = ["gross", "net"]
    settings["afterburning_balance"] = a4.selectbox(T("Air balance"), bal, index=bal.index(C(cfg, "afterburning_balance")), key=K("ab_balance"))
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
    for box, x, xlabel in ((c1, "t", T("Time / s")), (c2, "downrange_km", T("Downrange / km"))):
        fig = go.Figure(go.Scatter(x=df[x], y=df["h"], mode="lines", name=T("Booster"), line=dict(color=RECOVERY_COLOR, width=1.6)))
        fig.add_trace(go.Scatter(x=burn[x], y=burn["h"], mode="markers", name=T("Burning (d_m > 0)"),
                                 marker=dict(color="#EE7733", size=5)))
        box.plotly_chart(base_layout(fig, xlabel, T("Altitude / km"), 300), width="stretch", theme=None)
    st.caption(T("{title}: {n} rows, t = {t0:.0f} to {t1:.0f} s, max. altitude {h:.0f} km, downrange {x:.0f} km, "
                 "propellant {m:,.1f} t (one booster).", title=title, n=len(df), t0=df["t"].min(), t1=df["t"].max(),
                 h=df["h"].max(), x=df["downrange_km"].max(), m=df["d_m"].sum() / 1e3))


def recovery_tab(cfg, scenario):
    """Returns (settings, own template or None, status) with status 'none', 'default', 'own', 'own_missing' or 'missing'."""
    p = preset()
    st.markdown(T("Booster return of RTLS, ADSL and SEA scenarios. The return leg is taken from a telemetry template "
                  "(`input_data/recovery/`), turned onto the launch azimuth and moved onto the launch date."))
    settings = {"calculate_recovery": st.checkbox(T("Calculate booster return"), bool(C(cfg, "calculate_recovery")), key=K("rec"))}
    c1, c2, c3 = st.columns(3)
    settings["recovery_shock"] = c1.checkbox(T("Afterburning behind the bow shock"), bool(C(cfg, "recovery_shock")), key=K("rec_shock"))
    settings["recovery_nox_t_min"] = c2.number_input(T("Min. post-shock temperature for air NOx / K"), 0.0, None,
                                                     float(C(cfg, "recovery_nox_t_min")), key=K("rec_nox"))
    states = ["static", "total"]
    settings["afterburning_state"] = c3.selectbox(T("Shock state for afterburning"), states, index=states.index(C(cfg, "afterburning_state")),
                                                  format_func=T, key=K("rec_state"))

    st.markdown(f"**{T('Template')}**")
    rec = recovery_module()
    vehicle, site = scenario["launch_vehicle"], scenario["launch_site"]
    rtype = rec.get_recovery_type(vehicle)
    template_df = None
    if rtype is None:
        st.info(T("'{v}' has no RTLS, ADSL or SEA in its name: no booster return is calculated for this launch vehicle.", v=vehicle))
        return settings, None, "none"
    default_path = None
    try:
        default_path = rec._find_template_path(vehicle, site, rtype, folder=os.path.join(INPUT, "recovery"))
    except FileNotFoundError:
        pass
    own = st.radio(T("Template"), ["Default template", "Own template (CSV)"], horizontal=True, format_func=T,
                   key=K("rec_template_source"), index=1 if p.get("recovery_template") else 0)
    if own == "Default template":
        if default_path is None:
            st.warning(T("No template for {v} / {s} / {r} in input_data/recovery/. Expected a file "
                         "'<family>_{alias}_{r}_telemetry.csv' whose family is the start of the vehicle name, or upload "
                         "an own template.", v=vehicle, s=site, r=rtype, alias=rec.recovery_site_aliases.get(site, site)))
            return settings, None, "missing"
        st.markdown(T("{r} return of **{v}** from **{s}**: `input_data/recovery/{f}`", r=rtype, v=vehicle, s=site,
                      f=os.path.basename(default_path)))
        df_default = pd.read_csv(default_path)
        template_preview(df_default, T("Default template"))
        st.download_button(T("Download this template as a starting point for an own one"), df_default.to_csv(index=False).encode("utf-8"),
                           os.path.basename(default_path), "text/csv")
        return settings, None, "default"
    st.markdown(T(
        "CSV with one row per time step of the booster: `t` [s], `h` [km], `v` [m/s], `downrange_km` [km from the "
        "launch site along the launch azimuth] and `d_m` [kg propellant since the previous row]. Rows with `d_m` > 0 "
        "burn with the booster engine; `active_phases` and `time_interval` are added if missing. `lon`, `lat` and "
        "`date` are calculated from the launch site, the azimuth and the launch date. The template is used for this "
        "run only ({r} return); input_data/recovery/ is not changed.", r=rtype))
    up = st.file_uploader(T("Booster return template"), type=["csv"], key=K("rec_template_upload"))
    source = up
    if up is None and p.get("recovery_template") and st.checkbox(T("Use the template of the loaded run"), True, key=K("rec_loaded")):
        source = p["recovery_template"]
    if source is not None:
        try:
            template_df = complete_template(pd.read_csv(source))
            template_preview(template_df, T("Own template"))
        except Exception as e:
            st.error(T("Template not usable: {e}", e=e))
            template_df = None
    return settings, template_df, "own" if template_df is not None else ("own_missing" if default_path else "missing")


def study_box(cfg, scenario, em_settings):
    """Parameter study: one parameter with several values (combined with the x_ab values)."""
    p = preset()
    with st.expander(T("Parameter study (optional)"), expanded=bool(p.get("study_parameter"))):
        st.caption(T("LEAT runs once per value (and per x_ab value). The runs are stored in subfolders of one run folder "
                     "and can be compared in the result window."))
        names = [None] + list(STUDY_PARAMS)
        c1, c2 = st.columns([1, 2])
        default = p.get("study_parameter") if p.get("study_parameter") in STUDY_PARAMS else None
        param = c1.selectbox(T("Parameter"), names, index=names.index(default), key=K("study_param"),
                             format_func=lambda n: T("none") if n is None else f"{T(STUDY_PARAMS[n][0])} / {STUDY_PARAMS[n][1]} ({n})")
        if param is None:
            return None, [], None
        current = scenario.get(param) if STUDY_PARAMS[param][2] == "scenario" else em_settings.get(param, getattr(cfg, param, ""))
        vals = p.get("study_values") if default == param and p.get("study_values") else [current]
        text = c2.text_input(T("Values (comma separated)"), ", ".join(f"{float(v):g}" for v in vals), key=K(f"study_values_{param}"))
        try:
            values = list(dict.fromkeys(parse_numbers(text)))
        except ValueError:
            return param, [], T("Numbers separated by commas, e.g. 1, 2, 4")
        if param == "frozen_nfz":
            values = list(dict.fromkeys(int(v) for v in values))
            if any(v not in (1, 2, 3) for v in values):
                return param, values, T("Freezing point: 1, 2 or 3")
        if param == "force_reduced" and any(not 0 <= v <= 1 for v in values):
            return param, values, T("Throttled thrust between 0 and 1")
        if not values:
            return param, [], T("Enter at least one value")
        return param, values, None


def study_runs(param, values, xab_values):
    """[{label, folder, value, x_ab}] of all runs; a single run has label '' and folder ''."""
    out = []
    for v in (values or [None]):
        for x in xab_values:
            label, name = [], []
            if v is not None:
                label.append(f"{param} = {v:g}")
                name.append(f"{param}_{v:g}")
            if len(xab_values) > 1:
                label.append(f"x_ab = {x:g}")
                name.append(f"x_ab_{x:g}")
            out.append(dict(label=", ".join(label), folder="__".join(name), value=v, x_ab=x))
    return out


def check_inputs(cfg, scenario, lv_file, em, rec_settings, rec_status, user_df, study_error):
    """Plausibility check before the start: [(level, message)] with level 'ok', 'warn' or 'error'."""
    out = []
    try:
        pd.to_datetime(scenario["date"])
        out.append(("ok", T("Launch date readable")))
    except Exception:
        out.append(("error", T("Launch date not readable: '{d}' (format 2025-01-31T12:00:00)", d=scenario["date"])))
    if scenario["h_gt_end"] < scenario["h_gt_start"]:
        out.append(("warn", T("Gravity turn ends below its start altitude")))
    if scenario["t_fr_end"] < scenario["t_fr_start"]:
        out.append(("warn", T("Throttling ends before it starts")))
    # Launch vehicle: engines and fuels of the stages with propellant
    path = os.path.join(INPUT, lv_file)
    df_lv, df_eng = read_sheet(path, "LV_Database"), read_sheet(path, "Engine")
    row = df_lv.loc[scenario["launch_vehicle"]]
    if isinstance(row, pd.DataFrame):
        row = row.iloc[0]
    stages = [s for s in STAGES if f"{s}_engine" in row.index and pd.notna(row[f"{s}_engine"])
              and pd.to_numeric(row.get(f"{s}_total_propellant", 0), errors="coerce") > 0]
    engines = {str(row[f"{s}_engine"]) for s in stages}
    missing = sorted(e for e in engines if e not in df_eng.index.astype(str))
    if missing:
        out.append(("error", T("Engines missing in the Engine sheet of {f}: {e}", f=lv_file, e=", ".join(missing))))
    else:
        out.append(("ok", T("Engines of {v} in the Engine sheet: {e}", v=scenario["launch_vehicle"], e=", ".join(sorted(engines)))))
    fuels = {str(row[f"{s}_fuel"]) for s in stages if pd.notna(row.get(f"{s}_fuel"))}
    calc = em["calculate_emissions"]
    if calc and not (em["use_emission_indices"] or em["use_nasa_cea"] or em["use_cantera"]):
        out.append(("warn", T("Calculate emissions is on, but no method is chosen")))
    if calc:
        ei = emission_index_table()
        known = set(ei.loc[ei["method"] == em["emission_index_method"], "fuel"].astype(str))
        no_ei = sorted(fuels - known)
        if no_ei and em["use_emission_indices"]:
            out.append(("error", T("No emission indices of method {m} for: {f}", m=em["emission_index_method"], f=", ".join(no_ei))))
        elif no_ei:
            out.append(("warn", T("No emission indices of method {m} for {f}: no fallback if NASA CEA fails, no black carbon",
                                  m=em["emission_index_method"], f=", ".join(no_ei))))
        else:
            out.append(("ok", T("Emission indices ({m}) for all fuels: {f}", m=em["emission_index_method"], f=", ".join(sorted(fuels)))))
    if calc and em["use_nasa_cea"]:
        if em["cea_backend"] == "open":
            exe = os.path.join(ROOT, "NASA_CEA", "open", "cea.exe" if os.name == "nt" else "cea")
            libs = os.path.join(ROOT, "NASA_CEA", "open")
        else:
            exe = os.path.join(ROOT, "NASA_CEA", cfg.nasa_cea_exe)
            libs = os.path.join(ROOT, "NASA_CEA")
        need = [exe, os.path.join(libs, "thermo.lib"), os.path.join(libs, "trans.lib")]
        lost = [os.path.relpath(f, ROOT) for f in need if not os.path.isfile(f)]
        if lost:
            hint = T("install with python scripts/get_cea.py") if em["cea_backend"] == "open" else T("copy FCEA2.exe, thermo.lib and trans.lib into NASA_CEA/")
            out.append(("error", T("NASA CEA program missing: {f} ({h})", f=", ".join(lost), h=hint)))
        else:
            out.append(("ok", T("NASA CEA program found ({b})", b=em["cea_backend"])))
        if not (em["rocket_equilibrium"] or em["rocket_frozen"]):
            out.append(("warn", T("NASA CEA without equilibrium and frozen: no CEA result")))
    if calc and em["use_cantera"]:
        if importlib.util.find_spec("cantera") is None:
            out.append(("error", T("Cantera is not installed (pip install cantera)")))
        solid = sorted(f for f in fuels if any(s in f for s in SOLID_FUELS))
        if solid and not em["cantera_skip_failed_engines"]:
            out.append(("warn", T("Solid propellant ({f}): Cantera cannot solve it, so the Cantera result of the scenario is "
                                  "dropped. Switch on 'Skip engines Cantera cannot solve' to keep the other engines.", f=", ".join(solid))))
    if rec_settings["calculate_recovery"]:
        if rec_status == "missing":
            out.append(("warn", T("No booster return template: the booster return is not calculated")))
        elif rec_status == "own_missing":
            out.append(("warn", T("Own booster return template chosen but not uploaded: the default template is used")))
        elif rec_status in ("default", "own"):
            out.append(("ok", T("Booster return template: {s}", s=T("own") if rec_status == "own" else T("default"))))
    if user_df is not None:
        if user_df["h"].max() > 2000:
            out.append(("warn", T("Own trajectory: max. altitude {h:,.0f}; h is expected in km", h=user_df["h"].max())))
        if "d_m" not in user_df.columns and not user_df.attrs.get("fill_d_m"):
            out.append(("error", T("Own trajectory without d_m column: switch on the nominal mass flow or add d_m")))
        if not user_df["t"].is_monotonic_increasing:
            out.append(("warn", T("Own trajectory: t is not increasing; the rows are sorted by t")))
    if study_error:
        out.append(("error", T("Parameter study: {e}", e=study_error)))
    return out


def show_checks(checks):
    icon = {"ok": ":green[✓]", "warn": ":orange[⚠]", "error": ":red[✗]"}
    st.markdown("  \n".join(f"{icon[level]} {msg}" for level, msg in checks))


def run_tab(cfg, scenario, scen_file, lv_file, traj_settings, user_df, em_settings, rec_settings, rec_template, rec_status):
    own = user_df is not None
    param, pvalues, study_error = study_box(cfg, scenario, {**em_settings, **rec_settings})
    xab_values = em_settings["x_ab_values"]
    runs = study_runs(param, pvalues, xab_values)

    st.markdown(f"**{T('Scenario')}:** {scenario['scenario']} ({scenario['launch_vehicle']}, {scenario['launch_site']}, {scenario['date']})")
    st.markdown(f"**{T('Trajectory')}:** {T('own file') if own else T('calculated by LEAT')}")
    methods = [k for k, on in [(T("emission indices"), em_settings["use_emission_indices"]),
                               ("NASA CEA", em_settings["use_nasa_cea"]), ("Cantera", em_settings["use_cantera"])] if on]
    text = ", ".join(methods) if em_settings["calculate_emissions"] and methods else T("none")
    if rec_settings["calculate_recovery"]:
        text += T("; booster return") + (T(" with own template") if rec_template is not None else "")
    st.markdown(f"**{T('Emissions')}:** {text}")
    if len(runs) > 1:
        st.markdown(T("**Runs:** {n} ({labels}), compared in the result window", n=len(runs),
                      labels="; ".join(r["label"] for r in runs)))
    if len(xab_values) > 1 and not (em_settings["afterburning"] and (em_settings["use_nasa_cea"] or em_settings["use_cantera"])):
        st.warning(T("x_ab only changes NASA CEA and Cantera with afterburning; with the current settings the x_ab runs are equal."))

    st.markdown(f"**{T('Check of the inputs')}**")
    checks = check_inputs(cfg, scenario, lv_file, em_settings, rec_settings, rec_status, user_df, study_error)
    show_checks(checks)
    errors = any(level == "error" for level, _ in checks)

    def settings_for(run):
        conf = {**traj_settings, **{k: v for k, v in em_settings.items() if k != "x_ab_values"}, **rec_settings,
                "x_ab": run["x_ab"], "file_name_launch_vehicle": lv_file}
        scen = dict(scenario)
        if param and STUDY_PARAMS[param][2] == "config":
            conf[param] = run["value"]
        elif param:
            scen[param] = run["value"]
        return scen, {"config": conf, "use_user_trajectory": own, "fill_d_m": bool(own and user_df.attrs.get("fill_d_m")),
                      "template_file": scen_file, "use_recovery_template": rec_template is not None}

    est, n_ref = estimate_runtime(signature(settings_for(runs[0])[1]), len(runs))
    if est is not None:
        st.caption(T("Estimated run time: about {d} (median of {n} earlier GUI runs with the same methods{x}).",
                     d=duration(est), n=n_ref, x=T(", times {k} runs", k=len(runs)) if len(runs) > 1 else ""))
    else:
        st.caption(T("Run time estimate: no earlier GUI run with the same methods yet."))

    if st.session_state.pop("cancelled", False):
        st.warning(T("Run cancelled. The LEAT process was stopped; the folder {f} holds the results up to then.",
                     f=os.path.relpath(st.session_state.get("active_folder", GUI_RUNS), ROOT)))
    if not st.button(T("Run LEAT"), type="primary", disabled=errors):
        if errors:
            st.caption(T("Fix the errors (✗) above to start the run."))
        return

    multi = len(runs) > 1
    parent = new_run_folder(scenario["scenario"])
    if multi:
        os.makedirs(parent, exist_ok=True)
        with open(os.path.join(parent, "study.json"), "w", encoding="utf-8") as f:
            json.dump({"scenario": scenario["scenario"], "parameter": param, "values": pvalues, "x_ab": xab_values,
                       "variants": [{"label": r["label"], "folder": r["folder"]} for r in runs]}, f, indent=2)
    st.session_state["active_folder"] = parent
    st.info(T("Run folder: {f}", f=os.path.relpath(parent, ROOT)))
    st.button(T("Cancel run"), key="cancel_run", icon=":material/stop_circle:",
              on_click=lambda: st.session_state.update(cancelled=True))
    st.caption(T("Cancelling stops the LEAT process and its NASA CEA calls within about a second. Changing an input during the run "
                 "cancels it too; closing the browser tab does not."))
    ok, code = True, None
    t0 = time.time()
    with st.status(T("LEAT is running ..."), expanded=True) as status:
        for i, run in enumerate(runs, start=1):
            scen, settings = settings_for(run)
            folder = start_run(scen, settings, user_df, rec_template, os.path.join(parent, run["folder"]) if multi else parent)
            if multi:
                left = f", {T('about {d} left', d=duration((time.time() - t0) / (i - 1) * (len(runs) - i + 1)))}" if i > 1 else ""
                status.update(label=T("LEAT is running: {lab} ({i}/{n}{left}) ...", lab=run["label"], i=i, n=len(runs), left=left))
            code = run_leat(folder, st.empty())
            ok = code == 0 and (bool(emission_files(folder)) or not em_settings["calculate_emissions"])
            if not ok:
                break
        status.update(label=T("LEAT finished ({d})", d=duration(time.time() - t0)) if ok else
                      T("LEAT stopped (exit code {c}), see the log", c=code), state="complete" if ok else "error")
    if ok:
        st.session_state["result_folder"] = parent
        st.session_state["goto"] = "Results"
        st.rerun()


def input_page():
    cfg = load_config()
    st.title(T("LEAT: Launch Emission Assessment Tool"))
    beta_note()
    st.caption(T("Enter the launch, choose the trajectory and emission settings and start the run. "
                 "Values not shown here keep their value from input_data/config.py."))
    preset_box()
    t1, t2, t3, t4, t5 = st.tabs([T("1 Scenario"), T("2 Trajectory"), T("3 Emissions"), T("4 Booster return"), T("5 Run")])
    with t1:
        scenario, scen_file, lv_file = scenario_tab(cfg)
    with t2:
        traj_settings, user_df = trajectory_tab(cfg)
    with t3:
        em_settings = emission_tab(cfg)
    with t4:
        rec_settings, rec_template, rec_status = recovery_tab(cfg, scenario)
    with t5:
        run_tab(cfg, scenario, scen_file, lv_file, traj_settings, user_df, em_settings, rec_settings, rec_template, rec_status)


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


def species_sums(frames):
    s = pd.Series(dtype=float)
    for f in frames:
        s = s.add(f[species_of(f)].sum(), fill_value=0)
    return s


def combined_frame(frames, species):
    """Rows of ascent and booster return with the previous coordinates, for the binning."""
    return pd.concat([with_previous(f.reindex(columns=["h", "lon", "lat"] + species), ["h", "lon", "lat"])
                      for f in frames], ignore_index=True).fillna(0)


def results_excel(runs, dh, dl, info):
    """Excel workbook of the shown results: totals, layers, binned distributions and data per row."""
    sp_all = []
    for a, r in runs.values():
        for f in [a] + ([r] if r is not None else []):
            sp_all += [s for s in species_of(f) if s not in sp_all and f[s].abs().sum() > 0]
    combined = {lab: combined_frame([a] + ([r] if r is not None else []), sp_all) for lab, (a, r) in runs.items()}
    allc = pd.concat([d[["h", "lon", "lat"]] for d in combined.values()])
    info = dict(info)
    for j, lab in enumerate(runs, start=1):
        info[f"Run {j}"] = lab
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        pd.DataFrame(list(info.items()), columns=["Item", "Value"]).to_excel(xw, sheet_name="Info", index=False)
        totals = pd.DataFrame({f"{lab} / t": d[sp_all].sum() / 1e3 for lab, d in combined.items()})
        totals.rename_axis("Species").sort_values(totals.columns[0], ascending=False).to_excel(xw, sheet_name="Totals")
        layers = []
        for lab, d in combined.items():
            lm = layer_masses(d, sp_all)
            lm.columns = [f"{s} / %" + (f" ({lab})" if len(combined) > 1 else "") for s in sp_all]
            layers.append(100 * lm / lm.sum().replace(0, np.nan))
        pd.concat(layers, axis=1).rename_axis("Layer (approximate)").to_excel(xw, sheet_name="Layers")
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
        for j, (a, r) in enumerate(runs.values(), start=1):
            suffix = f" {j}" if len(runs) > 1 else ""
            a.to_excel(xw, sheet_name=f"Ascent rows{suffix}", index=False)
            if r is not None:
                r.to_excel(xw, sheet_name=f"Return rows{suffix}", index=False)
    return buf.getvalue()


def companion_recovery(files, key):
    scen, label = key.split("  |  ")
    for k, p in files.items():
        s, l = k.split("  |  ")
        if l == label and s != scen and s.startswith(scen) and "recovery" in s:
            return p
    return None


def main_scenarios(files):
    scen = list(dict.fromkeys(k.split("  |  ")[0] for k in files))
    return [s for s in scen if "recovery" not in s] or scen


def short_name(folder):
    """Short legend name of a GUI run folder: 'run 16:26:33' (start time), else the folder name."""
    m = re.match(r"\d{4}-\d\d-\d\d_(\d\d)(\d\d)(\d\d)_", os.path.basename(folder))
    return T("run {t}", t=f"{m[1]}:{m[2]}:{m[3]}") if m else os.path.basename(folder)


def collect_runs(folder, var, chosen, scen, methods, compare, show_rec):
    """Results to show: {label: (ascent, booster return or None, ascent file, return file)} for the chosen runs of the
    folder x the chosen methods, plus the runs of other folders (first run, main scenario, same methods)."""
    runs, skipped = {}, []
    tag = short_name(folder) if compare else ""

    def add(label, files, key):
        if key in files:
            rec = companion_recovery(files, key) if show_rec else None
            runs[label] = (pd.read_csv(files[key]), pd.read_csv(rec) if rec else None, files[key], rec)

    for v in chosen:
        files = emission_files(var[v])
        for m in methods:
            label = ", ".join(x for x in [tag, v if len(chosen) > 1 else "", T(m) if len(methods) > 1 else ""] if x) or T(m)
            add(label, files, f"{scen}  |  {m}")
    for name in compare:
        other = os.path.join(GUI_RUNS, name)
        files = emission_files(next(iter(variants(other).values())))
        scens = main_scenarios(files)
        found = False
        for m in methods:
            key = next((f"{s}  |  {m}" for s in ([scen] if scen in scens else []) + scens if f"{s}  |  {m}" in files), None)
            if key:
                found = True
                add(", ".join(x for x in [short_name(other), T(m) if len(methods) > 1 else ""] if x), files, key)
        if not found:
            skipped.append(name)
    return runs, skipped


def results_page():
    st.title(T("LEAT results"))
    beta_note()
    folders = run_folders()
    labels = [os.path.basename(f) for f in folders]
    current = st.session_state.get("result_folder")
    c1, c2 = st.columns([2, 3])
    choice = c1.selectbox(T("GUI run"), labels, index=labels.index(os.path.basename(current)) if current and os.path.basename(current) in labels else 0) if labels else None
    other = c2.text_input(T("Or another LEAT output folder (with emissions/ and trajectory/)"), "")
    folder = other.strip() or (os.path.join(GUI_RUNS, choice) if choice else None)
    if not folder or not os.path.isdir(folder):
        st.info(T("No results yet. Start a run on the input page."))
        return
    var = variants(folder)
    if len(var) > 1:
        chosen = st.multiselect(T("Runs of this folder to show (several are drawn together in the profiles and the totals)"),
                                list(var), default=list(var), key=f"variants|{folder}")
        if not chosen:
            st.info(T("Choose at least one run."))
            return
    else:
        chosen = list(var)
    files = emission_files(var[chosen[0]])
    if not files:
        st.warning(T("No emission files in this folder."))
        log = os.path.join(var[chosen[0]], "run.log")
        if os.path.exists(log):
            st.code(open(log, encoding="utf-8").read()[-6000:], language=None)
        return
    m1, m2 = st.columns([1, 2])
    scen = m1.selectbox(T("Scenario"), main_scenarios(files))
    meths = [k.split("  |  ")[1] for k in files if k.split("  |  ")[0] == scen]
    methods = m2.multiselect(T("Emission methods (several: compared by line style)"), meths, default=meths[:1],
                             format_func=T, key=f"methods|{folder}|{scen}")
    if not methods:
        st.info(T("Choose at least one emission method."))
        return
    compare = st.multiselect(T("Compare with other GUI runs (their first run and main scenario, same methods)"),
                             [l for l in labels if os.path.join(GUI_RUNS, l) != folder], key="compare_runs")
    key = f"{scen}  |  {methods[0]}"
    has_rec = companion_recovery(files, key) is not None
    show_rec = has_rec and st.checkbox(T("Include booster return"), value=True)
    runs_full, skipped = collect_runs(folder, var, chosen, scen, methods, compare, show_rec)
    if skipped:
        st.warning(T("No result with the chosen methods in: {f}", f=", ".join(skipped)))
    if not runs_full:
        st.warning(T("No results for this choice."))
        return
    runs = {lab: (a, r) for lab, (a, r, _, _) in runs_full.items()}
    primary = next(iter(runs_full))
    df, df_rec, path_main, rec_path = runs_full[primary]
    species = [s for s in species_of(df) if df[s].abs().sum() > 0]
    rec_species = [s for s in species_of(df_rec) if df_rec[s].abs().sum() > 0] if df_rec is not None else []
    if len(runs) > 1:
        st.caption(T("Key figures, 3D views and per-row data: {p}. Profiles, distributions and totals: all {n} shown results.",
                     p=primary, n=len(runs)))
    if df_rec is not None:
        log = os.path.join(os.path.dirname(os.path.dirname(path_main)), "run.log")
        used = re.findall(r"\[Recovery\] Loaded template: (.+)", open(log, encoding="utf-8").read()) if os.path.exists(log) else []
        if used:
            path = used[-1].strip()
            st.caption(T("Booster return template: ") + (os.path.relpath(path, ROOT) if os.path.isabs(path) else path))

    # Totals of the first result
    totals = df[species].sum()
    if show_rec:
        totals = totals.add(df_rec[rec_species].sum(), fill_value=0)
    totals = totals[totals > 0].sort_values(ascending=False)
    default_sp = [s for s in ["CO2", "H2O", "CO", "NO", "BC", "AL2O3", "HCL"] if s in totals.index][:3] or list(totals.index[:3])
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(T("Propellant burnt"), f"{(df['d_m'].sum() + (df_rec['d_m'].sum() if show_rec else 0)) / 1e3:,.1f} t")
    total = df["total_sum_species"].sum() + (df_rec["total_sum_species"].sum() if show_rec else 0) if "total_sum_species" in df else totals.sum()
    k2.metric(T("Emissions (total_sum_species)"), f"{total / 1e3:,.1f} t")
    k3.metric(T("Max. altitude"), f"{df['h'].max():,.1f} km")
    k4.metric(T("Flight time in file"), f"{df['t'].max():,.0f} s")

    from scripts import gui_pdf
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{scen}_{methods[0]}")
    k = ink()
    tab_traj, tab_em, tab_prof, tab_tab = st.tabs([T("Trajectory (3D Earth)"), T("Emissions along the trajectory"),
                                                   T("Altitude, longitude and latitude distribution"), T("Totals and data")])
    lon0, lat0 = float(df["lon"].iloc[0]), float(df["lat"].iloc[0])

    with tab_traj:
        a1, a2, a3 = st.columns(3)
        exag = a1.slider(T("Altitude exaggeration"), 1, 50, 10, key="ex1")
        zoom = a2.slider(T("Zoom (1 = whole trajectory)"), 0.05, 4.0, 1.0, 0.05, key="z1")
        colour = a3.selectbox(T("Colour"), ["Altitude", "Velocity", "Time"], format_func=T, key="c1")
        fig = globe_figure(camera([df] + ([df_rec] if show_rec else []), exag, zoom))
        col = {"Altitude": ("h", T("Altitude / km")), "Velocity": ("v", T("Velocity / m s<sup>−1</sup>")), "Time": ("t", T("Time / s"))}[colour]
        x, y, z = to_xyz(df["lon"], df["lat"], df["h"], exag)
        fig.add_trace(go.Scatter3d(
            x=x, y=y, z=z, mode="lines+markers", name=T("Ascent"),
            line=dict(color=df[col[0]], colorscale="Blues", width=5),
            marker=dict(size=2.5, color=df[col[0]], colorscale="Blues", colorbar=dict(title=col[1], len=0.6, thickness=14)),
            customdata=np.c_[df["t"], df["h"], df["v"], df["lon"], df["lat"]],
            hovertemplate="t = %{customdata[0]:.1f} s<br>h = %{customdata[1]:.1f} km<br>v = %{customdata[2]:.0f} m/s"
                          "<br>lon %{customdata[3]:.2f}°, lat %{customdata[4]:.2f}°<extra>" + T("Ascent") + "</extra>"))
        if show_rec:
            x, y, z = to_xyz(df_rec["lon"], df_rec["lat"], df_rec["h"], exag)
            fig.add_trace(go.Scatter3d(x=x, y=y, z=z, mode="lines", name=T("Booster return"),
                                       line=dict(color=RECOVERY_COLOR, width=4),
                                       customdata=np.c_[df_rec["t"], df_rec["h"]],
                                       hovertemplate="t = %{customdata[0]:.1f} s<br>h = %{customdata[1]:.1f} km<extra>" + T("Booster return") + "</extra>"))
        sx, sy, sz = to_xyz([lon0], [lat0], [0])
        fig.add_trace(go.Scatter3d(x=sx, y=sy, z=sz, mode="markers", name=T("Launch site"),
                                   marker=dict(size=6, color=k["site"], symbol="diamond"), hoverinfo="name"))
        st.plotly_chart(fig, width="stretch", theme=None)
        st.caption(T("Altitude drawn {x}x exaggerated. Drag to rotate, scroll to zoom. Coastlines: Natural Earth 1:110m.", x=exag))
        c1, c2 = st.columns(2)
        legs = [(T("Ascent"), df, TRAJECTORY_COLOR)] + ([(T("Booster return"), df_rec, RECOVERY_COLOR)] if show_rec else [])
        for box, ycol, ylabel, pdf_label, name in ((c1, "h", T("Altitude / km"), T("Altitude / km"), "altitude"),
                                                   (c2, "v", T("Velocity / m s<sup>−1</sup>"), T(r"Velocity / m$\,$s$^{-1}$"), "velocity")):
            f = go.Figure([go.Scatter(x=d["t"], y=d[ycol], mode="lines", line=dict(color=c, width=1.6), name=n) for n, d, c in legs])
            box.plotly_chart(base_layout(f, T("Time / s"), ylabel), width="stretch", theme=None)
            series = [dict(x=d["t"].to_numpy(), y=d[ycol].to_numpy(), label=n, color=c) for n, d, c in legs]
            pdf_button(box, lambda s=series, yl=pdf_label: gui_pdf.lines_pdf(s, T("Time / s"), yl), f"{stem}_{name}.pdf", f"pdf_{name}")

    with tab_em:
        b1, b2, b3, b4 = st.columns(4)
        sp = b1.selectbox(T("Species"), list(totals.index), index=list(totals.index).index(default_sp[0]) if default_sp else 0)
        exag2 = b2.slider(T("Altitude exaggeration"), 1, 50, 10, key="ex2")
        zoom2 = b3.slider(T("Zoom (1 = whole trajectory)"), 0.05, 4.0, 1.0, 0.05, key="z2")
        logc = b4.checkbox(T("Logarithmic colour scale"), True)
        fig = globe_figure(camera([df] + ([df_rec] if show_rec else []), exag2, zoom2))
        parts = [(T("Ascent"), df)] + ([(T("Booster return"), df_rec)] if show_rec and sp in df_rec.columns else [])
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
        for j, ((name, d), dens) in enumerate(zip(parts, dens_all)):
            x, y, z = to_xyz(d["lon"], d["lat"], d["h"], exag2)
            c = np.log10(np.where(dens > 0, dens, np.nan)) if logc else dens
            fig.add_trace(go.Scatter3d(
                x=x, y=y, z=z, mode="markers", name=name,
                marker=dict(size=4 if j == 0 else 3, color=c, colorscale=EMISSION_SCALE, cmin=cmin, cmax=cmax,
                            colorbar=dict(title=(f"log<sub>10</sub>({sp} / kg km<sup>−1</sup>)" if logc else f"{sp} / kg km<sup>−1</sup>"), len=0.6, thickness=14) if j == 0 else None,
                            showscale=j == 0, symbol="circle" if j == 0 else "diamond"),
                customdata=np.c_[d["t"], d["h"], d[sp], dens],
                hovertemplate="t = %{customdata[0]:.1f} s<br>h = %{customdata[1]:.1f} km<br>"
                              f"{sp}: " + "%{customdata[2]:.4g} kg<br>%{customdata[3]:.4g} kg/km<extra>" + name + "</extra>"))
        st.plotly_chart(fig, width="stretch", theme=None)
        st.caption(T("{sp} emitted per km of flight path. Rows without propellant (coasting) stay empty. Total {sp}: {t:,.2f} t.",
                     sp=sp, t=totals.get(sp, 0) / 1e3))

    with tab_prof:
        p1, p2, p3 = st.columns([3, 1, 1])
        sel = p1.multiselect(T("Species (up to 8)"), list(totals.index), default=default_sp, max_selections=8)
        dh = p2.number_input(T("Altitude bin / km"), 0.5, 20.0, 1.0, 0.5)
        frames0 = [df] + ([df_rec] if show_rec else [])
        span = max(max(f["lon"].max() - f["lon"].min(), f["lat"].max() - f["lat"].min()) for f in frames0)
        dl = p3.number_input(T("Lon/lat bin / °"), 0.01, 10.0, float(min(max(round(span / 30, 2), 0.01), 10.0)), 0.01)
        data = combined_frame(frames0, [s for s in sel if s in df.columns or (show_rec and s in df_rec.columns)])
        datas = {lab: combined_frame([a] + ([r] if r is not None else []), sel) for lab, (a, r) in runs.items()}
        multi = len(datas) > 1
        allh = pd.concat([d[["h", "lon", "lat"]] for d in datas.values()])

        def trace_name(s, lab):
            return f"{s}, {lab}" if multi else s

        if not sel:
            st.info(T("Choose at least one species."))
        else:
            logx = st.checkbox(T("Logarithmic emission axis"), True)
            if multi:
                st.caption(T("Colour: species; line style: result ({styles}).",
                             styles=", ".join(f"{lab}: {DASHES[j % len(DASHES)]}" for j, lab in enumerate(datas))))
            # Altitude profile
            edges = np.arange(np.floor(allh["h"].min() / dh) * dh, allh["h"].max() + dh, dh)
            col_of = species_colors(sel)
            fig = go.Figure()
            pdf_series, profs = [], {}
            for j, (lab, d) in enumerate(datas.items()):
                prof = profs[lab] = binned(d, "h", edges, sel)
                for s in sel:
                    y = prof.index.astype(float)
                    xv = prof[s].where(prof[s] > 1e-6 * prof[s].max()) if logx else prof[s]
                    fig.add_trace(go.Scatter(x=xv, y=y, mode="lines", name=trace_name(s, lab),
                                             line=dict(color=col_of[s], width=1.6, shape="vhv", dash=DASHES[j % len(DASHES)]),
                                             hovertemplate=f"{trace_name(s, lab)}: " + "%{x:.4g} kg/km<br>h = %{y:.1f} km<extra></extra>"))
                    pdf_series.append(dict(values=prof[s].to_numpy(), label=trace_name(s, lab), color=col_of[s], linestyle_index=j))
            st.plotly_chart(base_layout(fig, T("Emission per altitude / kg km<sup>−1</sup>"), T("Altitude / km"), 480, logx), width="stretch", theme=None)
            pdf_button(st, lambda e=edges, sr=pdf_series, lg=logx: gui_pdf.stairs_pdf(
                e, sr, T(r"Emission per altitude / kg$\,$km$^{-1}$"), T("Altitude / km"), lg, horizontal=True),
                f"{stem}_altitude_profile.pdf", "pdf_profile")

            # Cumulative profile and approximate layers
            st.markdown(f"**{T('Cumulative emission below an altitude and share per atmospheric layer')}**")
            q1, q2 = st.columns(2)
            fig = go.Figure()
            cum_series = []
            for j, (lab, prof) in enumerate(profs.items()):
                for s in sel:
                    cum = np.concatenate([[0.0], np.cumsum(prof[s].to_numpy() * dh) / 1e3])
                    fig.add_trace(go.Scatter(x=cum, y=edges, mode="lines", name=trace_name(s, lab),
                                             line=dict(color=col_of[s], width=1.6, dash=DASHES[j % len(DASHES)]),
                                             hovertemplate=f"{trace_name(s, lab)}: " + "%{x:.4g} t below %{y:.1f} km<extra></extra>"))
                    cum_series.append(dict(x=cum, y=edges, label=trace_name(s, lab), color=col_of[s], linestyle_index=j))
            q1.plotly_chart(base_layout(fig, T("Emission below the altitude / t"), T("Altitude / km"), 420), width="stretch", theme=None)
            pdf_button(q1, lambda sr=cum_series: gui_pdf.lines_pdf(sr, T("Emission below the altitude / t"), T("Altitude / km")),
                       f"{stem}_cumulative_profile.pdf", "pdf_cumulative")
            rows = []
            for lab, d in datas.items():
                lm = layer_masses(d, sel)
                for s in sel:
                    tot = lm[s].sum()
                    rows.append({T("Species"): trace_name(s, lab), **{layer: 100 * lm.loc[layer, s] / tot if tot > 0 else np.nan for layer in lm.index}})
            layer_tab = pd.DataFrame(rows)
            q2.dataframe(layer_tab, hide_index=True, width="stretch",
                         column_config={c: st.column_config.NumberColumn(format="%.3g %%") for c in layer_tab.columns[1:]})
            q2.caption(T("Share of each species' emission per layer in %. Fixed approximate layer limits (12, 50, 85 km); "
                         "the real tropopause height depends on latitude and season (about 8 to 18 km)."))

            c1, c2 = st.columns(2)
            for box, coord, label in ((c1, "lon", T("Longitude / °")), (c2, "lat", T("Latitude / °"))):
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
                fig = base_layout(fig, label, T("Emission per degree / kg °<sup>−1</sup>"), 380)
                fig.update_layout(legend=dict(orientation="v", yanchor="top", y=1, xanchor="left", x=1.02),
                                  margin=dict(l=70, r=10, t=20, b=55))
                fig.update_yaxes(type="log" if logx else "linear")
                if logx:
                    fig.update_yaxes(dtick=1, minor=dict(ticks="outside", ticklen=2, tickcolor=k["fg"], showgrid=False))
                box.plotly_chart(fig, width="stretch", theme=None)
                pdf_button(box, lambda e=edges, sr=pdf_series, lg=logx, xl=label: gui_pdf.stairs_pdf(
                    e, sr, xl, T(r"Emission per degree / kg$\,$deg$^{-1}$"), lg, legend_outside=True), f"{stem}_{coord}_distribution.pdf", f"pdf_{coord}")
            # Ground track map of the first result
            sp_map = sel[0]
            fig = go.Figure()
            for line in coastlines():
                arr = np.array(line)
                fig.add_trace(go.Scatter(x=arr[:, 0], y=arr[:, 1], mode="lines", line=dict(color=k["map_coast"], width=1),
                                         hoverinfo="skip", showlegend=False))
            m = data[data[sp_map] > 0] if sp_map in data else data.iloc[:0]
            fig.add_trace(go.Scatter(x=m["lon"], y=m["lat"], mode="markers", name=sp_map,
                                     marker=dict(size=7, color=np.log10(m[sp_map]) if len(m) else [], colorscale=EMISSION_SCALE,
                                                 colorbar=dict(title=f"log<sub>10</sub>({sp_map} / kg {T('per row')})", thickness=14)),
                                     customdata=np.c_[m["h"], m[sp_map]] if len(m) else None,
                                     hovertemplate="lon %{x:.2f}°, lat %{y:.2f}°<br>h = %{customdata[0]:.1f} km<br>"
                                                   + sp_map + ": %{customdata[1]:.4g} kg<extra></extra>"))
            pad = max(2.0, 0.15 * max(data["lon"].max() - data["lon"].min(), data["lat"].max() - data["lat"].min()))
            fig = base_layout(fig, T("Longitude / °"), T("Latitude / °"), 480)
            fig.update_xaxes(range=[data["lon"].min() - pad, data["lon"].max() + pad])
            fig.update_yaxes(range=[data["lat"].min() - pad, data["lat"].max() + pad], scaleanchor="x", scaleratio=1)
            st.markdown(T("**Ground track: {sp} per row** ({p})", sp=sp_map, p=primary))
            st.plotly_chart(fig, width="stretch", theme=None)
            if len(m):
                pdf_button(st, lambda lo=m["lon"].to_numpy(), la=m["lat"].to_numpy(), v=m[sp_map].to_numpy(), s=sp_map, pd_=pad: gui_pdf.ground_track_pdf(
                    coastlines(), lo, la, v, f"log$_{{10}}$({s} / kg {T('per row')})", pd_, T("Longitude / °"), T("Latitude / °")),
                    f"{stem}_ground_track_{sp_map}.pdf", "pdf_ground")

    with tab_tab:
        tab = pd.DataFrame({T("Species"): totals.index, T("Mass / t"): totals.values / 1e3,
                            T("Share of total_sum_species / %"): 100 * totals.values / total})
        st.markdown(f"**{primary}**")
        st.dataframe(tab, width="stretch", hide_index=True,
                     column_config={T("Mass / t"): st.column_config.NumberColumn(format="%.4g"),
                                    T("Share of total_sum_species / %"): st.column_config.NumberColumn(format="%.3g")})
        if len(runs) > 1:
            comp = {f"{lab} / t": species_sums([a] + ([r] if r is not None else [])) / 1e3 for lab, (a, r) in runs.items()}
            first = list(comp)[0]
            tab = pd.DataFrame(comp).loc[lambda x: x.max(axis=1) > 0].sort_values(first, ascending=False)
            for c in list(comp)[1:]:
                with np.errstate(divide="ignore", invalid="ignore"):
                    tab[f"Δ {c[:-4]} / %"] = 100 * (tab[c] / tab[first].replace(0, np.nan) - 1)
            tab = tab.rename_axis(T("Species")).reset_index()
            st.markdown(T("**Totals of the shown results** (Δ: change against {f})", f=first[:-4]))
            st.dataframe(tab, width="stretch", hide_index=True,
                         column_config={c: st.column_config.NumberColumn(format="%+.3g" if c.startswith("Δ") else "%.4g")
                                        for c in tab.columns[1:]})
        b1, b2, b3 = st.columns(3)
        b1.download_button(T("Download totals (CSV)"), tab.to_csv(index=False).encode("utf-8"), "totals.csv", "text/csv")
        info = {"Scenario": scen, "Methods": ", ".join(methods),
                "Run folder": os.path.relpath(folder, ROOT) if os.path.isabs(folder) else folder,
                "Booster return included": "yes" if show_rec else "no",
                "Altitude bin / km": dh, "Longitude/latitude bin / deg": dl,
                "Binning": "each row's emission is spread evenly over the altitude or coordinate interval it covers",
                "Layers": "approximate fixed limits 12, 50, 85 km",
                "Units": "masses in kg per row; totals in t; distributions in kg per km altitude or kg per degree",
                "Created with": "LEAT V1.2.0 GUI (beta)"}
        b2.download_button(T("Download results (Excel)"), data=lambda r=runs, a=dh, b=dl, i=info: results_excel(r, a, b, i),
                           file_name=f"{stem}_results.xlsx", key="xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        if os.path.commonpath([os.path.abspath(folder), GUI_RUNS]) == GUI_RUNS:
            b3.download_button(T("Download run folder (ZIP)"), data=lambda f=folder: folder_zip(f),
                               file_name=os.path.basename(folder) + ".zip", mime="application/zip", key="zip")
        st.caption(T("Excel: sheets Info, Totals, Layers, Altitude profile, Longitude distribution, Latitude distribution "
                     "(all species, bins as in the distribution tab) and the data per row of the ascent and the booster "
                     "return of each shown result. ZIP: the whole run folder with inputs, log and all output files."))
        with st.expander(T("Emission data per row")):
            st.dataframe(df, width="stretch")
        st.caption(T("File: {f}", f=os.path.relpath(path_main, ROOT)) + (T("; booster return: {f}", f=os.path.relpath(rec_path, ROOT)) if show_rec and rec_path else ""))


# ---------------------------------------------------------------- main
if "goto" in st.session_state:
    st.session_state["page"] = st.session_state.pop("goto")
elif "page" not in st.session_state and st.query_params.get("page") in ("Input", "Results"):
    st.session_state["page"] = st.query_params["page"]     # e.g. http://localhost:8501/?page=Results
if "lang" not in st.session_state and st.query_params.get("lang") in ("en", "de"):
    st.session_state["lang"] = "Deutsch" if st.query_params["lang"] == "de" else "English"
st.sidebar.radio("Language / Sprache", ["English", "Deutsch"], key="lang", horizontal=True)
page = st.sidebar.radio(T("Window"), ["Input", "Results"], key="page", format_func=T)
st.sidebar.markdown("---")
st.sidebar.caption(T("LEAT V1.2.0, GUI beta test. Runs are stored in output_data/gui/."))
st.sidebar.caption(T("Dark mode: menu ⋮ (top right) → Settings → theme, or start with --theme.base dark. The plots follow "
                     "the theme from the next input on; the PDF export always uses the print style."))
if page == "Input":
    input_page()
else:
    results_page()
