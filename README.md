# **LEAT**

### _Launch Emission Assessment Tool_

LEAT is a Python-based tool licensed under the GNU Affero General Public License v3.0. The licence can be found in LICENSE.txt. For licensing outside the AGPL v3.0 (e.g. use in closed-source or commercial software), please contact jan-steffen.fischer[at]ecodeltav.com. It is designed to calculate the global emissions of specified launch vehicles. By combining trajectory simulation, atmospheric modeling, emission inventories, and optional integrating NASA's Chemical Equilibrium Analysis (CEA), it provides detailed insights into launch vehicle emissions. The program is highly customizable and supports both simplified and advanced emission calculations. 
LEAT is a scientific project and if you use it for publications or presentations in science, please support the project by citing the tool as following:
Jan-Steffen Fischer and Sebastian Winterhoff and Stefanos Fasoulas, Launch Emission Assessment Tool (LEAT), Version 1.2.0. University of Stuttgart. 2026. Available: https://github.com/lcasts/LEAT

---

## **Features**

- **Trajectory simulation**: Calculates detailed launch trajectories for each launch vehicle.
- **Atmospheric modeling**: Integrates environmental data from pymsis module for accurate analysis.
- **Emission analysis**: Computes emissions using Emission Indices, NASA CEA or Cantera, including afterburning with the entrained air.
- **Booster recovery**: Computes trajectory and emissions of returning boosters (RTLS, ADSL, SEA) from telemetry templates.
- **Customizable scenarios**: Easily specify launches, configurations, and analysis parameters.

---

## **How to Use**

### 1. **Include NASA CEA Software & Prepare Input Data**

- Include NASA CEA Software:

  - Since V1.2.0 LEAT uses the open-source NASA CEA (https://github.com/nasa/cea, Apache License 2.0), version **v3.3.4**, by default (`cea_backend = "open"` in `config.py`). The Windows x64 build (`cea.exe`, `thermo.lib`, `trans.lib`, unmodified release files of v3.3.4) is included in `NASA_CEA/open/` together with its LICENSE.txt and NOTICE.txt, so nothing has to be installed on Windows. On Linux and macOS install the matching build from the LEAT folder with
    ```
    python scripts/get_cea.py
    ```
    The script downloads the command line program `cea` and its `thermo.lib` and `trans.lib` of the v3.3.4 release (Linux x86_64/aarch64, macOS arm64/x86_64; also Windows x64) into `NASA_CEA/open/` and checks their SHA-256 checksums. Alternatively download the three `cea-cli-<platform>-gfortran__...` assets from https://github.com/nasa/cea/releases/tag/v3.3.4 by hand, rename them to `cea(.exe)`, `thermo.lib` and `trans.lib`, and put them into the folder `cea_open_folder_path` (default `NASA_CEA/open/`). Other platforms: build CEA from source (see the CEA README) and copy the three files there.
  - The former closed FCEA2 (CEA2 of 2004, `https://software.nasa.gov/software/LEW-17687-1`) can still be used with `cea_backend = "fcea2"`: put `FCEA2.exe`, `thermo.lib` and `trans.lib` into `/NASA_CEA`. The backend can also be set with the environment variable `LEAT_CEA_BACKEND` (`open` or `fcea2`). Both backends give the same results within the output precision of FCEA2: equilibrium totals within 0.02 %; frozen results deviate by up to a few percent for minor species because FCEA2 writes the frozen nozzle exit composition with 5 decimals only (see changelog V1.2.0). NASA CEA is licensed under the Apache License 2.0; `get_cea.py` stores its LICENSE.txt and NOTICE.txt next to the program.
  - Open CEA vs. FCEA2: for the three GMD use cases the equilibrium results agree within 0.02 % for the totals of all species above 1 ppm of the emitted mass and within 0.23 % for the profiles. Frozen results deviate by up to 3 % in the totals (NO up to 2.4 %, CO2 up to 0.22 %) and by up to 12 % in single rows, because FCEA2 writes the frozen nozzle exit composition with 5 decimals only; with this rounding applied to CEA v3.3.4 the deviation drops to 0.012 % (totals) and 0.12 % (profiles). The open backend therefore gives the more precise frozen results. Details in the changelog V1.2.0.
  - You can still calculate the trajectory and use emission indices without NASA CEA (`use_nasa_cea = False`).

- Update all required data files in the `input_data` folder:

  - All Excel Files include an extra README sheet for further informations.
  - `config.py`: Core configuration file to customize analysis.
  - `emission_indices.xlsx`: Emission indices for simplified calculations.
  - `launch_sites.xlsx`: Definitions of launch sites.
  - `LV_Database.xlsx`: Database of launch vehicles (engines, fuel, force, etc.), default.
  - `scenarios.xlsx`: Definitions of launch scenarios (use cases), default.
  - `LV_Database_GMD.xlsx` and `scenarios_GMD_emission.xlsx`: Input of the GMD paper examples.
  - `trajectory_2023-013_Starlink5492_input.csv`: Example file if you want to skip the trajectory calculation by using already existing data.
  - `recovery/`: Booster return telemetry templates (only needed with `calculate_recovery = True`).

### 2. **Customize Configurations**

- Modify the `config.py` file to define your analysis:
  - **Scenarios**: Specify scenarios to process (`user_defined_scenarios` or all scenarios).
  - **Simulation**: Adjust numerical methods, tolerances, and simulation duration.
  - **Emission settings**: Choose between simplified emission indices or NASA CEA for calculations.
  - **Data compression**: Optimize runtime by compressing atmospheric data.
  - **Recovery**: Switch on the booster return with `calculate_recovery` (default `False`).
- Since V1.2.0 the term "emission index" (EI) replaces "emission factor" as in the GMD paper: `use_emission_indices`, `emission_index_method`, `file_name_emission_indices`, `sheet_name_emission_indices`, input file `emission_indices.xlsx` (sheet `Emission_Indices`) and output files `*_Emission_Indices.csv`. A `config.py` with the old names still runs: the old names, the file `emission_factors.xlsx` and the sheet `Emission_Factors` are used with a deprecation warning.
- The emission index method `LEAT` contains mass-weighted mean emission indices per fuel and 5 km altitude band (0 to 120 km), derived in V1.2.0 from the LEAD v1.0.0 launch emission inventory 2019-2025 (doi:10.5281/zenodo.24190104; LEAT V1.1.0, NASA CEA equilibrium, x_ab = 4). The README sheet of `emission_indices.xlsx` describes the derivation; the notes column gives the number of launches and the propellant mass per band. Cells based on few launches are marked as thin.
- Input files are set in `config.py` with `file_name_scenarios` and `file_name_launch_vehicle`, or without editing via the environment variables `LEAT_SCENARIO_FILE` and `LEAT_LV_DATABASE`.
- To rerun the GMD paper examples use `scenarios_GMD_emission.xlsx` and `LV_Database_GMD.xlsx`, e.g. in PowerShell:
  ```powershell
  $env:LEAT_SCENARIO_FILE = 'scenarios_GMD_emission.xlsx'; $env:LEAT_LV_DATABASE = 'LV_Database_GMD.xlsx'; python main.py
  ```

### 3. **Run the Program**

1. **Set Up the Virtual Environment** (Python >= 3.10)

   - Create a virtual environment (if not already created):
     ```bash
     python -m venv venv
     ```
   - Activate the virtual environment:
     - On Windows:
       ```bash
       venv\Scripts\activate
       ```
     - On macOS/Linux:
       ```bash
       source venv/bin/activate
       ```

2. **Install Required Python Modules**

   - Install the dependencies listed in `requirements.txt`:
     ```bash
     pip install -r requirements.txt
     ```

3. **Execute the Main Script**

   - Run the program:
     ```bash
     python main.py
     ```

4. **View the Results**
   - Results will be saved in the `output_data` folder:
     - **`emissions/`**: emissions per time step and calculation method as CSV (`EMIS_<scenario>_<method>.csv`; booster return as `EMIS_<scenario>_<mode>_recovery_<method>.csv`).
     - **`trajectory/`**: trajectory per time step as CSV (`TRAJ_RAW_*`: solver output, `TRAJ_COMP_*`: compressed, `trajectory_*_input.csv`: input of the emission calculation).
     - **`data_raw/excel/`**: raw results of NASA CEA and Cantera as Excel files (per engine and phase, and per row of the afterburning).
     - **`data_raw/txt/`**: NASA CEA input and output files (`.inp`, `.out`).
   - The GUI writes the same files into its run folder and can additionally export the shown results as one Excel workbook (see section 4).

### 4. **Graphical User Interface (optional, beta)**

> **Beta test:** the GUI is new in V1.2.0 and still in testing. Results are computed by the same LEAT code as `python main.py`; please check them against a `main.py` run for important work and report problems or suggestions to the contact below.

- Install the two additional modules and start the GUI from the LEAT folder:
  ```bash
  pip install -r requirements_gui.txt
  streamlit run gui.py
  ```
  The GUI opens in the browser (http://localhost:8501).
- **Input window**: one tab per step (scenario, trajectory, emissions, booster return, run). A scenario of the scenario files serves as template; launch vehicle and launch site are chosen from the databases. Instead of the trajectory calculation an own trajectory can be loaded as CSV with the columns `t` [s], `h` [km], `lon`, `lat` [deg], `v` [m/s] and `d_m` [kg propellant since the previous row], optionally `date`; the active stages per row are taken from the launch vehicle of the scenario. Without `d_m` the nominal mass flow of the stages can be used (no throttling, so it overestimates throttled flights). Settings not shown keep their value from `config.py`. Input labels give quantity and unit as "quantity / unit".
- **Settings of an earlier run**: *Load the settings of an earlier run* fills all tabs with the scenario, the settings, the x_ab values, the parameter study and an own trajectory or template of a former GUI run; the new run gets a new folder.
- **Check before the start**: the tab *Run* checks the inputs and marks each point with ✓, ⚠ or ✗: launch date, engines of the launch vehicle in the Engine sheet, emission indices of the chosen method for all fuels of the vehicle, NASA CEA program present, Cantera installed and solid propellants with Cantera, booster return template, columns and units of an own trajectory. Errors (✗) block the start.
- **Run time and cancel**: the tab *Run* estimates the run time from earlier GUI runs with the same methods (median, times the number of runs). A running calculation can be cancelled; this stops LEAT and its NASA CEA calls within about a second (also when an input is changed during the run; closing the browser tab does not stop it).
- **Booster return templates**: the tab *Booster return* shows which template of `input_data/recovery/` is used for the chosen launch vehicle and launch site (or warns if none fits), with a preview of altitude over time and downrange; the template can be downloaded as a starting point. An own template can be uploaded for a single run (columns `t` [s], `h` [km], `v` [m/s], `downrange_km` [km along the launch azimuth], `d_m` [kg propellant since the previous row]; `active_phases` and `time_interval` are added if missing, `lon`, `lat` and `date` are calculated from launch site, azimuth and launch date). It is stored in the run folder; `input_data/recovery/` is not changed. The recovery mode still comes from the vehicle name (RTLS, ADSL, SEA).
- **Result window**: trajectory on a 3D Earth (altitude exaggerated, coloured by altitude, velocity or time), emissions per km of flight path along the trajectory, altitude profiles and longitude and latitude distributions of the chosen species (each row's emission is spread evenly over the altitude or coordinate interval it covers), the cumulative emission below each altitude with the share per approximate atmospheric layer (0–12, 12–50, 50–85, > 85 km; fixed limits, the real tropopause height varies with latitude and season), ground track map and the totals as table and CSV. The booster return is shown with the ascent if it was calculated. Other LEAT output folders can be opened as well.
- **Several x_ab values and parameter studies**: enter e.g. `1, 2, 4, 8` as afterburning factor; LEAT runs once per value. x_ab only changes NASA CEA and Cantera with afterburning. In *Parameter study* of the tab *Run* one further parameter can be varied (payload mass, azimuth, gravity turn angle, start and end altitude, throttling start, end and thrust, CEA freezing point, minimum post-shock temperature for air NOx), combined with all x_ab values. The runs are stored in subfolders of the run folder (`<parameter>_<value>`, `x_ab_<value>`, listed in `study.json`).
- **Comparisons**: in the result window several runs of a study, several emission methods of a run (emission indices, NASA CEA equilibrium and frozen, Cantera) and the results of other GUI runs (their first run and main scenario with the same methods) can be shown together. The altitude profile, the cumulative profile and the longitude and latitude distributions draw them together (colour = species, line style = result), and the totals are listed side by side with the change against the first result in %.
- **Excel export**: the tab *Totals and data* writes the shown results into one Excel workbook (sheets Info, Totals, Layers, Altitude profile, Longitude and Latitude distribution with all species and the bins of the distribution tab, and the data per row of ascent and booster return of each shown result). The whole run folder can be downloaded as ZIP.
- **PDF export**: below each 2D plot a button writes the plot as PDF with matplotlib in the format of the LEAT figures of the dissertation (160 mm wide, 16:9, 10 pt sans-serif, open axes, fixed colour per species).
- **Language and theme**: the sidebar switches between English and German (`?lang=de` in the address opens the German version). Dark mode via the menu ⋮ → Settings or `streamlit run gui.py --theme.base dark`; the plots follow the theme (after a change in the menu from the next input on), the PDF export always uses the print style.
- Each run is written to `output_data/gui/<date>_<time>_<scenario>/` (scenario file, settings, log, run time in `run_info.json` and the usual LEAT output); `config.py` and the input files are not changed. Coastlines: Natural Earth 1:110m (public domain).

**Input window** (scenario tab):

<img src="docs/images/gui_input.png" alt="LEAT GUI input window" width="750">

**Run tab** with the check of the inputs and the run time estimate:

<img src="docs/images/gui_run.png" alt="LEAT GUI run tab with the check of the inputs" width="750">

**Result window**: trajectory with booster return on the 3D Earth (Starlink 5492 with ADSL recovery, altitude 10x exaggerated) and CO2 emitted per km of flight path:

<img src="docs/images/gui_trajectory.png" alt="LEAT GUI trajectory on a 3D Earth" width="750">

<img src="docs/images/gui_emissions.png" alt="LEAT GUI emissions along the trajectory" width="750">

Altitude profile, cumulative profile with the share per layer, longitude and latitude distribution and ground track of the chosen species (ascent and booster return), here for a parameter study with two payload masses:

<img src="docs/images/gui_profiles.png" alt="LEAT GUI altitude, longitude and latitude distribution" width="750">

### 5. **Optional Utilities**

- To clean up the output folder:
  ```bash
  python cleanup_output_data.py
  ```

---

## **Folder Structure**

```
.
├── input_data/                 # Contains all input files
│   ├── cea_species.yaml
│   ├── config.py
│   ├── emission_indices.xlsx
│   ├── launch_sites.xlsx
│   ├── LV_Database.xlsx
│   ├── LV_Database_GMD.xlsx    # GMD paper examples
│   ├── scenarios.xlsx
│   ├── scenarios_GMD_emission.xlsx    # GMD paper examples
│   ├── trajectory_2023-013_Starlink5492_input.csv    # Optional
│   └── recovery/               # Booster return telemetry templates
├── NASA_CEA/                   # FCEA2.exe, thermo.lib, trans.lib (cea_backend = "fcea2")
│   └── open/                   # Open-source NASA CEA v3.3.4 (Windows x64 included; others: python scripts/get_cea.py)
├── output_data/                # Folder for storing output results
│   ├── data_raw/               # Raw output files
│   ├── emissions/              # Emission results
│   ├── trajectory/             # Trajectory and atmospheric data
├── scripts/                    # Helper scripts
│   ├── cea_interface.py        # NASA CEA backends (open-source CEA or FCEA2)
│   ├── config_compat.py        # Old config names (before V1.2.0) with deprecation warning
│   ├── data_processing.py
│   ├── emissions.py
│   ├── emissions_recovery.py   # Recovery emissions incl. bow shock
│   ├── get_cea.py              # Downloads the open-source NASA CEA v3.3.4
│   ├── gui_runner.py           # Runs LEAT for the GUI with the GUI settings
│   ├── gui_pdf.py              # PDF export of the GUI plots (matplotlib)
│   ├── gui_i18n.py             # German texts of the GUI
│   ├── gui_data/               # Coastlines for the GUI (Natural Earth 1:110m)
│   ├── trajectory.py
│   └── trajectory_recovery.py  # Recovery trajectory from templates
├── docs/images/                # Screenshots of the GUI for this README
├── cleanup_output_data.py      # Script to clear output data
├── gui.py                      # Optional graphical user interface, beta (streamlit run gui.py)
├── LICENSE.txt                 # Software License Agreement
├── main.py                     # Main entry point for the tool
├── README.md                   # Main README
├── requirements.txt            # Required Python Modules
└── requirements_gui.txt        # Additional modules for the GUI
```

---

## **Technical Notes**

1. **Input Data Requirements**:

   - Ensure the launch vehicle database contains aerodynamic variables incl. `A_e_A_R` (nozzle exit area / reference area); otherwise, the ODE solver will fail.
   - Optional column `UP` in the launch vehicle database: mass not covered by the stage data, carried like the payload (default 0).
   - Optional scenario columns (empty = nominal flight): `h_break_km` (ascent stops at this altitude), `t_recovery_end` (booster return stops at this flight time in s), `recovery_landing_burn` (0 = booster return ends before the landing burn).
   - Ensure `trajectory_input.csv` has the given column structure with t,h,date,lon,lat,v,d_m,active_phases,time_interval
   - For Black Carbon calculation, fuel names must match entries (BC) in `emission_indices.xlsx`.

2. **Simulation Details**:

   - The simulation assumes a multi-phase launch:
     - Phase 1: Both booster and main engine can be active when defined in LV_Database.
     - Phase 2: Only the main engine is active.
     - Phase 3-X: Further engines are active.
   - Boosters that burn longer than or as long as stage 1 are handled with own phase logic.
   - The trajectory stops at `height_ode_break` or when the last stage has burnt out.
   - Pressure, speed of sound, isentropic exponent and gas constant are taken from the local NRLMSIS gas mixture.

3. **NASA CEA Configuration**:
   - NASA CEA requires the program of the selected backend: `NASA_CEA/open/` (included for Windows x64, otherwise `python scripts/get_cea.py`) or FCEA2 in `NASA_CEA/`.
   - Special fuels can be defined in more detail in `config.py` under `special_fuels`.

4. **Booster Recovery**:
   - The recovery mode is read from the launch vehicle name (`RTLS`, `ADSL` or `SEA`).
   - The template `input_data/recovery/<family>_<launch_site>_<type>_telemetry.csv` is selected, `<family>` being a prefix of the launch vehicle name. Site codes sharing one template are set in `recovery_site_aliases`.
   - The template is rotated onto the launch azimuth and moved onto the launch date; the descent afterburning runs against the air behind the bow shock (`recovery_shock`), unpowered supersonic rows add the air NOx of the shock.
   - Results are written as `<scenario>_<type>_recovery`. Falcon Heavy side boosters use the Falcon-9 template twice.

   | Template | Vehicle family | Launch site | Type | Reference flight date |
   |---|---|---|---|---|
   | `Falcon-9_CC-LC40_ADSL_telemetry.csv` | Falcon-9 | CC-LC40 | ADSL | 2025-02-18 |
   | `Falcon-9_CC-LC40_RTLS_telemetry.csv` | Falcon-9 | CC-LC40 | RTLS | 2025-11-02 |
   | `Falcon-9_KSC-LC39A_ADSL_telemetry.csv` | Falcon-9 | KSC-LC39A | ADSL | 2025-01-08 |
   | `Falcon-9_KSC-LC39A_RTLS_telemetry.csv` | Falcon-9 | KSC-LC39A | RTLS | 2025-08-22 |
   | `Falcon-9_VSFBS-SLC4E_ADSL_telemetry.csv` | Falcon-9 | VSFBS-SLC4E | ADSL | 2025-02-23 |
   | `Falcon-9_VSFBS-SLC4E_RTLS_telemetry.csv` | Falcon-9 | VSFBS-SLC4E | RTLS | 2025-09-22 |
   | `Falcon-9 v1.2 (Block5) Inmarsat_CC-LC40_ADSL_telemetry.csv` | Falcon-9 (Inmarsat 6 F2 use case) | CC-LC40 | ADSL | 2023-02-18 |
   | `Starship V1_STB-OLP1_SEA_telemetry.csv` | Starship (all splashdowns) | STB-OLP1 | SEA | 2024-06-06 |
   | `Starship V2_STB-OLP1_RTLS_telemetry.csv` | Starship V2 | STB-OLP1 | RTLS | 2025-03-06 |
   | `Starship_STB-OLP1_RTLS_telemetry.csv` | Starship | STB-OLP1 | RTLS | 2026-09-28 |

   Source of the telemetry: Extracted from public SpaceX webcast telemetry.

---

## **Use Cases**

The use cases are the scenarios of the default `scenarios.xlsx` (prefix `UC`), their vehicles are in `LV_Database.xlsx` (Falcon-9 entries with the dissertation values, e.g. `A_e_A_R = 0.5` and `UP`). To run a single use case set `all_scenarios = False` and `user_defined_scenarios` in `config.py`; variants are selected by config switches only. The dissertation use cases were calculated with `height_ode_break = 100e3` (default here: 120 km); set this value to reproduce them.

| Use case | Scenarios | Config switches |
|---|---|---|
| UC1 Ariane 6 CSO-3 | `UC1_2025-044_CSO-3_Ariane62` | `use_cantera = False`; variant per engine: `use_cantera = True`, `afterburning_temperature_per_engine = True`. Uses the public `Ariane 62` entry, so results differ from the dissertation. |
| UC2 Inmarsat 6 F2 (ADSL) | `UC2_2023-022_Inmarsat_6_F2_ADSL` | `calculate_recovery = True`; variant without bow shock: `recovery_shock = False` |
| UC3 Inmarsat 6 F2 recovery variants | `UC3_2023-022_Inmarsat_6_F2_RTLS`, `UC3_2023-022_Inmarsat_6_F2_Expended` | `use_cantera = False`, `calculate_recovery = True`; vary `x_ab` (e.g. 1.1 to 16) |
| UC4 Starlink 5492 recovery variants | `UC4_2023-013_Starlink5492_Expended`, `_ADSL`, `_RTLS` | `use_cantera = False`, `calculate_recovery = True`; external trajectory: `use_external_trajectory_data = True` with `trajectory_2023-013_Starlink5492_input.csv` |
| UC5 Starship flight 8 | `UC5_2025-F03_Starship_FT-8_RTLS` | `calculate_recovery = True` |

---

## **Acknowledgments**

- The trajectory calculation code is partly based on Nick Elvin Zeiger's Bachelor thesis:  
  _"Analysis of the environmental impact of rocket engine emissions as a function of trajectory"_  
  University of Stuttgart.

- The authors would like to gratefully acknowledge funding by the German Space Agency DLR, funding reference 50RL2180 from the Federal Ministry for Economic Affairs and Climate Action of Germany based on a decision of the German Bundestag.

---

## **Contact**
- If you have questions, remarks or wishes please contact us under jan-steffen.fischer[at]ecodeltav.com
- For licensing outside the GNU Affero General Public License v3.0 (e.g. use in closed-source or commercial software), please contact the same address.

---

## Authors

- **Jan-Steffen Fischer** - [lcasts](https://github.com/lcasts)
- **Sebastian Winterhoff** - [SWinterhoff](https://github.com/SWinterhoff)
- **Stefanos Fasoulas**
