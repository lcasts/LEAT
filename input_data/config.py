### This file includes all configs to execute main.py properly

#region: #### General Config ####
#### Imports ####
#-------------------------------------
import os
import numpy as np

#### Choose which Scenarios to process ####
#-------------------------------------
all_scenarios = True       # When False only the user_defined_scenarios will be processed
user_defined_scenarios = ["UC2_2023-022_Inmarsat_6_F2_ADSL"]   # Based on the scenario name, GMD examples: "2023-013_Starlink5492_gt_1", "2025_Ariane_VA263_gt_1", "2025_Starship_IFT8_gt_1"
use_external_trajectory_data = False
file_name_ext_trajectory = 'input_data/trajectory_2023-013_Starlink5492_input.csv'
#endregion

#region: #### Trajectory Config ####
#### Simulation Parameters ####
#-------------------------------------
t_max = 720                 # Maximum simulation time [s]
t_span = (0, t_max)         # Time span of the simulation
numeric_method = 'RK45'     # Numerical calculation method to be used 
                            # Possible numeric solvers: 'RK45', 'RK23', 'DOP853', 'BDF'
max_step = 0.1              # Step size [s]
atol = 1                    # Absolute tolerance
rtol = 1                    # Relative tolerance
                            # Higher tolerances lead to faster computation but potentially less accurate results, while lower tolerances increase accuracy but may require more computation time.
use_ode_break = True        # Choose if you want to include an ODE Break Event based on height
height_ode_break = 120e3    # Maximum Simulation Height [m]

#### Constants and Variables ####
#-------------------------------------
R_0 = 6.378388e6            # Mean Earth Radius [m] (WGS84)
g_0 = 9.807                 # Mean Earth Gravity [m/s²]
R = 287.058                 # J/(kg·K)      Dry air, fallback only (the local NRLMSIS mixture is used instead)
kappa = 1.4                 # Ratio of specific heats (Cp/Cv) for dry air, fallback only

#### Initial Values (Trajectory ODE) ####
#-------------------------------------
v_0 = 0                     # Initial state: Speed without earth rotation
x_0 = 0                     # Initial state: Horizontal distance [m]
s_0 = 0                     # Initial state: Total distance [m]
gamma_0 = 90*np.pi/180      # Path angle relative to horizon initially at 90° (vertical start)

#### Data Compression ####
#-------------------------------------
compress_data = True                # For faster emission calculation time with NASA CEA
compress_method = "height"          # Choose between "time" or "height" as the compression interval
compress_interval = 0.5               # Choose interval steps in [s] or [km]
compress_atmosphere = "averages"    # Choose "averages" to average the atmosphere data of the interval or choose "latest" for just the value at the given time/height step
interval_tolerance = 1e-6           # Allow for floating-point precision issues
#endregion

#region: #### Emissions Config ####
#### General Emission Config ####
#-------------------------------------
# Choose if you want to include emission calculation to trajectory calculation
calculate_emissions = True

# Choose which emission calculation type to use
use_emission_indices = True
emission_index_method = "Barker2024_seco" #e.g. stoichiometric, LEAT, Barker2024_seco
use_nasa_cea = True
cea_backend = "open"                # NASA CEA program: "open" = open-source NASA CEA v3.3.4 (github.com/nasa/cea; Windows x64 included, other platforms: python scripts/get_cea.py), "fcea2" = FCEA2.exe
cea_backend = os.environ.get("LEAT_CEA_BACKEND", cea_backend)   # Optional override by environment variable
use_cantera = True

# Cantera cannot solve solid propellants; True skips such engines, False drops the Cantera result of the scenario
cantera_skip_failed_engines = False

# Choose if you want to include Black Carbon emission according to James et al. 2021 in the results
calculate_black_carbon = True

#### Recovery Config ####
#-------------------------------------
calculate_recovery = False          # Compute the booster return of RTLS, ADSL and SEA scenarios
recovery_shock = True               # Run the descent afterburning against the air behind the bow shock
recovery_nox_t_min = 800.0          # Minimum post-shock temperature for air NOx of unpowered rows [K]

# Bow shock calculation with NASA CEA
problem_hotgas_calculation = "shock"    # shock, or tp/hp at the post-shock state
shock_flags = "inc eq"                  # CEA shock options (inc/ref, eq/fr)
shock_state = "inc_eq"                  # Evaluated station: inc_eq, inc_fz, ref_eq, ref_fz
shock_ions = False                      # Include ionized species
shock_debug = False                     # CEA debug flag
shock_mach_min = 1.05                   # Minimum Mach number for the CEA shock problem
shock_input = "u1"                      # u1: free-stream velocity, mach1: Mach number
afterburning_state = "static"           # Shock state used for afterburning: static or total

# Launch site codes that share one recovery template
recovery_site_aliases = {"VS-SLC4E": "VSFBS-SLC4E", "VSFVS-SLC4E": "VSFBS-SLC4E", "SB-OLPA": "STB-OLP1"}

# Vehicle names without own database entry and the entry whose data they use
launch_vehicle_aliases = {}

# Optional scenario columns (empty = nominal flight):
#   h_break_km             ascent stops at this altitude [km]
#   t_recovery_end         booster return stops at this flight time [s]
#   recovery_landing_burn  0 = booster return ends before the landing burn

#### Emission Constants ####
#-------------------------------------
# Molar masses of the atm species in kg/mol
molar_masses = {
    'N2': 28.0134e-3,  # kg/mol
    'O2': 31.9988e-3,  # kg/mol
    'O': 16.00e-3,     # kg/mol
    'He': 4.002602e-3, # kg/mol
    'H': 1.00784e-3,   # kg/mol
    'Ar': 39.948e-3,   # kg/mol
    'N': 14.0067e-3,   # kg/mol
    #'aox': 16.00e-3,   # Anomalous oxygen, assume same as O
    'NO': 30.0061e-3   # kg/mol
}

# Avogadro's number
avogadro_number = 6.02214076e23  # molecules per mole

# Constants for the local NRLMSIS mixture
boltzmann_constant = 1.380649e-23       # J/K
universal_gas_constant = 8.314462618    # J/(mol*K)
monatomic_species = {"O", "He", "H", "Ar", "N"}     # Species with c_v = 3/2 R

# Threshold for species to be considered not zero in emissions calculations
threshold = 1e-10

#### NASA CEA Config ####
#-------------------------------------
trace = "1.e-10"                    # Limit for trace species in NASA CEA

# Rocket Problem (Both can be True -> runs twice)
rocket_equilibrium = True           # Use equilibrium in rocket problem
rocket_frozen = True                # Use frozen in rocket problem
frozen_nfz = 2                      # Point of freezing reactions 1 = Chamber, 2 = Nozzle, 3 = Exit

frozen_nfz_exception_fuels = ["HTPB", "PBAN"]   # Fuels with exception nfz value
frozen_nfz_exception = 3                        # Exception nfz value

# Afterburning
afterburning = True                 # Include afterburning in results
problem_afterburning = "hp"         # tp, hp & uv (choose only one)
x_ab = 4                            # Afterburning uncertainty factor
afterburning_temperature_per_engine = False     # Also write T_ab_booster and T_ab_stage
afterburning_balance = "gross"      # gross: clip consumed air species to zero, net: keep them negative

# Fuels with specific formula to use instead of data from thermo.lib
# When the fuel is specified here, this data will always be used instead of the thermo.lib data
special_fuels = {
    "HTPB": {
        "enthalpy": -19050.8338,  # Enthalpy in kJ/mol
        "chemical_formula": {
            "C": 656,  # Carbon
            "H": 978,  # Hydrogen
            "O": 13,   # Oxygen
            "N": 5     # Nitrogen
        }
    },
    "BTTN": {
        "enthalpy": -2175.70,  # Enthalpy in kJ/mol
        "chemical_formula": {
            "C": 4,  # Carbon
            "H": 7,  # Hydrogen
            "O": 9,   # Oxygen
            "N": 3     # Nitrogen
        }
    },
    "RDX": {
        "enthalpy": -5625,  # Enthalpy in kJ/mol
        "chemical_formula": {
            "C": 3,  # Carbon
            "H": 6,  # Hydrogen
            "O": 6,   # Oxygen
            "N": 6     # Nitrogen
        }
    },
    "CAB": {
        "enthalpy": -5625,  # Enthalpy in kJ/mol
        "chemical_formula": {
            "C": 6,  # Carbon
            "H": 12,  # Hydrogen
            "O": 4   # Oxygen
        }
    },
    "PBAN": {
        "enthalpy": -4118.79100,  # Enthalpy in kJ/mol
        "chemical_formula": {
            "C": 10,  # Carbon
            "H": 13,  # Hydrogen
            "O": 2,   # Oxygen
            "N": 1    # Nitrogen
        }
    },
    "OtherFuel": {                # Example Fuel
        "enthalpy": -12345.6789,  # Enthalpy in kJ/mol
        "chemical_formula": {
            "C": 300,  # Carbon
            "H": 400,  # Hydrogen
            "O": 50    # Oxygen
        }
    }
    # Add more fuels as needed
}
#endregion

#region: #### Folder Paths, Data Names & Co. ####
# Folders
input_data_folder_path = 'input_data/'
output_data_folder_path_trajectory = 'output_data/trajectory'
output_data_folder_path_nasa_cea = 'output_data/emissions'
output_data_folder_path_excel = 'output_data/data_raw/excel/'
output_data_folder_path_raw = 'output_data/data_raw/txt/'
nasa_cea_folder_path = r'NASA_CEA\\'                       # FCEA2.exe, thermo.lib and trans.lib (cea_backend = "fcea2")
cea_open_folder_path = os.path.join('NASA_CEA', 'open')    # cea(.exe), thermo.lib and trans.lib of the open-source NASA CEA (cea_backend = "open")

# Tags
output_data_trajectory_name = "TRAJ_"
output_data_emissions_name = "EMIS_"
output_data_raw_name = "RAW_"
output_data_compression_name = "COMP_"

# Filenames
nasa_cea_exe = 'FCEA2.exe'              # Only used with cea_backend = "fcea2"
file_name_emission_indices = 'emission_indices.xlsx'
sheet_name_emission_indices = 'Emission_Indices'

file_name_scenarios = 'scenarios.xlsx'                 # GMD paper case: 'scenarios_GMD_emission.xlsx'
file_name_scenarios = os.environ.get("LEAT_SCENARIO_FILE", file_name_scenarios)   # Optional override by environment variable
sheet_name_scenarios = 'scenarios'

file_name_launch_sites = 'launch_sites.xlsx'
sheet_name_launch_sites = 'launch_sites'

file_name_launch_vehicle = 'LV_Database.xlsx'          # GMD paper case: 'LV_Database_GMD.xlsx'
file_name_launch_vehicle = os.environ.get("LEAT_LV_DATABASE", file_name_launch_vehicle)   # Optional override by environment variable
sheet_name_launch_vehicle = 'LV_Database'
sheet_name_launch_vehicle_engines = 'Engine'

file_name_ct_species = 'cea_species.yaml'

#### Colors for Terminal Outputs ####
class colors:
    PURPLE = '\033[95m'
    CYAN = '\033[96m'
    DARKCYAN = '\033[36m'
    BLUE = '\033[94m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'
    END = '\033[0m'

#endregion