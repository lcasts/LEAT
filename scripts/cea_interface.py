"""Interface to NASA CEA (V1.2.0).

Two backends, selected with cea_backend in config.py:
- "open":  open-source NASA CEA (https://github.com/nasa/cea, Apache-2.0), legacy
           command line program cea(.exe) of release v3.3.4 (default). Install it
           with ``python scripts/get_cea.py`` or point cea_open_folder_path to it.
- "fcea2": the former closed FCEA2.exe (CEA2, 2004) in nasa_cea_folder_path.

LEAT writes the same .inp files for both backends. For the open backend they are
adapted before the run (prepare_inp) and its .out file is read into the same
DataFrame as the FCEA2 .out/.plt files (read_out), so that the rest of LEAT does
not depend on the backend.
"""
import os
import re
import shutil
import subprocess

import pandas as pd

from input_data.config import *

CEA_OPEN_VERSION = "3.3.4"

# Species that CEA2 marks with '*' (thermodynamic fits up to 20000 K), taken from the
# thermo.inp of NASA CEA v3.3.4. The open backend adds the '*' so that species names in
# LEAT are the same for both backends.
STAR_SPECIES = frozenset("""
AL AL+ AL- ALO Ag Ag+ Ag- Ar Ar+ B B+ B- BO Ba Ba+ BaO BaO+ Be Be+ Be++ BeH+ BeO BeOH+
Br Br+ Br- C C+ C- C2 C2+ C3 C4 C5 CH CH+ CL CL+ CL- CN CN+ CO CO+ CO2 CO2+ Ca Ca+ CaO
CaO+ Cd Cd+ Co Co+ Co- Cr Cr+ Cr- CrO Cs Cs+ Cs- Cu Cu+ Cu- D D+ D- D2 DF F F+ F- Fe Fe+
Fe- Ga Ga+ Ge Ge+ Ge- H H+ H- H2 H2+ H2O+ H3O+ HBO+ HBS+ HCO+ HD HD+ HF He He+ Hg Hg+ I
I+ I- In In+ InertH InertH2 InertO InertO2 K K+ K- Kr Kr+ Li Li+ Li- Mg Mg+ MgCL+ MgF+
MgF2+ MgO MgOH+ Mn Mn+ Mo Mo+ Mo- MoO N N+ N- N2 N2+ N2- NH NH+ NO NO+ Na Na+ Na- NaOH+
Nb Nb+ Nb- NbO Ne Ne+ Ni Ni+ Ni- O O+ O- O2 O2+ OH OH+ P P+ P- PF+ PF- Pb Pb+ Pb- Rb Rb+
Rb- Rn Rn+ S S+ S- SCL2+ SF+ SF2+ SF2- SF3+ SF4+ SF4- SF5+ SF6- Sc Sc+ Sc- ScO ScO+ Si
Si+ Si- Sn Sn+ Sn- Sr Sr+ SrBr SrCL SrCL+ SrF SrF+ SrI SrO SrO+ Ta Ta+ Ta- TaO Ti Ti+
Ti- TiO TiO+ U UF UF+ UF- UF2 UF2+ UF2- UF3 UF3+ UF3- UF4 UF4+ UF4- UF5 UF5+ UF5- UF6
UF6- UO UO+ UO2 UO2+ UO2- UO3 UO3- V V+ V- VO W W+ W- WO Xe Xe+ Zn Zn+ Zr Zr+ Zr- ZrO
ZrO+ e-
""".split())

# Atomic weights [g/mol] for the air species of the shock problem
ATOMIC_WEIGHTS = {"H": 1.00794, "He": 4.002602, "C": 12.0107, "N": 14.0067, "O": 15.9994, "Ar": 39.948}

# Rows that LEAT takes from the FCEA2 .plt file ("plot p t mach H rho s")
STATE_ROWS = ["p", "t", "mach", "H", "rho", "s"]


#region: Backend selection and installation
def backend():
    name = str(globals().get("cea_backend", "open")).lower()
    if name not in ("open", "fcea2"):
        raise ValueError(f"Unknown cea_backend {name!r} in config.py, use 'open' or 'fcea2'.")
    return name


def open_folder():
    return globals().get("cea_open_folder_path", os.path.join("NASA_CEA", "open"))


def open_executable():
    return os.path.join(open_folder(), "cea.exe" if os.name == "nt" else "cea")


def data_folder():
    """Folder with the thermo.lib and trans.lib of the selected backend."""
    return open_folder() if backend() == "open" else nasa_cea_folder_path


def executable():
    return open_executable() if backend() == "open" else os.path.join(nasa_cea_folder_path, nasa_cea_exe)


def check_installation():
    """Raise a clear error if the CEA program of the selected backend is missing."""
    missing = [path for path in (executable(),
                                 os.path.join(data_folder(), "thermo.lib"),
                                 os.path.join(data_folder(), "trans.lib"))
               if not os.path.isfile(path)]
    if not missing:
        return
    if backend() == "open":
        raise FileNotFoundError(
            f"Open-source NASA CEA v{CEA_OPEN_VERSION} not found ({', '.join(missing)}). "
            f"Install it with 'python scripts/get_cea.py' (downloads cea, thermo.lib and trans.lib "
            f"from https://github.com/nasa/cea/releases/tag/v{CEA_OPEN_VERSION} into {open_folder()}), "
            f"or set cea_backend = 'fcea2' in config.py to use FCEA2.exe.")
    raise FileNotFoundError(
        f"FCEA2 not found ({', '.join(missing)}). Put FCEA2.exe, thermo.lib and trans.lib into "
        f"{nasa_cea_folder_path} or set cea_backend = 'open' in config.py.")


def copy_libraries():
    """Copy thermo.lib and trans.lib of the selected backend into the working directory."""
    for file in ("thermo.lib", "trans.lib"):
        try:
            shutil.copy(os.path.join(data_folder(), file), ".")
        except FileNotFoundError:
            pass
#endregion


#region: Running CEA
def molar_mass(species):
    """Molar mass [g/mol] from the formula of a simple gas species (e.g. N2, O, NO)."""
    name = str(species).lstrip("*")
    parts = re.findall(r"([A-Z][a-z]?)(\d*)", name)
    if not parts or "".join(e + n for e, n in parts) != name:
        raise ValueError(f"No molar mass for species {species!r}")
    return sum(ATOMIC_WEIGHTS[element] * (int(count) if count else 1) for element, count in parts)


def shock_reactants_as_mole_fractions(text):
    """CEA v3.3.4 fails for shock problems with reactants in wt (and its result depends on the
    scale of the moles), so the reactants are passed as mole fractions that sum to 1."""
    pattern = re.compile(r"^(\s*name=)(\S+)(\s+)wt=(\S+)(.*)$", re.MULTILINE)
    reactants = [(m.group(2), float(m.group(4))) for m in pattern.finditer(text)]
    moles = {name: wt / molar_mass(name) for name, wt in reactants}
    total = sum(moles.values())
    if total <= 0:
        return text
    return pattern.sub(lambda m: f"{m.group(1)}{m.group(2)}{m.group(3)}moles={moles[m.group(2)] / total!r}{m.group(5)}", text)


def prepare_inp(filename):
    """Adapt the LEAT .inp file to the open-source CEA."""
    with open(filename + ".inp") as file:
        text = file.read()
    text = text.replace("p,(bar)=", "p,bar=")                         # '(bar)' is no valid unit in v3
    text = re.sub(r"\b(name|fuel|oxid)=\*", r"\1=", text)              # v3 species names have no '*'
    text = re.sub(r"^(\s*siunits massf)(?! long)", r"\1 long", text, flags=re.MULTILINE)  # full precision
    if "case=shock" in text:
        text = shock_reactants_as_mole_fractions(text)
    with open(filename + ".inp", "w") as file:
        file.write(text)


def run_cea(filename):
    """Run CEA for filename.inp; returns (returncode, error message)."""
    if backend() == "fcea2":
        process = subprocess.Popen(
            [executable()],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,  # Suppresses standard output
            stderr=subprocess.PIPE      # Catch error output
        )
        process.stdin.write(f"{filename}\n".encode())
        process.stdin.close()
        process.wait()  # Wait until process is finished
        return process.returncode, process.stderr.read().decode()

    prepare_inp(filename)
    process = subprocess.run([executable(), filename], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    message = process.stdout.decode(errors="replace").strip()
    if process.returncode != 0:
        return process.returncode, message
    if not os.path.isfile(filename + ".out"):
        return 1, f"No {filename}.out written. {message}"
    with open(filename + ".out") as file:
        text = file.read()
    # v3 can end without error code but with NaN results (e.g. a failed shock solution)
    if re.search(r"\bNaN\b", text):
        return 1, f"NaN in {filename}.out. {message}"
    return 0, message
#endregion


#region: Reading the open-source CEA .out file
def cea_value(token):
    token = token.strip()
    if "*" in token:
        return 1.0      # overflow field, as in the FCEA2 reader
    return float(token)


def species_name(name):
    """Species name as written by FCEA2 (with '*' for the 20000 K fits)."""
    return "*" + name if name in STAR_SPECIES else name


def state_value(lines, label):
    """Values of the state row that starts with label (e.g. 'P, bar')."""
    for line in lines:
        if line.strip().startswith(label):
            values = line.strip()[len(label):].split()
            return [cea_value(v) for v in values]
    return None


def mass_fractions(lines):
    """Species mass fractions between 'MASS FRACTIONS' and 'PRODUCTS WHICH WERE CONSIDERED'."""
    start = next(i for i, line in enumerate(lines) if line.strip() == "MASS FRACTIONS")
    data = {}
    for line in lines[start + 1:]:
        stripped = line.strip()
        if stripped.startswith("PRODUCTS WHICH"):
            break
        if not stripped:
            continue
        tokens = stripped.split()
        data[species_name(tokens[0])] = [cea_value(v) for v in tokens[1:]]
    return data


def read_out(problem, filename, rocket_case=None):
    """Read the .out file of the open-source CEA into the DataFrame of readCEA (FCEA2):
    rows p, t, mach, H, rho, s (as in the FCEA2 .plt file) followed by the species."""
    with open(filename + ".out") as file:
        lines = file.read().splitlines()

    rocket = problem in ("rocket", "rocket_oc")
    columns = ["chamber", "throat", "exit"] if rocket else ["exit"]
    n = len(columns)

    species = mass_fractions(lines)
    p = state_value(lines, "P, bar")
    t = state_value(lines, "T, K")
    rho = state_value(lines, "Density, kg/m^3")
    s = state_value(lines, "S, kJ/kg-K") or state_value(lines, "S, kJ/(kg-K)")
    mach = state_value(lines, "Mach") or [0.0] * n
    if any(v is None or len(v) != n for v in (p, t, rho, s, mach)):
        raise ValueError(f"Unexpected number of points in {filename}.out, expected {n}.")

    frozen = rocket and rocket_case == "frozen"
    # FCEA2 writes 'plot H' as the mass fraction of species H, and mach and H as 0 for frozen rockets
    if frozen:
        mach_row, h_row = [0.0] * n, [0.0] * n
    else:
        mach_row = mach
        h_values = species.get("*H", [0.0] * n)
        h_row = h_values if len(h_values) == n else [0.0] * n

    state = pd.DataFrame([p, t, mach_row, h_row, rho, s], index=STATE_ROWS, columns=columns)

    if frozen:
        # The frozen composition is given for the exit only, as in the FCEA2 reader
        species_df = pd.DataFrame({"exit": {k: v[-1] for k, v in species.items()}})
    else:
        species_df = pd.DataFrame.from_dict(species, orient="index", columns=columns)
    species_df.index.name = None

    return pd.concat([state, species_df])
#endregion
