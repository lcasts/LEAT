"""German texts of the LEAT GUI (gui.py). Key: English text as written in gui.py; value: German text with the
same {placeholders}. Texts missing here are shown in English."""

DE = {
    # Sidebar and pages
    "Window": "Fenster",
    "Input": "Eingabe",
    "Results": "Ergebnisse",
    "LEAT V1.2.0, GUI beta test. Runs are stored in output_data/gui/.":
        "LEAT V1.2.0, GUI-Betatest. Die Läufe liegen in output_data/gui/.",
    "Dark mode: menu ⋮ (top right) → Settings → theme, or start with --theme.base dark. The plots follow the theme from the next input on; the PDF export always uses the print style.":
        "Dunkles Design: Menü ⋮ (oben rechts) → Settings → Theme oder Start mit --theme.base dark. Die Diagramme "
        "folgen dem Design ab der nächsten Eingabe; der PDF-Export nutzt immer den Druckstil.",
    "PDF (160 mm, dissertation format)": "PDF (160 mm, Format der Dissertation)",
    "Beta test: the GUI is new in LEAT V1.2.0 and still in testing. The results come from the same LEAT code as python main.py; please check important results against a main.py run.":
        "Betatest: Die GUI ist neu in LEAT V1.2.0 und noch in der Erprobung. Die Ergebnisse stammen aus demselben "
        "LEAT-Code wie python main.py; wichtige Ergebnisse bitte mit einem main.py-Lauf prüfen.",
    "LEAT: Launch Emission Assessment Tool": "LEAT: Launch Emission Assessment Tool",
    "Enter the launch, choose the trajectory and emission settings and start the run. Values not shown here keep their value from input_data/config.py.":
        "Start eingeben, Trajektorien- und Emissionseinstellungen wählen und den Lauf starten. Nicht angezeigte Werte "
        "behalten ihren Wert aus input_data/config.py.",
    "1 Scenario": "1 Szenario",
    "2 Trajectory": "2 Trajektorie",
    "3 Emissions": "3 Emissionen",
    "4 Booster return": "4 Boosterrückkehr",
    "5 Run": "5 Start",

    # Loaded settings
    "Load the settings of an earlier run": "Einstellungen eines früheren Laufs laden",
    "No GUI runs yet.": "Noch keine GUI-Läufe.",
    "GUI run": "GUI-Lauf",
    "Load": "Laden",
    "Clear loaded settings": "Geladene Einstellungen verwerfen",
    "Takes the scenario, the trajectory, emission and booster return settings, the x_ab values, the parameter study and an own trajectory or template of the run. The new run gets a new folder.":
        "Übernimmt das Szenario, die Trajektorien-, Emissions- und Boosterrückkehr-Einstellungen, die x_ab-Werte, die "
        "Parameterstudie sowie eine eigene Trajektorie oder Vorlage des Laufs. Der neue Lauf erhält einen neuen Ordner.",
    "Settings loaded from {name}; change them as needed.": "Einstellungen aus {name} geladen; nach Bedarf ändern.",

    # Scenario
    "Scenario file (template)": "Szenariodatei (Vorlage)",
    "Launch vehicle database": "Trägerraketen-Datenbank",
    "Template scenario": "Vorlageszenario",
    "loaded run": "geladener Lauf",
    "Launch": "Start",
    "Scenario name": "Szenarioname",
    "Launch vehicle": "Trägerrakete",
    "Launch site": "Startplatz",
    "Launch date (UTC)": "Startzeitpunkt (UTC)",
    "Azimuth / °": "Azimut / °",
    "Payload mass / kg": "Nutzlastmasse / kg",
    "Gravity turn and throttling": "Gravity Turn und Schubdrosselung",
    "Gravity turn start / m": "Beginn Gravity Turn / m",
    "Gravity turn end / m": "Ende Gravity Turn / m",
    "Gravity turn angle / °": "Winkel Gravity Turn / °",
    "Engine start-up time / s": "Anlaufzeit Triebwerk / s",
    "Throttling start / s": "Beginn Drosselung / s",
    "Throttling end / s": "Ende Drosselung / s",
    "Throttled thrust / –": "Gedrosselter Schub / –",
    "Fraction of the nominal thrust between throttling start and end":
        "Anteil des Nennschubs zwischen Beginn und Ende der Drosselung",
    "Optional: shortened flight and booster return": "Optional: verkürzter Flug und Boosterrückkehr",
    "Ascent stops at / km": "Aufstieg endet bei / km",
    "Booster return stops at / s": "Boosterrückkehr endet bei / s",
    "Landing burn (1 = yes, 0 = no)": "Landezündung (1 = ja, 0 = nein)",
    " (empty = nominal)": " (leer = nominal)",
    "Number expected": "Zahl erwartet",

    # Trajectory
    "Trajectory": "Trajektorie",
    "Calculate with LEAT": "Mit LEAT berechnen",
    "Own trajectory (CSV)": "Eigene Trajektorie (CSV)",
    "Max. simulation time / s": "Max. Simulationszeit / s",
    "Solver": "Löser",
    "Max. step / s": "Max. Schrittweite / s",
    "Stop at altitude": "Bei Höhe stoppen",
    "Absolute tolerance": "Absolute Toleranz",
    "Relative tolerance": "Relative Toleranz",
    "Stop altitude / km": "Stopphöhe / km",
    "**Data compression** (fewer rows for the emission calculation)":
        "**Datenkompression** (weniger Zeilen für die Emissionsberechnung)",
    "Compress": "Komprimieren",
    "Interval by": "Intervall nach",
    "height": "Höhe",
    "time": "Zeit",
    "Interval / km or s": "Intervall / km oder s",
    "Atmosphere": "Atmosphäre",
    "averages": "Mittelwerte",
    "latest": "letzter Wert",
    "CSV with one row per time step. Required columns: `t` [s], `h` [km], `lon` [deg], `lat` [deg], `v` [m/s] and `d_m` [kg] (propellant burnt since the previous row). Optional: `date`; without it the launch date of the scenario plus `t` is used. The active stages per row (`active_phases`, `time_interval`) are taken from the launch vehicle of the scenario unless the file contains them. LEAT trajectory files (`trajectory_*_input.csv`) can be used directly.":
        "CSV mit einer Zeile je Zeitschritt. Pflichtspalten: `t` [s], `h` [km], `lon` [°], `lat` [°], `v` [m/s] und "
        "`d_m` [kg] (seit der vorigen Zeile verbrannter Treibstoff). Optional: `date`; ohne diese Spalte gilt der "
        "Startzeitpunkt des Szenarios plus `t`. Die aktiven Stufen je Zeile (`active_phases`, `time_interval`) werden "
        "aus der Trägerrakete des Szenarios bestimmt, falls die Datei sie nicht enthält. LEAT-Trajektoriendateien "
        "(`trajectory_*_input.csv`) können direkt verwendet werden.",
    "Trajectory file": "Trajektoriendatei",
    "Use the example input_data/trajectory_2023-013_Starlink5492_input.csv":
        "Beispiel input_data/trajectory_2023-013_Starlink5492_input.csv verwenden",
    "Use the trajectory of the loaded run": "Trajektorie des geladenen Laufs verwenden",
    "No d_m column: use the nominal mass flow of the active stages (no throttling, so too high for throttled flights; Starlink example: +9 %)":
        "Keine d_m-Spalte: Nennmassenstrom der aktiven Stufen verwenden (ohne Drosselung, daher bei gedrosselten Flügen "
        "zu hoch; Starlink-Beispiel: +9 %)",
    "Missing columns: {cols}": "Fehlende Spalten: {cols}",

    # Emissions
    "Calculate emissions": "Emissionen berechnen",
    "Emission indices": "Emissionsindizes",
    "emission indices": "Emissionsindizes",
    "Use emission indices": "Emissionsindizes verwenden",
    "Method": "Methode",
    "Black carbon (James et al. 2021)": "Ruß (James et al. 2021)",
    "Use NASA CEA": "NASA CEA verwenden",
    "CEA program": "CEA-Programm",
    "open: NASA CEA v3.3.4 (included for Windows x64), fcea2: FCEA2.exe in NASA_CEA/":
        "open: NASA CEA v3.3.4 (für Windows x64 enthalten), fcea2: FCEA2.exe in NASA_CEA/",
    "Equilibrium": "Gleichgewicht",
    "Frozen": "Eingefroren",
    "Freezing point (frozen)": "Einfrierpunkt (eingefroren)",
    "1 = chamber, 2 = throat, 3 = exit": "1 = Brennkammer, 2 = Düsenhals, 3 = Düsenaustritt",
    "Use Cantera": "Cantera verwenden",
    "Skip engines Cantera cannot solve (solid propellants)":
        "Triebwerke überspringen, die Cantera nicht lösen kann (Festtreibstoffe)",
    "**Afterburning** (NASA CEA and Cantera)": "**Nachverbrennung** (NASA CEA und Cantera)",
    "Afterburning": "Nachverbrennung",
    "CEA problem": "CEA-Problem",
    "Uncertainty factor x_ab (one or more, comma separated)":
        "Unsicherheitsfaktor x_ab (ein oder mehrere, durch Komma getrennt)",
    "Several values, e.g. 1, 2, 4, 8: LEAT runs once per value; the results can be compared in the result window. x_ab only changes NASA CEA and Cantera with afterburning.":
        "Mehrere Werte, z. B. 1, 2, 4, 8: LEAT rechnet einmal je Wert; die Ergebnisse lassen sich im Ergebnisfenster "
        "vergleichen. x_ab wirkt nur auf NASA CEA und Cantera mit Nachverbrennung.",
    "Numbers separated by commas, e.g. 1, 2, 4": "Zahlen durch Komma getrennt, z. B. 1, 2, 4",
    "Air balance": "Luftbilanz",

    # Booster return
    "Booster return of RTLS, ADSL and SEA scenarios. The return leg is taken from a telemetry template (`input_data/recovery/`), turned onto the launch azimuth and moved onto the launch date.":
        "Boosterrückkehr von RTLS-, ADSL- und SEA-Szenarien. Der Rückflug stammt aus einer Telemetrievorlage "
        "(`input_data/recovery/`), wird auf den Startazimut gedreht und auf den Startzeitpunkt verschoben.",
    "Calculate booster return": "Boosterrückkehr berechnen",
    "Afterburning behind the bow shock": "Nachverbrennung hinter dem Bugstoß",
    "Min. post-shock temperature for air NOx / K": "Min. Temperatur hinter dem Stoß für Luft-NOx / K",
    "Shock state for afterburning": "Stoßzustand für die Nachverbrennung",
    "static": "statisch",
    "total": "total",
    "Template": "Vorlage",
    "Default template": "Standardvorlage",
    "Own template (CSV)": "Eigene Vorlage (CSV)",
    "Own template": "Eigene Vorlage",
    "'{v}' has no RTLS, ADSL or SEA in its name: no booster return is calculated for this launch vehicle.":
        "'{v}' enthält weder RTLS noch ADSL noch SEA im Namen: Für diese Trägerrakete wird keine Boosterrückkehr berechnet.",
    "No template for {v} / {s} / {r} in input_data/recovery/. Expected a file '<family>_{alias}_{r}_telemetry.csv' whose family is the start of the vehicle name, or upload an own template.":
        "Keine Vorlage für {v} / {s} / {r} in input_data/recovery/. Erwartet wird eine Datei "
        "'<Familie>_{alias}_{r}_telemetry.csv', deren Familie der Anfang des Raketennamens ist; alternativ eine eigene "
        "Vorlage hochladen.",
    "{r} return of **{v}** from **{s}**: `input_data/recovery/{f}`": "{r}-Rückkehr von **{v}** ab **{s}**: `input_data/recovery/{f}`",
    "Download this template as a starting point for an own one": "Diese Vorlage als Ausgangspunkt für eine eigene herunterladen",
    "CSV with one row per time step of the booster: `t` [s], `h` [km], `v` [m/s], `downrange_km` [km from the launch site along the launch azimuth] and `d_m` [kg propellant since the previous row]. Rows with `d_m` > 0 burn with the booster engine; `active_phases` and `time_interval` are added if missing. `lon`, `lat` and `date` are calculated from the launch site, the azimuth and the launch date. The template is used for this run only ({r} return); input_data/recovery/ is not changed.":
        "CSV mit einer Zeile je Zeitschritt des Boosters: `t` [s], `h` [km], `v` [m/s], `downrange_km` [km vom Startplatz "
        "entlang des Startazimuts] und `d_m` [kg Treibstoff seit der vorigen Zeile]. Zeilen mit `d_m` > 0 brennen mit dem "
        "Boostertriebwerk; `active_phases` und `time_interval` werden ergänzt, falls sie fehlen. `lon`, `lat` und `date` "
        "werden aus Startplatz, Azimut und Startzeitpunkt berechnet. Die Vorlage gilt nur für diesen Lauf ({r}-Rückkehr); "
        "input_data/recovery/ bleibt unverändert.",
    "Booster return template": "Vorlage der Boosterrückkehr",
    "Use the template of the loaded run": "Vorlage des geladenen Laufs verwenden",
    "Template not usable: {e}": "Vorlage nicht verwendbar: {e}",
    "Time / s": "Zeit / s",
    "Downrange / km": "Bodenstrecke / km",
    "Booster": "Booster",
    "Burning (d_m > 0)": "Brennend (d_m > 0)",
    "{title}: {n} rows, t = {t0:.0f} to {t1:.0f} s, max. altitude {h:.0f} km, downrange {x:.0f} km, propellant {m:,.1f} t (one booster).":
        "{title}: {n} Zeilen, t = {t0:.0f} bis {t1:.0f} s, max. Höhe {h:.0f} km, Bodenstrecke {x:.0f} km, "
        "Treibstoff {m:,.1f} t (ein Booster).",

    # Parameter study
    "Parameter study (optional)": "Parameterstudie (optional)",
    "LEAT runs once per value (and per x_ab value). The runs are stored in subfolders of one run folder and can be compared in the result window.":
        "LEAT rechnet einmal je Wert (und je x_ab-Wert). Die Läufe liegen in Unterordnern eines Laufordners und lassen "
        "sich im Ergebnisfenster vergleichen.",
    "Parameter": "Parameter",
    "none": "keine",
    "Values (comma separated)": "Werte (durch Komma getrennt)",
    "Payload mass": "Nutzlastmasse",
    "Azimuth": "Azimut",
    "Gravity turn angle": "Winkel Gravity Turn",
    "Gravity turn start": "Beginn Gravity Turn",
    "Gravity turn end": "Ende Gravity Turn",
    "Throttling start": "Beginn Drosselung",
    "Throttling end": "Ende Drosselung",
    "Throttled thrust": "Gedrosselter Schub",
    "Min. post-shock temperature for air NOx": "Min. Temperatur hinter dem Stoß für Luft-NOx",
    "Freezing point: 1, 2 or 3": "Einfrierpunkt: 1, 2 oder 3",
    "Throttled thrust between 0 and 1": "Gedrosselter Schub zwischen 0 und 1",
    "Enter at least one value": "Mindestens einen Wert eingeben",

    # Run tab
    "Scenario": "Szenario",
    "own file": "eigene Datei",
    "calculated by LEAT": "von LEAT berechnet",
    "Emissions": "Emissionen",
    "; booster return": "; Boosterrückkehr",
    " with own template": " mit eigener Vorlage",
    "**Runs:** {n} ({labels}), compared in the result window": "**Läufe:** {n} ({labels}), Vergleich im Ergebnisfenster",
    "x_ab only changes NASA CEA and Cantera with afterburning; with the current settings the x_ab runs are equal.":
        "x_ab wirkt nur auf NASA CEA und Cantera mit Nachverbrennung; mit den aktuellen Einstellungen sind die x_ab-Läufe gleich.",
    "Check of the inputs": "Prüfung der Eingaben",
    "Launch date readable": "Startzeitpunkt lesbar",
    "Launch date not readable: '{d}' (format 2025-01-31T12:00:00)": "Startzeitpunkt nicht lesbar: '{d}' (Format 2025-01-31T12:00:00)",
    "Gravity turn ends below its start altitude": "Gravity Turn endet unterhalb seiner Starthöhe",
    "Throttling ends before it starts": "Drosselung endet vor ihrem Beginn",
    "Engines missing in the Engine sheet of {f}: {e}": "Triebwerke fehlen im Blatt Engine von {f}: {e}",
    "Engines of {v} in the Engine sheet: {e}": "Triebwerke von {v} im Blatt Engine: {e}",
    "Calculate emissions is on, but no method is chosen": "Emissionsberechnung ist an, aber keine Methode gewählt",
    "No emission indices of method {m} for: {f}": "Keine Emissionsindizes der Methode {m} für: {f}",
    "No emission indices of method {m} for {f}: no fallback if NASA CEA fails, no black carbon":
        "Keine Emissionsindizes der Methode {m} für {f}: kein Ersatz, falls NASA CEA scheitert, kein Ruß",
    "Emission indices ({m}) for all fuels: {f}": "Emissionsindizes ({m}) für alle Treibstoffe: {f}",
    "NASA CEA program missing: {f} ({h})": "NASA-CEA-Programm fehlt: {f} ({h})",
    "install with python scripts/get_cea.py": "Installation mit python scripts/get_cea.py",
    "copy FCEA2.exe, thermo.lib and trans.lib into NASA_CEA/": "FCEA2.exe, thermo.lib und trans.lib nach NASA_CEA/ kopieren",
    "NASA CEA program found ({b})": "NASA-CEA-Programm gefunden ({b})",
    "NASA CEA without equilibrium and frozen: no CEA result": "NASA CEA ohne Gleichgewicht und eingefroren: kein CEA-Ergebnis",
    "Cantera is not installed (pip install cantera)": "Cantera ist nicht installiert (pip install cantera)",
    "Solid propellant ({f}): Cantera cannot solve it, so the Cantera result of the scenario is dropped. Switch on 'Skip engines Cantera cannot solve' to keep the other engines.":
        "Festtreibstoff ({f}): Cantera kann ihn nicht lösen, daher entfällt das Cantera-Ergebnis des Szenarios. "
        "'Triebwerke überspringen, die Cantera nicht lösen kann' einschalten, um die übrigen Triebwerke zu behalten.",
    "No booster return template: the booster return is not calculated": "Keine Vorlage für die Boosterrückkehr: sie wird nicht berechnet",
    "Own booster return template chosen but not uploaded: the default template is used":
        "Eigene Vorlage der Boosterrückkehr gewählt, aber nicht hochgeladen: Die Standardvorlage wird verwendet",
    "Booster return template: {s}": "Vorlage der Boosterrückkehr: {s}",
    "own": "eigene",
    "default": "Standard",
    "Own trajectory: max. altitude {h:,.0f}; h is expected in km": "Eigene Trajektorie: max. Höhe {h:,.0f}; h wird in km erwartet",
    "Own trajectory without d_m column: switch on the nominal mass flow or add d_m":
        "Eigene Trajektorie ohne d_m-Spalte: Nennmassenstrom einschalten oder d_m ergänzen",
    "Own trajectory: t is not increasing; the rows are sorted by t": "Eigene Trajektorie: t ist nicht steigend; die Zeilen werden nach t sortiert",
    "Parameter study: {e}": "Parameterstudie: {e}",
    "Estimated run time: about {d} (median of {n} earlier GUI runs with the same methods{x}).":
        "Geschätzte Laufzeit: etwa {d} (Median von {n} früheren GUI-Läufen mit denselben Methoden{x}).",
    ", times {k} runs": ", mal {k} Läufe",
    "Run time estimate: no earlier GUI run with the same methods yet.": "Laufzeitschätzung: noch kein früherer GUI-Lauf mit denselben Methoden.",
    "Run cancelled. The LEAT process was stopped; the folder {f} holds the results up to then.":
        "Lauf abgebrochen. Der LEAT-Prozess wurde beendet; der Ordner {f} enthält die Ergebnisse bis dahin.",
    "Run LEAT": "LEAT starten",
    "Fix the errors (✗) above to start the run.": "Zum Starten die Fehler (✗) oben beheben.",
    "Run folder: {f}": "Laufordner: {f}",
    "Cancel run": "Lauf abbrechen",
    "Cancelling stops the LEAT process and its NASA CEA calls within about a second. Changing an input during the run cancels it too; closing the browser tab does not.":
        "Der Abbruch beendet den LEAT-Prozess und seine NASA-CEA-Aufrufe innerhalb etwa einer Sekunde. Eine geänderte "
        "Eingabe während des Laufs bricht ihn ebenfalls ab, das Schließen des Browser-Tabs nicht.",
    "LEAT is running ...": "LEAT rechnet ...",
    "LEAT is running: {lab} ({i}/{n}{left}) ...": "LEAT rechnet: {lab} ({i}/{n}{left}) ...",
    "about {d} left": "noch etwa {d}",
    "LEAT finished ({d})": "LEAT fertig ({d})",
    "LEAT stopped (exit code {c}), see the log": "LEAT abgebrochen (Exitcode {c}), siehe Log",

    # Result page
    "LEAT results": "LEAT-Ergebnisse",
    "Or another LEAT output folder (with emissions/ and trajectory/)": "Oder ein anderer LEAT-Ausgabeordner (mit emissions/ und trajectory/)",
    "No results yet. Start a run on the input page.": "Noch keine Ergebnisse. Einen Lauf auf der Eingabeseite starten.",
    "Runs of this folder to show (several are drawn together in the profiles and the totals)":
        "Anzuzeigende Läufe dieses Ordners (mehrere werden in den Profilen und Summen gemeinsam dargestellt)",
    "Choose at least one run.": "Mindestens einen Lauf wählen.",
    "No emission files in this folder.": "Keine Emissionsdateien in diesem Ordner.",
    "Emission methods (several: compared by line style)": "Emissionsmethoden (mehrere: Vergleich über die Linienart)",
    "Choose at least one emission method.": "Mindestens eine Emissionsmethode wählen.",
    "Compare with other GUI runs (their first run and main scenario, same methods)":
        "Mit anderen GUI-Läufen vergleichen (deren erster Lauf und Hauptszenario, gleiche Methoden)",
    "Include booster return": "Boosterrückkehr einbeziehen",
    "run {t}": "Lauf {t}",
    "No result with the chosen methods in: {f}": "Kein Ergebnis mit den gewählten Methoden in: {f}",
    "No results for this choice.": "Keine Ergebnisse für diese Auswahl.",
    "NASA CEA equilibrium": "NASA CEA Gleichgewicht",
    "NASA CEA frozen": "NASA CEA eingefroren",
    "Cantera": "Cantera",
    "Key figures, 3D views and per-row data: {p}. Profiles, distributions and totals: all {n} shown results.":
        "Kennzahlen, 3D-Ansichten und Zeilendaten: {p}. Profile, Verteilungen und Summen: alle {n} angezeigten Ergebnisse.",
    "Booster return template: ": "Vorlage der Boosterrückkehr: ",
    "Propellant burnt": "Verbrannter Treibstoff",
    "Emissions (total_sum_species)": "Emissionen (total_sum_species)",
    "Max. altitude": "Max. Höhe",
    "Flight time in file": "Flugzeit in der Datei",
    "Trajectory (3D Earth)": "Trajektorie (3D-Erde)",
    "Emissions along the trajectory": "Emissionen entlang der Trajektorie",
    "Altitude, longitude and latitude distribution": "Höhen-, Längen- und Breitenverteilung",
    "Totals and data": "Summen und Daten",
    "Altitude exaggeration": "Höhenüberhöhung",
    "Zoom (1 = whole trajectory)": "Zoom (1 = ganze Trajektorie)",
    "Colour": "Farbe",
    "Altitude": "Höhe",
    "Velocity": "Geschwindigkeit",
    "Time": "Zeit",
    "Altitude / km": "Höhe / km",
    "Velocity / m s<sup>−1</sup>": "Geschwindigkeit / m s<sup>−1</sup>",
    "Velocity / m$\\,$s$^{-1}$": "Geschwindigkeit / m$\\,$s$^{-1}$",
    "Ascent": "Aufstieg",
    "Booster return": "Boosterrückkehr",
    "Launch site": "Startplatz",
    "Altitude drawn {x}x exaggerated. Drag to rotate, scroll to zoom. Coastlines: Natural Earth 1:110m.":
        "Höhe {x}-fach überhöht. Ziehen dreht, Scrollen zoomt. Küstenlinien: Natural Earth 1:110m.",
    "Species": "Spezies",
    "Logarithmic colour scale": "Logarithmische Farbskala",
    "{sp} emitted per km of flight path. Rows without propellant (coasting) stay empty. Total {sp}: {t:,.2f} t.":
        "{sp}-Ausstoß je km Flugweg. Zeilen ohne Treibstoff (Freiflug) bleiben leer. Gesamt {sp}: {t:,.2f} t.",
    "Species (up to 8)": "Spezies (bis zu 8)",
    "Altitude bin / km": "Höhenklasse / km",
    "Lon/lat bin / °": "Längen-/Breitenklasse / °",
    "Choose at least one species.": "Mindestens eine Spezies wählen.",
    "Logarithmic emission axis": "Logarithmische Emissionsachse",
    "Colour: species; line style: result ({styles}).": "Farbe: Spezies; Linienart: Ergebnis ({styles}).",
    "Emission per altitude / kg km<sup>−1</sup>": "Emission je Höhe / kg km<sup>−1</sup>",
    "Emission per altitude / kg$\\,$km$^{-1}$": "Emission je Höhe / kg$\\,$km$^{-1}$",
    "Cumulative emission below an altitude and share per atmospheric layer":
        "Kumulierte Emission unterhalb einer Höhe und Anteil je Atmosphärenschicht",
    "Emission below the altitude / t": "Emission unterhalb der Höhe / t",
    "Share of each species' emission per layer in %. Fixed approximate layer limits (12, 50, 85 km); the real tropopause height depends on latitude and season (about 8 to 18 km).":
        "Anteil der Emission jeder Spezies je Schicht in %. Feste, genäherte Schichtgrenzen (12, 50, 85 km); die "
        "tatsächliche Tropopausenhöhe hängt von Breite und Jahreszeit ab (etwa 8 bis 18 km).",
    "0–12 km (≈ troposphere)": "0–12 km (≈ Troposphäre)",
    "12–50 km (≈ stratosphere)": "12–50 km (≈ Stratosphäre)",
    "50–85 km (≈ mesosphere)": "50–85 km (≈ Mesosphäre)",
    "> 85 km (≈ thermosphere)": "> 85 km (≈ Thermosphäre)",
    "Longitude / °": "Länge / °",
    "Latitude / °": "Breite / °",
    "Emission per degree / kg °<sup>−1</sup>": "Emission je Grad / kg °<sup>−1</sup>",
    "Emission per degree / kg$\\,$deg$^{-1}$": "Emission je Grad / kg$\\,$Grad$^{-1}$",
    "**Ground track: {sp} per row** ({p})": "**Bodenspur: {sp} je Zeile** ({p})",
    "per row": "je Zeile",
    "Mass / t": "Masse / t",
    "Share of total_sum_species / %": "Anteil an total_sum_species / %",
    "**Totals of the shown results** (Δ: change against {f})": "**Summen der angezeigten Ergebnisse** (Δ: Änderung gegenüber {f})",
    "Download totals (CSV)": "Summen herunterladen (CSV)",
    "Download results (Excel)": "Ergebnisse herunterladen (Excel)",
    "Download run folder (ZIP)": "Laufordner herunterladen (ZIP)",
    "Excel: sheets Info, Totals, Layers, Altitude profile, Longitude distribution, Latitude distribution (all species, bins as in the distribution tab) and the data per row of the ascent and the booster return of each shown result. ZIP: the whole run folder with inputs, log and all output files.":
        "Excel: Blätter Info, Totals, Layers, Altitude profile, Longitude distribution, Latitude distribution (alle "
        "Spezies, Klassen wie im Verteilungsreiter) und die Zeilendaten von Aufstieg und Boosterrückkehr jedes "
        "angezeigten Ergebnisses. ZIP: der ganze Laufordner mit Eingaben, Log und allen Ausgabedateien.",
    "Emission data per row": "Emissionsdaten je Zeile",
    "File: {f}": "Datei: {f}",
    "; booster return: {f}": "; Boosterrückkehr: {f}",
}
