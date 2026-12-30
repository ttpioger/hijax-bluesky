"""Fixed values. They are copies of the BlueSky values (``bluesky/tools/aero.py``).

The A320 values are those that BlueSky 1.1.1 with OpenAP 2.5.0 gives at 350 m.
The golden file ``tests/golden/primitives.npz`` holds the same values.

Origin and license: the A320 performance values are those of OpenAP 2.5.0
(GNU LGPL v3). The other values come from BlueSky 1.1.1 (MIT License,
Copyright (c) 2025 TU Delft, see ``LICENSE.MIT``).
"""

# units
KTS = 0.514444        # m/s of 1 knot (BlueSky value)
NM = 1852.0           # m of 1 nautical mile
NM2KM = 1.852
FT = 0.3048           # m of 1 foot
FPM = FT / 60.0       # m/s of 1 foot per minute
MPS2KT = 1.94384      # the factor of the competition action code (core/actions.py)

# atmosphere
G0 = 9.80665          # m/s2
R_AIR = 287.05287     # J/(kg K)
P0 = 101325.0         # Pa
RHO0 = 1.225          # kg/m3
T0 = 288.15           # K
T_STRAT = 216.65      # K
GAMMA = 1.40
R_EARTH = 6371000.0   # m

# speed below which BlueSky reads a selected speed as a Mach number
CASMACH_THRESHOLD = 2.0

# competition environment
ALTITUDE = 350.0      # m, constant
SIM_DT = 1.0          # s

# A320 at 350 m (flight phase "unknown": en-route limits)
A320_VMIN_CAS = 67.0  # m/s
A320_VMAX_CAS = 163.0 # m/s
A320_MMO = 0.8        # maximum Mach number

# A320 performance values of OpenAP 2.5.0 (golden file ``onestep.npz``, keys ``perf_*``)
A320_MASS = 60300.0        # kg
A320_SREF = 124.0          # m2, wing area
A320_ENGNUM = 2.0          # number of engines
A320_ENGTHRMAX = 117900.0  # N, maximum static thrust of one engine
A320_CD0_CLEAN = 0.018     # drag polar, clean configuration
A320_K_CLEAN = 0.039
A320_FF_COEFF_A = 0.15385586998701775   # fuel flow polynomial, kg/s per engine
A320_FF_COEFF_B = 0.9896368405316043
A320_FF_COEFF_C = 0.016677711181086494

# A320 on the ground (flight phase GD: altitude of 75 ft or less; golden file
# ``primitives2.npz``, keys ``perf_*``)
GROUND_ALTITUDE_MAX = 75.0 * FT       # m, included
A320_ENGBPR = 5.9                     # bypass ratio of the engine
A320_VMAXIC = 89.0                    # m/s CAS, maximum speed on the ground (that of the initial climb)
A320_CD0_TO = 0.018932161954476924    # drag polar, take-off configuration
A320_K_TO = 0.037164510631143066
A320_DELTA_CD_GEAR = 0.017            # drag coefficient of the landing gear
AXMAX_GROUND = 2.0                    # m/s2, maximum acceleration on the ground

# kinematics (``bluesky/traffic/traffic.py``, ``autopilot.py``)
BANK_DEFAULT_DEG = 25.0    # bank angle of a turn
TAS_EPS = 0.01             # m/s, lower limit of the speed in the turn rate
AXMAX_MIN = 0.5            # m/s2, lower limit of the maximum acceleration

# vertical motion of the A320 (golden file ``primitives2.npz``, keys ``perf_*``)
A320_VMINAP_CAS = 67.0                # m/s CAS, approach
A320_VMAXAP_CAS = 77.0
A320_CD0_LD = 0.023749550672667687    # drag polar, landing configuration
A320_K_LD = 0.0344613704952352
A320_VMINTO = 74.5                    # m/s, TAS below which an aircraft on the ground does not climb
A320_VSMAX = 16.04                    # m/s, maximum climb rate
A320_HMAX = 11060.0                   # m, ceiling

# vertical motion of all types (``autopilot.py``, ``traffic.py``)
VS_DEFAULT = 1500.0 * FPM  # m/s, vertical speed of the autopilot when no speed is selected
SELVS_MIN = 0.1            # m/s, a smaller selected vertical speed counts as "not selected"
VS_CHANGE = 300.0 * FPM    # threshold [m/s] and size [m/s2] of a change of the vertical speed
CAPTURE_FACTOR = 1.05      # margin of the altitude capture
SELALT_HORIZON = 3600.0    # s, target altitude of a vertical speed action (``core/actions.py``)

# competition action code (``core/actions.py`` of the reference repo)
D_HEADING = 45.0           # deg, heading change for action 1
D_SPEED = 20.0 / 3.0       # speed change for action 1
