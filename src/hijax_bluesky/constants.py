"""Fixed values. They are copies of the BlueSky values (``bluesky/tools/aero.py``).

The A320 values are those that BlueSky 1.1.1 with OpenAP 2.5.0 gives at 350 m.
The golden file ``tests/golden/primitives.npz`` holds the same values.
"""

# units
KTS = 0.514444        # m/s of 1 knot (BlueSky value)
NM = 1852.0           # m of 1 nautical mile
NM2KM = 1.852
FT = 0.3048           # m of 1 foot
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
