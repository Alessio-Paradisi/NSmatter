"""Labels shown in the plots and reports, in the notation of the paper.

Only what is displayed: the keys of the records ("v_st", "3b_c1", ...) do not change.
M (number of measurements) and Lambda (Slater matrix) are taken in the paper, so the
stellar mass and the tidal deformability are written out in words.
"""

DENSITY_UNIT = r"1/fm$^3$"
DENSITY = rf"$\rho$ ({DENSITY_UNIT})"
CENTRAL_DENSITY = f"central density ({DENSITY_UNIT})"
ENERGY = r"$E/N$ (MeV)"
PRESSURE = r"$P$ (MeV/fm$^3$)"
ENERGY_DENSITY = r"$\varepsilon$ (MeV/fm$^3$)"
SOUND_SPEED = r"$c_s^2$"
MASS = r"stellar mass ($M_\odot$)"
RADIUS = "radius (km)"
TIDAL = "tidal deformability"
TAU_INT = r"$\tau_{\mathrm{int}}$"

_SS, _TT = r"\sigma_i\cdot\sigma_j", r"\tau_i\cdot\tau_j"
SPIN_CORRELATION = rf"$\langle {_SS}\rangle(r)$"
ISOSPIN_CORRELATION = rf"$\langle {_TT}\rangle(r)$"

CHANNELS = {  # channel key -> its operator, as in the paper
    "c": "$1$", "t": f"${_TT}$", "s": f"${_SS}$", "st": rf"$({_SS})({_TT})$",
    "tn": "$S_{ij}$", "tnt": rf"$S_{{ij}}\,{_TT}$",
    "ls": r"$L\cdot S$", "lst": rf"$L\cdot S\,{_TT}$",
    "l2": "$L^2$", "l2s": rf"$L^2\,{_SS}$", "ls2": r"$(L\cdot S)^2$",
    "T": "$T_{ij}$", "sT": rf"${_SS}\,T_{{ij}}$", "tnT": r"$S_{ij}T_{ij}$", "lsT": r"$L\cdot S\,T_{ij}$",
    "tz": r"$\tau_i^z+\tau_j^z$",
    "3b_c1": "NV3 $c_1$", "3b_c3": "NV3 $c_3$", "3b_Delta": r"NV3 $\Delta$", "3b_D": "NV3 $c_D$", "3b_E": "NV3 $c_E$",
}


def rho(value):
    """Legend entry of a density."""
    return rf"$\rho = {value:g}$"
