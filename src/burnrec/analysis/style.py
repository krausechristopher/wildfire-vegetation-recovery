"""
src/burnrec/analysis/style.py
Shared publication style + colourblind-safe (Okabe-Ito) palette.
Import this in every figure/map module; it sets matplotlib defaults on import.
    from burnrec.analysis.style import CB, SEED, RESP, FIRE, PRIMARY, REF, ACCENT, DIVERGE
"""
import matplotlib as mpl
from cycler import cycler

# Okabe-Ito colourblind-safe palette
CB = {
    "blue":   "#0072B2",
    "orange": "#E69F00",
    "green":  "#009E73",
    "vermil": "#D55E00",   # red-orange; distinguishable from green
    "purple": "#CC79A7",
    "sky":    "#56B4E9",
    "yellow": "#F0E442",
    "grey":   "#999999",
}

# semantic roles (reference these, not raw hexes)
SEED    = CB["orange"]   # seeder (pine)      -- was red  #C44E52 / #B2182B
RESP    = CB["blue"]     # resprouter (oak)   -- was green #55A868 / #1B7837
FIRE    = CB["vermil"]   # fire perimeters
PRIMARY = CB["blue"]     # single-series bars / scatter
REF     = CB["grey"]     # reference lines (1:1, zero)
ACCENT  = CB["purple"]   # interactions
DIVERGE = "RdBu_r"       # residual maps (red/blue diverging is CB-safe)

_STYLE = {
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#555555",
    "axes.linewidth": 0.8,
    "axes.prop_cycle": cycler(color=[CB["blue"], CB["orange"], CB["green"],
                                     CB["vermil"], CB["purple"], CB["sky"]]),
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
}


def apply_style():
    mpl.rcParams.update(_STYLE)


apply_style()   # apply on import