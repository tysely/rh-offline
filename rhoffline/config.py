"""Fixed product rules and paths.

Hole size, pitch band, gate floor and board sizes are fixed physical rules of the
tool, not tuning knobs. Tuning knobs for the reader and builder live in the modules
that use them. Input locations are environment-configurable (see below).
"""
import os
from pathlib import Path

# --- stones (SS10) -------------------------------------------------------------------------------------------
HOLE = 3.1                    # fixed hole diameter, mm
RADIUS = HOLE / 2
PITCH = 4.1                   # standard centre-to-centre spacing (bridge 1.0 mm)
GATE_FLOOR = 3.9              # inspection-gate floor (3.9 mm centre-to-centre)
FLOOR = 4.0                   # builder floor: keep a margin above the gate floor (bridge 0.9 mm, accepted)
PITCH_MAX = 4.3               # bridge 1.2 mm: still accepted without asking
PITCH_CONFIRM = 4.4           # bridge 1.3 mm: allowed, shown for confirmation
FILL_BAND = (4.1, 4.6)        # fill spacing band (owner 2026-11-01)
LINK = 4.7                    # two stones closer than this read as touching

# --- boards (usable area; the 12.5 mm safety margin is already inside) ----------------------------------------
BOARDS = {
    'small': (375.0, 275.0),
    'big': (575.0, 375.0),
}

# --- inputs ---------------------------------------------------------------------------------------------------
# RH_VECTOR_SVG: folder of exact-circle source SVGs (the catalogue). Default: ./vector_svg.
# RH_EXCLUDED_2IN1: optional TSV of excluded catalogue file names (first column). Designs whose
#   source path contains a 2in1 folder are always excluded, with or without this list.
# RH_PHYSINSPECT: physical-inspection tool folder. Default: the bundled copy in this package.
REPO = Path(__file__).resolve().parent.parent
VECTOR_SVG = Path(os.environ.get('RH_VECTOR_SVG', 'vector_svg'))
EXCLUDED_2IN1 = Path(os.environ.get('RH_EXCLUDED_2IN1', Path(__file__).resolve().parent / 'excluded_2in1.tsv'))
PHYSINSPECT = Path(os.environ.get('RH_PHYSINSPECT', Path(__file__).resolve().parent / 'physinspect'))


def workspace() -> Path:
    """Runtime state lives outside the package tree ($RHSTUDIO3_WORKSPACE or ~/.rhstudio3)."""
    root = Path(os.environ.get('RHSTUDIO3_WORKSPACE', Path.home() / '.rhstudio3')) / 'offline'
    root.mkdir(parents=True, exist_ok=True)
    return root
