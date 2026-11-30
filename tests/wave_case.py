import numpy as np
from prism.analytic import sphere_spectrum
from prism.simulate import scan_poses
from prism.waveform_model import Constraints, Scene, entry_from_spectrum
from .fd_case import INVERSE, PAIR, POS

ZETA = np.logspace(2.5, 6.5, 13)
MATERIALS = {"copper": 58e6, "aluminium": 35e6, "brass": 15e6}


def library(radius=.007):
    w = np.geomspace(1e2, 1e7, 80)
    return tuple(entry_from_spectrum(m, m, w, sphere_spectrum(w, radius, s)[:, None, None]*np.eye(3), ZETA)
                 for m, s in MATERIALS.items())


def scene(**kw):
    kw.setdefault("constraints", Constraints(max_drive_v=1.))
    kw.setdefault("poses", scan_poses(12))
    return Scene(INVERSE, PAIR, position_m=POS, zeta=ZETA, library=library(), **kw)
