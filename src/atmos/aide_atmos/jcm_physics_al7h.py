"""JCMPhysicsP20bt + the AL7h T_eq correction (jcm-strat p31_AL7h70: te_correction_mode 'total').

Vendored from /data/paradis_jcm/model/jcm_physics_al7h.py (the copy M3 was trained with:
logs_dyc/gen/al/runs/M3/jcm_physics_al7h.py.snapshot, identical); only the import made relative.

jucker.py L222-225: T_eq = BETA * JFV_TE(t) + (1 - BETA) * T_PK + jfv(DTE_TOTAL, t), i.e. the zonal (12, nlev, nlat)
correction is month-interpolated with the SAME nodes as JFV_TE and added on every level. Everything else in the
p31_AL7h70 config is identical to p20bt (export_analytic_al7h70.py: all other tables bitwise equal to the p20bt export).
Coefficients: the bundle's jcm_analytic_al7h70.npz.
"""
import numpy as np
import torch

from .jcm_physics_p20bt import JCMPhysicsP20bt


class JCMPhysicsAL7h(JCMPhysicsP20bt):
    def __init__(self, npz_path, idx, nlev=95, nlat=96, nlon=192):
        super().__init__(npz_path, idx, nlev, nlat, nlon)
        z = np.load(npz_path)
        assert "DTE_TOTAL" in z.files and z["DTE_TOTAL"].shape == (12, nlev, nlat), "need the AL7h export"
        self.register_buffer("DTE_TOTAL", torch.from_numpy(np.asarray(z["DTE_TOTAL"], np.float32)).view(12, 1, nlev, nlat, 1))

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # checkpoints from p20bt-physics models carry no DTE_TOTAL: keep the one from the npz
        state_dict.setdefault(prefix + "DTE_TOTAL", self.DTE_TOTAL)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def t_eq(self, nsp, tyear):
        return super().t_eq(nsp, tyear) + self._jfv(self.DTE_TOTAL, tyear.to(nsp.dtype))
