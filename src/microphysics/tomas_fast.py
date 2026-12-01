"""The tomas_jax.fast adapter: coupling.py's per-cell state <-> batched FastState.

Extracted from driver_fast.py 2026-08-27 so that every coupled process has a
home under src/. This is the microphysics side of the coupling; the physics
itself lives in the tomas-jax submodule.

`run_microphysics_full_fast` is a drop-in for `coupling.run_microphysics_full`:
same signature, same return contract, same mixing-ratio <-> per-box conversion
and two-moment consistency clip. The difference is that coupling's per-cell
chain is replaced by ONE batched run_fast() over all cells.

IMPORT ORDER MATTERS. This module imports coupling, and coupling reads the
environment at import time, so whatever imports THIS module must have applied
its os.environ.setdefault block first. driver_fast.py does exactly that, and its
import of this module is deliberately placed below that block -- do not let an
"organize imports" pass hoist it. (One of the reasons ruff's I001 is off.)
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _paths                      # noqa: E402 -- puts src/ subdirs on sys.path

import coupling as C               # noqa: E402 -- see IMPORT ORDER above

try:
    from tomas_jax.fast import FastState, run_fast
    from tomas_jax.fast.config import NBINS as FAST_NBINS, SRTSO4, GH2SO4, GSO2
except ImportError as _e:
    # coupling.py imported fine (it uses the per-cell chain, which is on every
    # branch), so tomas-jax is present but on the wrong one.
    raise SystemExit(
        f"tomas_fast.py: cannot import tomas_jax.fast ({_e}).\n"
        "  The batched engine exists only on the tomas-jax `gpu-fast` branch;\n"
        "  `main` has the per-cell chain only. In your tomas-jax submodule:\n"
        "      git -C models/tomas-jax checkout gpu-fast\n"
        "  See the README Installation section.")

# native grid must be the fast model's 40-bin grid
if C.NBINS != FAST_NBINS:
    sys.exit(f"tomas_fast: coupling NBINS={C.NBINS} != fast NBINS="
             f"{FAST_NBINS}; do not set N_BINS for this driver")

# ---- fast-model knobs -------------------------------------------------------
FAST_DT        = float(os.environ.get('FAST_DT', '360'))        # inner outer-step [s]
FAST_CELL_CAP  = int(os.environ.get('FAST_CELL_CAP', '250000')) # max cells per chunk
FAST_FN_SCALE  = float(os.environ.get('FAST_FN_SCALE', '1.0'))  # nucleation rate scale
FAST_COAG_CAP  = int(os.environ.get('FAST_COAG_SUB_CAP', '256'))
FAST_COND_CAP  = int(os.environ.get('FAST_COND_SUB_CAP', '40'))
FAST_COAG_CMAX = float(os.environ.get('FAST_COAG_CMAX', '0.05'))
FAST_SORT      = os.environ.get('FAST_SORT', '1') != '0'        # stiffness-sort chunks
# FAST_MULTIGPU=1: split the cells over EVERY visible GPU (CUDA_VISIBLE_DEVICES=a,b,...)
# and run one run_fast per GPU in parallel threads. Cells are independent, so this is
# exact up to chunk composition (the adaptive coagulation runs a chunk to its slowest
# lane, so a cell can take a different substep count). Cells are dealt out with
# stride D (cell i -> GPU i % D), which spreads the plume over every GPU. Added
# 2026-11-05 for the 1997 restart campaign; default off = the single-GPU path.
FAST_MULTIGPU  = os.environ.get('FAST_MULTIGPU', '0') != '0'
# MICRO_WRAP_DEVICE (perf switch, default 1 since 2026-11-23; 0 = the numpy
# wrapper, the old default): do this adapter's own work -- mixing ratio <-> per-box conversion,
# (nbin,cell) transposes, the two-moment consistency clip, the FastState build and
# the OH (inner step, cell) field -- as eager jax ops on the device, so num/mas
# (and the outputs) no longer make a device -> host -> device round trip and the
# host stops transposing ~0.4 GB arrays every step. Same elementwise operations
# in the same order (eager, one op per kernel: nothing is fused or contracted),
# and the same dtype promotion. Measured 2026-11-23, 48 h injected runs vs the
# numpy wrapper: every timeseries/frame array identical except clipM{add,rem}_cum
# (device reductions vs numpy's pairwise sums, <= 8e-16 relative); final num/mas
# differ in < 100 of 3.5e7-5.3e7 cells at <= 6e-13 pointwise (6e-21 normwise);
# budget closure lines identical; micro -2.6 s/step on both presets.
# FAST_MULTIGPU over >1 device keeps the numpy path.
MICRO_WRAP_DEVICE = os.environ.get('MICRO_WRAP_DEVICE', '1') != '0'

# PROC_SCALE_{CHEM,NUCL,COAG,COND} = k multiplies that process's rate by running it with dt*k inside
# every 360-s fast step (each process is autonomous over its step, so dt*k == rate*k).
PROC_SCALE = {p: float(os.environ.get(f'PROC_SCALE_{p}', '1.0')) for p in ('CHEM', 'NUCL', 'COAG', 'COND')}
if any(v != 1.0 for v in PROC_SCALE.values()):
    import tomas_jax.fast.step as _S
    import tomas_jax.fast.coagulation_pallas as _CP
    import tomas_jax.fast.coagulation as _CX
    _o_chem, _o_nucl, _o_cond, _o_cp, _o_cx = (_S.so2_oxidation, _S.nucleation_step, _S.condensation_step,
                                               _CP.coagulation_step_pallas, _S.coagulation_step)
    _S.so2_oxidation = lambda Gc, temp, pres, rh, dt, oh: _o_chem(Gc, temp, pres, rh, dt * PROC_SCALE['CHEM'], oh)
    _S.nucleation_step = lambda Nk, Mk, Gc, temp, boxvol, dt, fn_scale=1.0: _o_nucl(Nk, Mk, Gc, temp, boxvol, dt * PROC_SCALE['NUCL'], fn_scale)
    _S.condensation_step = lambda Nk, Mk, Gc, xk, temp, pres, boxvol, dt, **kw: _o_cond(Nk, Mk, Gc, xk, temp, pres, boxvol, dt * PROC_SCALE['COND'], **kw)
    _CP.coagulation_step_pallas = lambda Nk, Mk, xk, temp, pres, boxvol, dt, **kw: _o_cp(Nk, Mk, xk, temp, pres, boxvol, dt * PROC_SCALE['COAG'], **kw)
    _S.coagulation_step = lambda Nk, Mk, xk, temp, pres, boxvol, dt, **kw: _o_cx(Nk, Mk, xk, temp, pres, boxvol, dt * PROC_SCALE['COAG'], **kw)
    print(f"tomas_fast: PROCESS RATE SCALES ACTIVE {PROC_SCALE}", flush=True)
# number of inner fast steps that fill one coupling step (6 h / FAST_DT)
N_FAST_STEPS = int(round(C.DT_MICRO / FAST_DT))

# Sample the diurnal OH fit at THIS driver's inner step, not at the physical
# chain's MICRO_SUBSTEPS: coupling.oh_sza reads C.OH_SUBSTEPS at call time, so
# with OH_SZA=1 the parabola is evaluated at each inner step's local solar zenith
# angle and run_microphysics_full_fast hands run_fast one OH per (inner step,
# cell). Respect an explicit OH_SUBSTEPS from the environment (A/B testing the
# sampling rate); _oh_to_substeps then resamples onto N_FAST_STEPS.
if 'OH_SUBSTEPS' not in os.environ:
    C.OH_SUBSTEPS = N_FAST_STEPS


def run_microphysics_full_fast(num, mas, so2, h2so4, temp3d, pres3d, rh3d, oh3d,
                               wgt3d):
    """Drop-in for coupling.run_microphysics_full backed by tomas_jax.fast.

    Same signature/return contract and the SAME mixing-ratio<->per-box
    conversion + two-moment consistency clip + clip diagnostic as the original,
    but the per-cell chain is replaced by one run_fast() over all cells.
    """
    nbin, nlev, nlat, nlon = num.shape
    assert nbin == FAST_NBINS, f"expected {FAST_NBINS} bins, got {nbin}"
    ncell = nlev * nlat * nlon

    if MICRO_WRAP_DEVICE and not (FAST_MULTIGPU and _n_devices() > 1):
        return _run_fast_device(num, mas, so2, h2so4, temp3d, pres3d, rh3d,
                                oh3d, wgt3d)

    rho = np.asarray(pres3d) / (C.RD * np.asarray(temp3d))      # kg/m3
    rho_f = rho.reshape(ncell)
    inv_rho = 1.0 / np.maximum(rho_f, 1e-30)
    T_f  = np.asarray(temp3d).reshape(ncell)
    P_f  = np.asarray(pres3d).reshape(ncell)
    RH_f = np.asarray(rh3d).reshape(ncell)
    # OH: run_fast takes a per-inner-step profile (tomas-jax gpu-fast 5ca1d73), so
    # a diurnal field is fed in at the resolution the chemistry runs at instead of
    # being averaged away. C.OH_SUBSTEPS = N_FAST_STEPS (set below) makes
    # coupling.oh_sza sample the SZA parabola at THIS driver's inner step, so the
    # 4D field arrives with exactly N_FAST_STEPS rows and _oh_to_substeps is a
    # transpose; a (nlev,nlat,nlon) CESM field (OH_SZA=0) still broadcasts to a
    # constant profile, and any other row count resamples rather than failing.
    #   shape (N_FAST_STEPS, ncell), row t = OH seen by inner step t
    # 60 x 608256 float64 is ~292 MB and gets re-uploaded once per cell chunk;
    # that is ~10% of the coag kernel's own footprint, and milliseconds of PCIe
    # against a multi-minute micro step. A time-constant field stays (ncell,) so
    # run_fast closes over it and never materializes the time axis at all.
    oh_arr = np.asarray(oh3d)
    OH_f = (C._oh_to_substeps(oh_arr, ncell, nsub_out=N_FAST_STEPS).T
            if oh_arr.ndim == 4 else oh_arr.reshape(ncell))

    # mixing ratio -> per-box (1 m3) concentration
    Nk_all = np.asarray(num).reshape(nbin, ncell).T * rho_f[:, None]   # (ncell,nbin)
    Mt_all = np.asarray(mas).reshape(nbin, ncell).T * rho_f[:, None]
    S_all  = np.asarray(so2).reshape(ncell)   * rho_f     # kg SO2 per box
    H_all  = np.asarray(h2so4).reshape(ncell) * rho_f     # kg H2SO4 per box

    # ---- two-moment consistency clip (advected Nk/Mt arrive independent) ----
    # fast's create() does NOT clip, so apply it here exactly as _micro_cell does
    # and report the burden-weighted add/remove for the mass budget.
    XK_NP = C.XK_NP
    Nk_eff = np.where(Nk_all > C.NEPS_N, Nk_all, 0.0)
    Mt_clip = np.clip(Mt_all, Nk_eff * XK_NP[None, :-1], Nk_eff * XK_NP[None, 1:])
    dM_mr = (Mt_clip - Mt_all) * inv_rho[:, None]
    w = np.asarray(wgt3d).reshape(ncell)[:, None]
    clip_add = float((np.maximum(dM_mr, 0.0) * w).sum())
    clip_rem = float((np.minimum(dM_mr, 0.0) * w).sum())

    # ---- build the batched FastState ----
    Mk = np.zeros((ncell, nbin, 2), dtype=np.float64)
    Mk[:, :, SRTSO4] = Mt_clip                       # SO4 dry mass; H2O col = 0
    Gc = np.zeros((ncell, 2), dtype=np.float64)
    Gc[:, GH2SO4] = H_all
    Gc[:, GSO2]   = S_all
    state = FastState.create(Nk=Nk_eff, Mk=Mk, Gc=Gc, xk=np.asarray(C.XK),
                             temp=T_f, pres=P_f, boxvol=C.BOXVOL, rh=RH_f)

    if FAST_MULTIGPU:
        import jax
        if len(jax.devices()) > 1:
            out_N, out_M, out_S, out_H = _run_fast_multi(
                Nk_eff, Mt_clip, S_all, H_all, T_f, P_f, RH_f, OH_f, nbin)
            num2   = (out_N * inv_rho[:, None]).T.reshape(nbin, nlev, nlat, nlon)
            mas2   = (out_M * inv_rho[:, None]).T.reshape(nbin, nlev, nlat, nlon)
            so2_2  = (out_S * inv_rho).reshape(nlev, nlat, nlon)
            h2so4_2 = (out_H * inv_rho).reshape(nlev, nlat, nlon)
            return num2, mas2, so2_2, h2so4_2, clip_add, clip_rem

    ncc = max(1, -(-ncell // FAST_CELL_CAP))          # ceil(ncell / cap)
    t0 = time.time()
    state2, diags = run_fast(
        state, N_FAST_STEPS, dt=FAST_DT, oh_conc=OH_f,
        n_cell_chunks=ncc, sort_by_coag_cost=FAST_SORT,
        alpha=C.ALPHA_COND, fn_scale=FAST_FN_SCALE,
        coag_sub_cap=FAST_COAG_CAP, cond_sub_cap=FAST_COND_CAP,
        coag_c_max=FAST_COAG_CMAX)
    dt_fast = time.time() - t0

    out_N = np.asarray(state2.Nk)                     # (ncell, nbin)
    out_M = np.asarray(state2.Mk[:, :, SRTSO4])       # dry SO4
    out_S = np.asarray(state2.Gc[:, GSO2])
    out_H = np.asarray(state2.Gc[:, GH2SO4])

    if os.environ.get('DEBUG') or os.environ.get('PROFILE'):
        cc = int(np.asarray(diags['coag_cap_hit']).sum())
        dc = int(np.asarray(diags['cond_cap_hit']).sum())
        print(f"  [fast] run_fast: {ncell} cells x {N_FAST_STEPS} steps "
              f"(dt={FAST_DT:.0f}s, {ncc} chunk(s), sort={FAST_SORT}) in "
              f"{dt_fast:.1f}s | coag_cap_hit_steps={cc} cond_cap_hit_steps={dc}",
              flush=True)

    # per-box -> mixing ratio, restore (nbin,nlev,nlat,nlon)/(nlev,nlat,nlon)
    num2   = (out_N * inv_rho[:, None]).T.reshape(nbin, nlev, nlat, nlon)
    mas2   = (out_M * inv_rho[:, None]).T.reshape(nbin, nlev, nlat, nlon)
    so2_2  = (out_S * inv_rho).reshape(nlev, nlat, nlon)
    h2so4_2 = (out_H * inv_rho).reshape(nlev, nlat, nlon)
    return num2, mas2, so2_2, h2so4_2, clip_add, clip_rem




def _n_devices():
    import jax
    return len(jax.devices())


def _oh_device(oh_arr, ncell, nlev, nlat, nlon):
    """The OH forcing for run_fast, built on the device (MICRO_WRAP_DEVICE=1).

    Same values as the host path. oh_sza() returns a level-BROADCAST view
    (nsub, nlev, nlat, nlon) with level stride 0: upload only the (nsub, nlat,
    nlon) field and broadcast/reshape on the device -- the host path materializes
    the full (nsub, ncell) array in numpy and uploads it. Any other shape goes
    through coupling._oh_to_substeps exactly as the host path does.
    """
    import jax.numpy as jnp
    if isinstance(oh_arr, np.ndarray) and oh_arr.ndim == 4:
        if oh_arr.shape[0] == N_FAST_STEPS and oh_arr.strides[1] == 0:
            base = jnp.asarray(np.ascontiguousarray(oh_arr[:, 0]))   # (nsub,nlat,nlon)
            return jnp.broadcast_to(base[:, None], (N_FAST_STEPS, nlev, nlat, nlon)
                                    ).reshape(N_FAST_STEPS, ncell)
        return jnp.asarray(C._oh_to_substeps(oh_arr, ncell, nsub_out=N_FAST_STEPS).T)
    if getattr(oh_arr, 'ndim', 0) == 4:          # a device array: same rules on host
        oh_np = np.asarray(oh_arr)
        return jnp.asarray(C._oh_to_substeps(oh_np, ncell, nsub_out=N_FAST_STEPS).T)
    return jnp.asarray(oh_arr).reshape(ncell)


def _run_fast_device(num, mas, so2, h2so4, temp3d, pres3d, rh3d, oh3d, wgt3d):
    """run_microphysics_full_fast with the wrapper on the device (MICRO_WRAP_DEVICE=1).

    Line for line the host path's arithmetic, as eager float64 jax ops; returns
    device arrays (the caller does jnp.asarray on them, a no-op).
    """
    import jax.numpy as jnp
    nbin, nlev, nlat, nlon = num.shape
    ncell = nlev * nlat * nlon
    f64 = jnp.float64

    # Inputs keep their NATIVE dtype, as np.asarray does on the host path: the
    # CESM T arrives float32, so C.RD * T is a float32 product there (a Python
    # float is a weak scalar in numpy and in jax alike) and only the division by
    # it promotes to float64. Casting T to float64 first changes rho in the last
    # float32 bits -- and through the clip thresholds, the run.
    T_n = jnp.asarray(temp3d)
    P_n = jnp.asarray(pres3d)
    rho_f = (P_n / (C.RD * T_n)).reshape(ncell)                  # kg/m3
    T_f = T_n.reshape(ncell)
    P_f = P_n.reshape(ncell)
    RH_f = jnp.asarray(rh3d).reshape(ncell)
    inv_rho = 1.0 / jnp.maximum(rho_f, 1e-30)
    OH_f = _oh_device(oh3d, ncell, nlev, nlat, nlon)

    # mixing ratio -> per-box (1 m3) concentration
    Nk_all = jnp.asarray(num).reshape(nbin, ncell).T * rho_f[:, None]
    Mt_all = jnp.asarray(mas).reshape(nbin, ncell).T * rho_f[:, None]
    S_all = jnp.asarray(so2).reshape(ncell) * rho_f
    H_all = jnp.asarray(h2so4).reshape(ncell) * rho_f

    # ---- two-moment consistency clip (as the host path) ----
    XK = jnp.asarray(C.XK_NP)
    Nk_eff = jnp.where(Nk_all > C.NEPS_N, Nk_all, 0.0)
    Mt_clip = jnp.clip(Mt_all, Nk_eff * XK[None, :-1], Nk_eff * XK[None, 1:])
    dM_mr = (Mt_clip - Mt_all) * inv_rho[:, None]
    w = jnp.asarray(wgt3d).reshape(ncell)[:, None]
    clip_add = float(jnp.sum(jnp.maximum(dM_mr, 0.0) * w))
    clip_rem = float(jnp.sum(jnp.minimum(dM_mr, 0.0) * w))
    del dM_mr, Nk_all, Mt_all

    # ---- build the batched FastState on the device ----
    Mk = jnp.zeros((ncell, nbin, 2), dtype=f64).at[:, :, SRTSO4].set(Mt_clip)
    Gc = jnp.zeros((ncell, 2), dtype=f64).at[:, GH2SO4].set(H_all).at[:, GSO2].set(S_all)
    state = FastState.create(Nk=Nk_eff, Mk=Mk, Gc=Gc, xk=jnp.asarray(C.XK),
                             temp=T_f, pres=P_f, boxvol=C.BOXVOL, rh=RH_f)
    del Mk, Gc, Mt_clip

    ncc = max(1, -(-ncell // FAST_CELL_CAP))
    t0 = time.time()
    state2, diags = run_fast(
        state, N_FAST_STEPS, dt=FAST_DT, oh_conc=OH_f,
        n_cell_chunks=ncc, sort_by_coag_cost=FAST_SORT,
        alpha=C.ALPHA_COND, fn_scale=FAST_FN_SCALE,
        coag_sub_cap=FAST_COAG_CAP, cond_sub_cap=FAST_COND_CAP,
        coag_c_max=FAST_COAG_CMAX)
    state2.Nk.block_until_ready()
    dt_fast = time.time() - t0

    if os.environ.get('DEBUG') or os.environ.get('PROFILE'):
        cc = int(np.asarray(diags['coag_cap_hit']).sum())
        dc = int(np.asarray(diags['cond_cap_hit']).sum())
        print(f"  [fast] run_fast: {ncell} cells x {N_FAST_STEPS} steps "
              f"(dt={FAST_DT:.0f}s, {ncc} chunk(s), sort={FAST_SORT}, wrap=device) in "
              f"{dt_fast:.1f}s | coag_cap_hit_steps={cc} cond_cap_hit_steps={dc}",
              flush=True)

    # per-box -> mixing ratio, restore (nbin,nlev,nlat,nlon)/(nlev,nlat,nlon)
    num2 = (state2.Nk * inv_rho[:, None]).T.reshape(nbin, nlev, nlat, nlon)
    mas2 = (state2.Mk[:, :, SRTSO4] * inv_rho[:, None]).T.reshape(nbin, nlev, nlat, nlon)
    so2_2 = (state2.Gc[:, GSO2] * inv_rho).reshape(nlev, nlat, nlon)
    h2so4_2 = (state2.Gc[:, GH2SO4] * inv_rho).reshape(nlev, nlat, nlon)
    return num2, mas2, so2_2, h2so4_2, clip_add, clip_rem


def _run_fast_multi(Nk_eff, Mt_clip, S_all, H_all, T_f, P_f, RH_f, OH_f, nbin):
    """run_fast over every visible GPU, one thread per GPU (see FAST_MULTIGPU)."""
    import threading
    import jax
    devs = jax.devices()
    D = len(devs)
    ncell = Nk_eff.shape[0]
    out_N = np.empty((ncell, nbin)); out_M = np.empty((ncell, nbin))
    out_S = np.empty(ncell);         out_H = np.empty(ncell)
    info = [None] * D
    errs = [None] * D

    def work(d):
        try:
            sl = slice(d, None, D)
            n = len(range(d, ncell, D))
            with jax.default_device(devs[d]):
                Mk = np.zeros((n, nbin, 2), dtype=np.float64)
                Mk[:, :, SRTSO4] = Mt_clip[sl]
                Gc = np.zeros((n, 2), dtype=np.float64)
                Gc[:, GH2SO4] = H_all[sl]
                Gc[:, GSO2]   = S_all[sl]
                st = FastState.create(Nk=np.ascontiguousarray(Nk_eff[sl]), Mk=Mk,
                                      Gc=Gc, xk=np.asarray(C.XK),
                                      temp=np.ascontiguousarray(T_f[sl]),
                                      pres=np.ascontiguousarray(P_f[sl]),
                                      boxvol=C.BOXVOL,
                                      rh=np.ascontiguousarray(RH_f[sl]))
                oh = np.ascontiguousarray(OH_f[:, sl] if OH_f.ndim == 2 else OH_f[sl])
                ncc = max(1, -(-n // FAST_CELL_CAP))
                t0 = time.time()
                st2, diags = run_fast(
                    st, N_FAST_STEPS, dt=FAST_DT, oh_conc=oh,
                    n_cell_chunks=ncc, sort_by_coag_cost=FAST_SORT,
                    alpha=C.ALPHA_COND, fn_scale=FAST_FN_SCALE,
                    coag_sub_cap=FAST_COAG_CAP, cond_sub_cap=FAST_COND_CAP,
                    coag_c_max=FAST_COAG_CMAX)
                out_N[sl] = np.asarray(st2.Nk)
                out_M[sl] = np.asarray(st2.Mk[:, :, SRTSO4])
                out_S[sl] = np.asarray(st2.Gc[:, GSO2])
                out_H[sl] = np.asarray(st2.Gc[:, GH2SO4])
                info[d] = (n, ncc, time.time() - t0,
                           int(np.asarray(diags['coag_cap_hit']).sum()),
                           int(np.asarray(diags['cond_cap_hit']).sum()))
        except BaseException as e:          # re-raised in the caller's thread
            errs[d] = e

    t0 = time.time()
    th = [threading.Thread(target=work, args=(d,)) for d in range(D)]
    for t in th: t.start()
    for t in th: t.join()
    for e in errs:
        if e is not None:
            raise e
    if os.environ.get('DEBUG') or os.environ.get('PROFILE'):
        per = ' '.join(f"gpu{d}:{i[0]}c/{i[1]}ch/{i[2]:.1f}s" for d, i in enumerate(info))
        cc = sum(i[3] for i in info); dc = sum(i[4] for i in info)
        print(f"  [fast] run_fast x{D} GPUs: {ncell} cells x {N_FAST_STEPS} steps "
              f"(dt={FAST_DT:.0f}s, sort={FAST_SORT}) in {time.time() - t0:.1f}s "
              f"[{per}] | coag_cap_hit_steps={cc} cond_cap_hit_steps={dc}", flush=True)
    return out_N, out_M, out_S, out_H
