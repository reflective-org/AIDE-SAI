# inputs/

Static input data that the coupler reads, plus pointers to the datasets that
are far too large to live here. The paths below under `/data/...` are the ones
on the machine these results were produced on; a clone elsewhere points the
same variables at its own copies.

## `rad_data/palmer_williams_h2so4.dat` (tracked)

Refractive index of aqueous sulfuric acid: Palmer & Williams (1975), as
distributed in HITRAN Aerosols-2016, tabulated over wavelength at 25, 38, 50,
75, 84.5 and 95.6 wt% H2SO4. `src/radiation/radiation.py` reads it
as `RI_FILE` to build the Mie lookup tables that turn TOMAS bins into RRTMGP
optical properties. 33 KB, so it is tracked in git rather than fetched.

## `assets/ne_110m/ne_110m_coastline.*` (tracked)

Natural Earth 1:110m coastlines (shapefile: `.shp`, `.shx`, `.dbf`, `.prj`,
`.cpg`), used only for drawing coastlines on the map figures of
`scripts/analysis/summary_2yr/`. Made with Natural Earth
(https://www.naturalearthdata.com), which is in the public domain. 95 KB, so it
is tracked; the scripts draw maps without coastlines if it is missing.

## `injection/` (tracked)

Yearly SO2 injection schedules for `INJ_SO2_SCHED_FILE` (`src/inj_schedule.py`;
format in each file's header). `ccmi2022_sai_30NS_2030-2034.csv`: total SO2
injection of the CCMI-2022 "SSP2-4.5 SAI" CESM2-WACCM6 run for 2030-2034, all at
30N/30S in those years, digitised from Tilmes et al. (2025), ACP 25, 6001,
Fig. 2b at the integer-year ticks (read error ~0.3 Tg/yr). Use with
`--inj-lat 30 --inj-mirror 1 --inj-zonal 0 --inj-lon 180 --inj-hpa 75`.
`ccmi2022_sai_30NS_2027-2034.csv`: the same with 2027-2029 prepended as spin-up
(2.13, 2.29, 2.72), so that the aerosol in 2030 includes the earlier injection
as in CCMI; same options. `ccmi2022_sai_30NS_2025-2035.csv`: 2025 (CCMI injection start) to
2035, all at 30N/30S (15N/15S ignored; 2 x 0.17 Tg/yr in 2034 in CCMI); same options.
`arise_sai15_mean10_2035-2070.csv`: per-site SO2 injection (30.6S, 15.6S, 15.6N,
30.6N) of ARISE-SAI-1.5 (CESM2-WACCM6, Richter et al. 2022), mean of the 10
members' controller logs in github.com/dan-visioni/feedback_suite @ daac0b7;
written by `scripts/injection/make_arise_schedule.py`. Use with
`--inj-zonal 0 --inj-lon 180 --inj-hpa 43.19` and the default `--inj-lat 0 --inj-mirror 0`.

## `cache/` (gitignored)

The radiation reference cache (`RAD_REF_CACHE`, default `inputs/cache/rad_ref`;
`src/radiation/rad_cache.py`): the reference-aerosol solve and clear-sky fields
per archive hour, ~24 MB per hour. Bit-identical on a hit, computed and stored
on a miss, so it can be deleted at any time; `RAD_REF_CACHE=0` turns it off.

## `bc_clim/` (gitignored)

The boundary climatologies the presets read as `CLIM_FILE`:
`bc_clim/bc_clim.npz` (CESM f09 grid, ~3 GB; `cesm_numerical`) and
`bc_clim/bc_clim_jcm.npz` (JCM T63 grid, ~1.4 GB; `jcm_numerical`). They are
GBs, so they are gitignored and built locally, once:

1. `scripts/met/make_bc_climatology.py` builds `bc_clim.npz` from the CESM
   archive (a one-time pass over its monthly stream plus an h1 sub-sample for
   H2SO4);
2. `scripts/met/regrid_clim_to_grid.py` regrids it onto the JCM grid as
   `bc_clim_jcm.npz` (~20 s).

The scripts' docstrings give the exact commands. The presets give the paths
relative to the repo root, and `run_prod.py` resolves them against it, so the
run finds them from any launch directory. What they contain is described
under "The boundary climatology" below.

## The CESM forcing archive (NOT here)

The hourly `h1` time series is what the `cesm_numerical` preset reads its winds and
temperature from (`MET_SRC=cesm`), and it is ~23 TB. It is never copied into
this repo. On this machine it lives at:

```
/data/cesm2.1.5_output/histSST/
  f.e21.FWHIST.f09_f09_mg17.atmos-scale_fixedSST_1996-2014.001/archive/atm/proc/tseries
```

`src/coupling.py` expects CESM's own tseries convention, one file per variable:

```
$CESM_DIR/hour_1/$CESM_PREFIX.h1.<VAR>$CESM_SUF      # CESM_MET_STEP_H=1 (default)
$CESM_DIR/hour_6/$CESM_PREFIX.h1.<VAR>$CESM_SUF      # CESM_MET_STEP_H=6
```

`hour_6` holds the 6-hourly records of the same h1 stream (identical to the `hour_1` records at hours 0, 6, 12, ...). With `CESM_MET_STEP_H=6` the run reads it by the hour and refuses any hour off the 6-h grid, so it needs `MET_SRC=cesm`, `BC_SRC=clim`, `ADV_SL_HOURLY=0`, and `STEP_HOURS` and `H0` multiples of 6 (`cesm_numerical` meets all of these). On this machine `hour_1` holds only 1996–1997 since 2026-12-02 (the full-range file names are symlinks to the trimmed files); `hour_6` covers 1996–2014, so a run past 1997 needs `CESM_MET_STEP_H=6`.

Point a clone elsewhere at its own archive with three environment variables
(defaults are the FWHIST run above):

| variable | default |
|---|---|
| `CESM_DIR` | `/data/cesm2.1.5_output/histSST/f.e21.FWHIST.../archive/atm/proc/tseries` |
| `CESM_PREFIX` | `f.e21.FWHIST.f09_f09_mg17.atmos-scale_fixedSST_1996-2014.001.cam` |
| `CESM_SUF` | `.1996010100-2014123100.nc` |

## The boundary climatology

Both presets run `BC_SRC=clim`: every non-wind boundary field (Q, O3, the
gases, the MAM4 aerosol reservoirs, the radiation column) comes from a monthly,
day-of-year-cyclic climatology in `CLIM_FILE`, on the **model** grid.

| preset | `CLIM_FILE` | built by |
|---|---|---|
| `cesm_numerical` | `inputs/bc_clim/bc_clim.npz` (~3 GB, f09) | `scripts/met/make_bc_climatology.py` from the CESM archive |
| `jcm_numerical` | `inputs/bc_clim/bc_clim_jcm.npz` (~1.4 GB, JCM grid) | `scripts/met/regrid_clim_to_grid.py` from the `cesm_numerical` one |

They live in `inputs/bc_clim/` (see below) and are not tracked. To read a copy
elsewhere instead, override `CLIM_FILE` with `--clim-file` or an exported
variable.
The launcher warns when an exported value overrides the preset's, which is
the point: the run is then not byte-for-byte the preset's model.

## The JCM meteorology (NOT here)

The `jcm_numerical` preset (`MET_SRC=jcm`) reads 6-hourly U, V, OMEGA and T from a
jcm-strat run directory, `JCM_DIR`, read-only. Its default (coupling.py's, which
the preset leaves in place) is the AL7h70 chain on this machine,
`/data/JCM_stripped/jcm-strat/runs/p31/p31_AL7h70`.

## RRTMGP spectral data (NOT here either)

The `rrtmgp-gas-{sw,lw}-g*.nc` k-distribution and cloud optics files ship inside
the jax-rrtmgp package and are resolved from it at import
(`RRTMGP_DATA = <rrtmgp package>/optics/rrtmgp_data`), i.e. from whichever
checkout fills the preset's jax-rrtmgp slot (`RRTMGP_PATH`; `models/jax-rrtmgp`
for both shipped presets). Nothing to install separately —
`git submodule update --init` brings them.
