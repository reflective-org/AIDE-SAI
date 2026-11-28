# MAM4-JAX engine (`MICRO_ENGINE=mam4`)

The modal microphysics MAM4-JAX (`models/MAM4-JAX`, `46f3cc7`, v0.5.1) as a third
microphysics engine beside `tomas_jax.fast` and `full`. Purpose: repeat the CCMI
runs with only the microphysics changed. Preset `cesm_mam4` = `cesm_numerical` +
`MICRO_ENGINE=mam4`, `MAM4_PHYS=swap`.

## What changes and what does not

| | TOMAS (`fast`) | MAM4 (`mam4`) |
|---|---|---|
| state per cell | 40 bins x (number, SO4) | 4 modes x (number, SO4 at 96 g/mol), fixed widths 1.8/1.6/1.8/1.6 |
| IC/BC fill | `bin_mam4` of the archive modes | `modal_fill`: archive modes as modes |
| microphysics per 6 h step | 60 x 360 s | 12 x 1800 s (`MAM4_DT`) |
| SO2 + OH | exponential per sub-step | same; OH block-averaged per 1800 s step; SO2 loss per 6 h identical |
| settling | per bin | modes cut onto the 40 bins, same per-bin settling, refit to modes |
| optics | binned number, Mie tables | modes cut onto the 40 bins, same tables |

Meteorology, transport, chemistry, settling code, optics and radiation are
`cesm_numerical`'s. The adapter fills the seam in `coupling.py` (`AER_NROWS`,
`AER_FILL_FN`, `aer_to_bins`, `aer_settle`).

## `MAM4_PHYS`

| | `stock` (MAM4-JAX as shipped) | `swap` (preset value) |
|---|---|---|
| nucleation rate | Vehkamaki et al. 2002 (+ Wang & Penner PBL overlay, inactive here); T clamped to >= 230.15 K, so evaluated at 230.15 K wherever T < 230.15 K | Dunne et al. 2016, from `tomas_jax.fast`; no clamps; cluster 1.55 nm |
| water in the core | Koehler with hysteresis; none below RH 0.35 | Tabazadeh et al. 1997, from `tomas_jax.fast` |
| common to both | KK2002 growth of new particles to the Aitken edge (12.49 nm, MAM4 convention); exit gate J > 1e-6 cm-3 s-1; settling and optics use bin water (Tabazadeh + Tang), as TOMAS |

`swap` shares nucleation rate, water, chemistry and optics with TOMAS, so the A/B
isolates the modal representation. `stock` has not run on the grid. The swap is a
monkeypatch of `mam4_jax.physics.newnuc` at trace time; re-check it on any
MAM4-JAX pin change. `PHYS_CFG` records the choice (-1 TOMAS, 0 swap, 1 stock).

## Settling and optics: cut, settle, refit

1. **Cut** (`modes_to_bins`): each lognormal mode is integrated over the 41 TOMAS
   bin edges (1.70 nm - 17.55 um dry); number with the number lognormal, mass with
   the mass lognormal. Tails outside the grid are dropped.
2. **Settle** (`settling.settle_step`): the TOMAS code, per bin; conserves the bin
   totals to roundoff.
3. **Refit** (`bins_to_modes`): each settled bin goes back to the modes by their
   pre-settling shares of that bin; widths stay fixed.

Consequences:

- The tails dropped in step 1 are lost at every step, mainly coarse-mode mass
  above 17.55 um and Aitken number below 1.7 nm. The loss is booked in the
  `settle` budget stage, so the budget closes, but it never reaches the bottom face.
- The refit resets the width, so the narrowing that settling causes is undone and
  the large-particle tail is rebuilt every step.
- Optics use step 1 only; the cut is exact inside the grid.

Size: AIDE-SAI-link STATUS.md estimated 0.4 %/yr of mass and ~3 %/yr of number
(one static step, -3.1e-6 of M and ~2e-5 of N, x 1460). Measured in the 1997
AIDE-SAI-link runs (settle stage minus bottom outflow): 0.034 of starting mass per
year without injection (4.1 %/yr summed per step relative to the current burden),
0.08-0.09 of starting mass with 10 Tg SO2/yr (2.5 %/yr). The loss is front-loaded
(first ~40 days) while the coarse mode holds a large share of the mass.

## Known limitations (none fixed here)

| # | limitation | fix | where | effect of fixing |
|---|---|---|---|---|
| 1 | KK2002 survival uses an uptake-rate placeholder 1e-3 s-1 (`amicphys.py:1535`), 25-36x the background condensation sink | pass the per-mode sink | MAM4-JAX patch | more new particles in background air; plume nearly unchanged |
| 2 | refit tail loss (above) | renormalise the bin fractions per mode (~5 lines), or native modal settling | adapter | removes a ~3 %/yr background sink; modal settling would no longer share TOMAS's settling code |
| 3 | archive coarse sulfate (~400 nm) is below MAM4's 1 um coarse bound; `calcsize` removes coarse number (x0.41 in 1 day) and the particles settle faster: 2.0x TOMAS's settled mass without injection | archive coarse into the accumulation mode, or stratospheric coarse bounds | adapter / MAM4-JAX | large change of the background burden |
| 4 | H2SO4/SO2 molecular weights differ (98.0/64.066 vs 98.0784/64.0648): -8e-4 of oxidised sulfur | scale at the hand-over | adapter | negligible |
| 5 | core step 1800 s vs 360 s | `MAM4_DT=360` | knob | unmeasured; more like TOMAS, less like CESM |
| 6 | no nucleation mode: new particles counted at 12.49 nm vs 1.55 nm; 1997: 7x fewer particles added, net forcing -15 % | add a nucleation mode | MAM4-JAX | large; structural, keep and report |
| 7 | core water and 115 g/mol sizing (diameter 1.062x the bins') not used by settling/optics | pass core water out | adapter | less comparable with TOMAS |
| 8 | `MAM4_DT` and the MAM4-JAX commit not in `PHYS_CFG` | append keys | coupling.py | provenance only |
| 9 | never run on CESM meteorology, 73.8 hPa, CCMI rates, anomaly radiation | smoke runs, CCMI repeat | runs | - |
| 10 | anomaly-radiation reference `bin_mam4` holds 2.01 % more mass than MAM4's start | binned modal state as reference | coupling.py | removes a step-0 offset in dT_rad |
| 11 | initial mass: TOMAS 1.0201x, MAM4 1.000x the archive | scale MAM4's start | adapter | directly comparable burdens |
| 12 | fixed widths; no accumulation-to-coarse transfer | stratospheric mode set | MAM4-JAX | large |
| 13 | WACCM6's MAM4 mode parameters not checked (no namelist on disk) | obtain atm_in | - | - |

## Not reproducible from AIDE-SAI-link

The 1997 MAM4 runs used emulator meteorology, `ADV_SL_RHONORM=0` and an older solar
default; runs on this preset will not reproduce them.
