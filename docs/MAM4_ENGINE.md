# MAM4-JAX engine (`MICRO_ENGINE=mam4`)

The modal microphysics MAM4-JAX (`models/MAM4-JAX`, `46f3cc7`, v0.5.1, plus
`patches/mam4-jax-uptkrate.patch`) as a third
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
   the mass lognormal. The outer edges are open: the tails below 1.70 nm and
   above 17.55 um are folded into the first and last bin (since 2026-11-28).
2. **Settle** (`settling.settle_step`): the TOMAS code, per bin; conserves the bin
   totals to roundoff.
3. **Refit** (`bins_to_modes`): each settled bin goes back to the modes by their
   pre-settling shares of that bin; widths stay fixed.

Consequences:

- Each mode's number and mass are conserved by the cut; the `settle` stage equals
  the bottom-face outflow to roundoff.
- The refit resets the width, so the narrowing that settling causes is undone and
  the large-particle tail is rebuilt every step.
- Optics use step 1 only.

Before the fold (AIDE-SAI-link and the first smoke run here) the tails were dropped
at every step and booked in the `settle` stage without reaching the bottom face:
5.0e-5 of starting mass in 48 h on this preset; 0.034 of starting mass per year in
the 1997 AIDE-SAI-link run without injection.

## Known limitations

Rule for fixes (user decision 2026-11-28): fix what biases the result through the
way MAM4 is coupled here; do not add processes MAM4 lacks to make it more like
TOMAS.

| # | limitation | status |
|---|---|---|
| 1 | KK2002 survival used an uptake-rate placeholder 1e-3 s-1 (`amicphys.py:1535`), 25-36x the background condensation sink | **patched**: `patches/mam4-jax-uptkrate.patch` passes the H2SO4 uptake rate summed over modes, as the Fortran does; carried on the pin until MAM4-JAX takes it (#17) |
| 2 | refit dropped the tails outside 1.7 nm - 17.55 um | **fixed**: tails folded into the edge bins |
| 3 | MAM4-JAX ships the E3SM mode set (coarse sigma 1.8, lower bound 1 um); the archive IC/BC comes from CESM2-WACCM6 (coarse sigma 1.2, 0.40 um). `calcsize` removes coarse number (x0.41 in 1 day) and the coarse mode settles faster | **kept**, reported with every MAM4 result (#16) |
| 4 | H2SO4 molecular weight 98.0 (state) vs 98.0784 (core): -8e-4 of oxidised sulfur | **fixed**: converted at the hand-over (also the swap water) |
| 5 | core step 1800 s vs 360 s | knob `MAM4_DT=360`; effect unmeasured |
| 6 | no nucleation mode: new particles counted at 12.49 nm vs 1.55 nm; 1997: 7x fewer particles added, net forcing -15 % | structural, kept |
| 7 | core water and 115 g/mol sizing (diameter 1.062x the bins') not used by settling/optics | kept: settling and optics shared with TOMAS |
| 8 | `MAM4_DT` and the MAM4-JAX commit not in `PHYS_CFG` | provenance only |
| 9 | the archive so4_a is NH4HSO4 (115.107 g/mol) but is read as SO4 (96): +20 % background sulfur, both engines | kept, documented (#19) |
| 10 | (withdrawn) the radiation reference is not offset: radiation reads number per bin only, equal to 2e-8 at t = 0 | closed (#18) |
| 11 | initial mass: TOMAS 1.0201x, MAM4 1.000x the archive | kept: the 2 % is TOMAS's discretisation, not a MAM4 bias |
| 12 | fixed widths; no accumulation-to-coarse transfer | structural, kept |

## Not reproducible from AIDE-SAI-link

The 1997 MAM4 runs used emulator meteorology, `ADV_SL_RHONORM=0` and an older solar
default; runs on this preset will not reproduce them.
