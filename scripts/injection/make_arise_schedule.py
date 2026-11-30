#!/usr/bin/env python3
"""Write the ARISE-SAI-1.5 per-site SO2 schedule (10-member mean) for INJ_SO2_SCHED_FILE.

Source: the controller logs of the ARISE-SAI-1.5 CESM2-WACCM6 ensemble
(b.e21.BW.f09_g17.SSP245-TSMLT-GAUSS-DEFAULT.001-010) in a checkout of
https://github.com/dan-visioni/feedback_suite, files Controller_start_Default_001..010.txt.
Columns 12-15 of each row are the SO2 release at 30S, 15S, 15N, 30N (Tg SO2/yr) in the
row's calendar year. Output: one row per year 2035-2070, the mean over the 10 members.

Usage: python -I make_arise_schedule.py <feedback_suite checkout> <output csv>
"""
import subprocess
import sys
from pathlib import Path

import numpy as np

SITES = (-30.6, -15.6, 15.6, 30.6)          # ARISE injection latitudes (deg N), 180E
YEARS = list(range(2035, 2071))
MEMBERS = [f"{m:03d}" for m in range(1, 11)]


def read_member(path):
    """Per-site rates (len(YEARS), 4) from one controller log."""
    rows = {}
    for line in path.read_text().splitlines()[1:]:
        c = line.split()
        if not c:
            continue
        v = [float(x) for x in c[11:15]]
        # a controller restart repeats a year (member 002, 2056); accept only an exact repeat
        if len(c) != 15 or rows.get(int(c[0]), v) != v:
            raise SystemExit(f"{path}: unexpected row {line!r}")
        rows[int(c[0])] = v
    if not set(YEARS) <= set(rows):   # member 008 also lists 2071; years after 2070 are dropped
        raise SystemExit(f"{path}: years {sorted(rows)} != {YEARS[0]}-{YEARS[-1]}")
    return np.array([rows[y] for y in YEARS])


def main(src, out):
    src = Path(src)
    for m in MEMBERS:
        hdr = (src / f"Controller_start_Default_{m}.txt").read_text().split("\n", 1)[0].split()
        if hdr[11:15] != ['30S(Tg)', '15S(Tg)', '15N(Tg)', '30N(Tg)']:
            raise SystemExit(f"member {m}: unexpected header {hdr}")
    commit = subprocess.run(['git', '-C', str(src), 'rev-parse', 'HEAD'],
                            capture_output=True, text=True, check=True).stdout.strip()
    r = np.stack([read_member(src / f"Controller_start_Default_{m}.txt") for m in MEMBERS])
    mean, tot = r.mean(0), r.sum(2)
    head = [
        "# SO2 injection schedule, per site, read by INJ_SO2_SCHED_FILE (src/inj_schedule.py).",
        "# year_offset:     model year counted from the run start (365-day noleap years, hour 0 = H0).",
        "# tg_so2_yr@<lat>: SO2 release at that site latitude (deg N) in that year (Tg SO2/yr).",
        "# source_year:     the calendar year of the reference the value is taken from (informational).",
        "#",
        "# Source: ARISE-SAI-1.5, CESM2-WACCM6, cases b.e21.BW.f09_g17.SSP245-TSMLT-GAUSS-DEFAULT.001-010",
        "#   (Richter et al. 2022, GMD 15, 8221-8243, doi:10.5194/gmd-15-8221-2022). Controller logs",
        f"#   Controller_start_Default_001..010.txt, github.com/dan-visioni/feedback_suite @ {commit},",
        "#   columns 30S(Tg) 15S(Tg) 15N(Tg) 30N(Tg); mean over the 10 members.",
        "#   Member 002 lists 2056 twice with identical values (controller restart); read once.",
        "#   Member 008 also lists 2071; years after 2070 are not used.",
        "#   Written by scripts/injection/make_arise_schedule.py; do not edit by hand.",
        "# ARISE injects at 180E, ~22 km; the run sets the level with INJ_HPA and the longitude with INJ_LON.",
        "# Member range of the total (Tg SO2/yr): "
        + ", ".join(f"{y} {lo:.2f}-{hi:.2f}" for y, lo, hi in
                    zip(YEARS[:8], tot.min(0)[:8], tot.max(0)[:8])) + ".",
        "year_offset," + ",".join(f"tg_so2_yr@{s:g}" for s in SITES) + ",source_year",
    ]
    body = [f"{k}," + ",".join(f"{x:.6f}" for x in row) + f",{y}"
            for k, (y, row) in enumerate(zip(YEARS, mean))]
    Path(out).write_text("\n".join(head + body) + "\n")
    print(f"wrote {out}: {len(body)} years; totals " +
          ", ".join(f"{y} {t:.2f}" for y, t in zip(YEARS[:8], mean.sum(1)[:8])))


if __name__ == "__main__":
    main(*sys.argv[1:3])
