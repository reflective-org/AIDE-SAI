#!/usr/bin/env python3
"""CI gate for the yearly SO2 injection schedule (src/inj_schedule.py; no GPU).

Checks the shipped schedule file parses, that the rate steps on the 365-day year
boundary and holds the last row, that the checksum tells schedules apart, and
that malformed files are refused.
"""
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
import inj_schedule as S  # noqa: E402

failed = 0


def check(label, ok):
    global failed
    print(f"  [{'ok' if ok else 'FAILED'}] {label}")
    failed += not ok


def refused(text, loader=S.load):
    with tempfile.NamedTemporaryFile('w', suffix='.csv', delete=False) as f:
        f.write(text)
    try:
        loader(f.name)
    except SystemExit:
        return True
    return False


f = REPO / "inputs/injection/ccmi2022_sai_30NS_2030-2034.csv"
r = S.load(f)
check("shipped CCMI schedule parses (5 rows)", r.tolist() == [3.81, 4.72, 5.6, 6.34, 6.7])
r_su = S.load(REPO / "inputs/injection/ccmi2022_sai_30NS_2027-2034.csv")
check("shipped CCMI schedule with 2027-2029 spin-up parses (8 rows)",
      r_su.tolist() == [2.13, 2.29, 2.72, 3.81, 4.72, 5.6, 6.34, 6.7])
check("spin-up schedule rows 3-7 equal the 2030-2034 schedule", r_su[3:].tolist() == r.tolist())
r_25 = S.load(REPO / "inputs/injection/ccmi2022_sai_30NS_2025-2035.csv")
check("shipped CCMI 2025-2035 schedule parses (11 rows)",
      r_25.tolist() == [1.04, 1.66, 2.13, 2.29, 2.72, 3.81, 4.72, 5.6, 6.34, 6.7, 7.05])
check("2025-2035 schedule rows 2-9 equal the 2027-2034 schedule", r_25[2:10].tolist() == r_su.tolist())
Y = S.HOURS_PER_YEAR
check("year 0 at hour 0 and at the last hour of the year",
      S.rate_at(r, 0) == 3.81 and S.rate_at(r, Y - 1) == 3.81)
check("steps to year 1 at hour 8760", S.rate_at(r, Y) == 4.72)
check("last row held after the list ends", S.rate_at(r, 50 * Y) == 6.7)
check("checksum is deterministic", S.checksum(r) == S.checksum(S.load(f)))
check("checksum differs when one rate changes",
      S.checksum(r) != S.checksum([3.81, 4.72, 5.6, 6.34, 6.71]))
check("checksum tells the two shipped schedules apart", S.checksum(r) != S.checksum(r_su))
check("checksum is exact in float64", float(int(S.checksum(r))) == S.checksum(r))
check("bad header refused", refused("year,rate\n0,1\n"))
check("gap in year_offset refused", refused("year_offset,tg_so2_yr\n0,1\n2,1\n"))
check("negative rate refused", refused("year_offset,tg_so2_yr\n0,-1\n"))
check("empty schedule refused", refused("year_offset,tg_so2_yr\n"))

# per-site format (ARISE-SAI-1.5, 10-member mean)
fa = REPO / "inputs/injection/arise_sai15_mean10_2035-2070.csv"
check("total-rate files are not per-site", not S.is_per_site(f))
check("ARISE schedule is per-site", S.is_per_site(fa))
lats, ra = S.load_sites(fa)
check("ARISE sites are 30.6S, 15.6S, 15.6N, 30.6N", lats.tolist() == [-30.6, -15.6, 15.6, 30.6])
check("ARISE schedule has 36 years x 4 sites", ra.shape == (36, 4))
check("ARISE 2035 is 0.5205 at 15S and 15N only", ra[0].tolist() == [0.0, 0.5205, 0.5205, 0.0])
check("ARISE 2042 total is 3.80 Tg SO2/yr", round(float(ra[7].sum()), 2) == 3.80)
check("site rates step at hour 8760",
      S.site_rates_at(ra, Y - 1) == tuple(ra[0]) and S.site_rates_at(ra, Y) == tuple(ra[1]))
check("last site row held", S.site_rates_at(ra, 99 * Y) == tuple(ra[-1]))
check("site checksum differs when one site rate changes",
      S.checksum_sites(lats, ra) != S.checksum_sites(lats, ra + (np.arange(ra.size) == 5).reshape(ra.shape) * 1e-6))
check("site checksum differs when latitudes are swapped",
      S.checksum_sites(lats, ra) != S.checksum_sites(lats[::-1], ra))
check("per-site file refused by the total-rate loader", refused(fa.read_text()))
check("per-site: bad latitude refused",
      refused("year_offset,tg_so2_yr@95\n0,1\n", S.load_sites))
check("per-site: repeated latitude refused",
      refused("year_offset,tg_so2_yr@15,tg_so2_yr@15\n0,1,1\n", S.load_sites))
check("per-site: negative rate refused",
      refused("year_offset,tg_so2_yr@15,tg_so2_yr@-15\n0,1,-1\n", S.load_sites))
check("per-site: gap refused",
      refused("year_offset,tg_so2_yr@15\n0,1\n2,1\n", S.load_sites))

print("inj_schedule:", "OK" if not failed else f"{failed} FAILED")
sys.exit(1 if failed else 0)
