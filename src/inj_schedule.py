"""Yearly SO2 injection schedule (INJ_SO2_SCHED_FILE).

Two CSV formats; '#' lines are comments, further columns are ignored.

- Total: columns year_offset, tg_so2_yr. Row k is the TOTAL SO2 release
  (Tg SO2/yr) in model year k, placed by INJ_LAT/INJ_MIRROR.
- Per site: columns year_offset, tg_so2_yr@<lat>, tg_so2_yr@<lat>, ... Row k is
  the SO2 release (Tg SO2/yr) at each site latitude (deg N) in model year k.

Model years are 365-day years counted from the run start (hour 0 = H0). Rates are
constant within a year (annual steps) and the last row holds after the list ends.

Kept out of coupling.py so CI can test it without a GPU or the input data.
"""
import zlib

import numpy as np

HOURS_PER_YEAR = 365 * 24
SITE_PREFIX = 'tg_so2_yr@'


def _rows(path):
    """Header and data rows of a schedule CSV, comments and blank lines dropped."""
    header, rows = None, []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            cols = [c.strip() for c in line.split(',')]
            if header is None:
                header = cols
            else:
                rows.append(cols)
    if header is None:
        raise SystemExit(f"{path}: no header")
    return header, rows


def _check(path, offs, rates):
    if not len(rates):
        raise SystemExit(f"{path}: no schedule rows")
    if offs != list(range(len(offs))):
        raise SystemExit(f"{path}: year_offset must run 0,1,2,... without gaps, got {offs}")
    if (rates < 0).any() or not np.isfinite(rates).all():
        raise SystemExit(f"{path}: rates must be finite and >= 0, got {rates.tolist()}")


def is_per_site(path):
    """True if the file is in the per-site format (second column tg_so2_yr@<lat>)."""
    header, _ = _rows(path)
    return len(header) > 1 and header[1].startswith(SITE_PREFIX)


def load(path):
    """Return the per-year total rates (Tg SO2/yr) as a float64 array."""
    header, rows = _rows(path)
    if header[:2] != ['year_offset', 'tg_so2_yr']:
        raise SystemExit(f"{path}: header must start with "
                         f"'year_offset,tg_so2_yr', got {','.join(header)!r}")
    offs = [int(c[0]) for c in rows]
    rates = np.asarray([float(c[1]) for c in rows], dtype=np.float64)
    _check(path, offs, rates)
    return rates


def load_sites(path):
    """Return (site latitudes in deg N, rates (n_years, n_sites) in Tg SO2/yr)."""
    header, rows = _rows(path)
    if header[0] != 'year_offset':
        raise SystemExit(f"{path}: header must start with 'year_offset', got {','.join(header)!r}")
    n = 0
    while 1 + n < len(header) and header[1 + n].startswith(SITE_PREFIX):
        n += 1
    if n == 0:
        raise SystemExit(f"{path}: no '{SITE_PREFIX}<lat>' columns after year_offset")
    try:
        lats = np.asarray([float(h[len(SITE_PREFIX):]) for h in header[1:1 + n]])
    except ValueError:
        raise SystemExit(f"{path}: site columns must be '{SITE_PREFIX}<lat in deg N>', "
                         f"got {header[1:1 + n]}")
    if (np.abs(lats) > 90).any() or len(set(lats.tolist())) != n:
        raise SystemExit(f"{path}: site latitudes must be distinct and within +-90, got {lats.tolist()}")
    offs = [int(c[0]) for c in rows]
    rates = np.asarray([[float(x) for x in c[1:1 + n]] for c in rows], dtype=np.float64)
    _check(path, offs, rates)
    return lats, rates


def checksum(rates):
    """CRC32 of the rates, exact in float64; stamped into INJ_CFG so a RESUME
    cannot continue under a different schedule."""
    return float(zlib.crc32(','.join(repr(float(r)) for r in rates).encode()))


def checksum_sites(lats, rates):
    """CRC32 of the site latitudes and the per-site rates (see checksum)."""
    text = (','.join(repr(float(x)) for x in lats) + ';'
            + ','.join(repr(float(r)) for r in np.ravel(rates)))
    return float(zlib.crc32(text.encode()))


def year_at(rates, hour):
    """Schedule row in force at model hour `hour` since the run start (last row held)."""
    return min(int(hour) // HOURS_PER_YEAR, len(rates) - 1)


def rate_at(rates, hour):
    """Total rate (Tg SO2/yr) in force at model hour `hour` since the run start."""
    return float(rates[year_at(rates, hour)])


def site_rates_at(rates, hour):
    """Per-site rates (Tg SO2/yr, tuple) in force at model hour `hour`."""
    return tuple(float(r) for r in rates[year_at(rates, hour)])
