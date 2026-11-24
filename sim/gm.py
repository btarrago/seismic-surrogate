"""Ground motion utilities: read PEER .AT2 files, resample, and compute intensity measures.

All accelerations are in g unless noted.
"""
import re
import numpy as np
from scipy.signal import resample_poly
from fractions import Fraction

G = 9.81  # m/s^2

# 50 log-spaced periods from 0.05 to 5 s (network inputs)
PERIODS = np.logspace(np.log10(0.05), np.log10(5.0), 50)


def read_at2(path):
    """Read a PEER NGA .AT2 file. Returns (acc_g, dt, header_lines)."""
    with open(path, "r", errors="ignore") as f:
        lines = f.readlines()
    header = [l.rstrip("\n") for l in lines[:4]]
    m = re.search(r"NPTS\s*=\s*(\d+)\s*,\s*DT\s*=\s*([0-9.Ee+-]+)", lines[3], re.I)
    if m is None:  # newer format: "  3348    0.0050    NPTS, DT"
        nums = re.findall(r"[0-9.Ee+-]+", lines[3])
        npts, dt = int(float(nums[0])), float(nums[1])
    else:
        npts, dt = int(m.group(1)), float(m.group(2))
    vals = np.array(" ".join(lines[4:]).split(), dtype=float)[:npts]
    return vals, dt, header


def resample(acc, dt, dt_new=0.02):
    """Anti-aliased resampling to a new time step."""
    if np.isclose(dt, dt_new):
        return acc.copy()
    frac = Fraction(dt / dt_new).limit_denominator(1000)
    return resample_poly(acc, frac.numerator, frac.denominator)


def fix_length(acc, n=3000, onset_frac=0.001):
    """Crop to start just before shaking (first exceedance of onset_frac*PGA), then pad/cut to n samples."""
    pga = np.max(np.abs(acc))
    idx = np.argmax(np.abs(acc) > onset_frac * pga)
    start = max(idx - 25, 0)  # keep ~0.5 s of lead-in at 50 Hz
    out = acc[start:start + n]
    if len(out) < n:
        out = np.pad(out, (0, n - len(out)))
    return out


def response_spectrum(acc, dt, periods=PERIODS, zeta=0.05):
    """5%-damped pseudo-acceleration spectrum (g) via exact piecewise-linear recurrence
    (Nigam-Jennings), vectorized over periods."""
    acc = np.asarray(acc, float)
    w = 2 * np.pi / np.asarray(periods)
    wd = w * np.sqrt(1 - zeta ** 2)
    e = np.exp(-zeta * w * dt)
    s, c = np.sin(wd * dt), np.cos(wd * dt)
    # Coefficients for displacement/velocity recurrence (Nigam & Jennings 1969)
    a11 = e * (zeta / np.sqrt(1 - zeta ** 2) * s + c)
    a12 = e / wd * s
    a21 = -w / np.sqrt(1 - zeta ** 2) * e * s
    a22 = e * (c - zeta / np.sqrt(1 - zeta ** 2) * s)
    t1 = (2 * zeta ** 2 - 1) / (w ** 2 * dt)
    t2 = zeta / w
    b11 = e * ((t1 + t2) * s / wd + (2 * zeta / (w ** 3 * dt) + 1 / w ** 2) * c) - 2 * zeta / (w ** 3 * dt)
    b12 = -e * (t1 * s / wd + 2 * zeta / (w ** 3 * dt) * c) - 1 / w ** 2 + 2 * zeta / (w ** 3 * dt)
    b21 = e * ((t1 + t2) * (c - zeta / np.sqrt(1 - zeta ** 2) * s)
               - (2 * zeta / (w ** 3 * dt) + 1 / w ** 2) * (wd * s + zeta * w * c)) + 1 / (w ** 2 * dt)
    b22 = -e * (t1 * (c - zeta / np.sqrt(1 - zeta ** 2) * s)
                - 2 * zeta / (w ** 3 * dt) * (wd * s + zeta * w * c)) - 1 / (w ** 2 * dt)
    # pad with zeros so the free-vibration peak after the record ends is captured
    acc = np.concatenate([acc, np.zeros(int(np.ceil(np.max(periods) / dt)))])
    p = -acc * G  # forcing per unit mass
    u = np.zeros_like(w)
    v = np.zeros_like(w)
    umax = np.zeros_like(w)
    for i in range(len(p) - 1):
        u, v = (a11 * u + a12 * v + b11 * p[i] + b12 * p[i + 1],
                a21 * u + a22 * v + b21 * p[i] + b22 * p[i + 1])
        np.maximum(umax, np.abs(u), out=umax)
    return umax * w ** 2 / G


def sa_avg(acc, dt, T1, n=10, lo=0.2, hi=3.0):
    """Geometric mean of Sa over n log-spaced periods from lo*T1 to hi*T1 (Eads et al. 2015 style)."""
    Ts = np.logspace(np.log10(lo * T1), np.log10(hi * T1), n)
    return float(np.exp(np.mean(np.log(response_spectrum(acc, dt, Ts)))))


def significant_duration(acc, dt, a=0.05, b=0.95):
    """D5-95 from the Arias intensity build-up (s)."""
    ia = np.cumsum(acc ** 2) * dt
    ia /= ia[-1]
    return float((np.argmax(ia >= b) - np.argmax(ia >= a)) * dt)
