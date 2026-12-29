"""mtlib.py - small functions used by the notebooks: structure, geometry, SAC files, filter, moment tensor.
Coordinates of the moment tensor: 1 = north, 2 = east, 3 = down (Aki and Richards)."""
import glob, os
import numpy as np
from scipy.signal import butter, sosfilt, sosfiltfilt

# ------------------------------------------------ six basis moment tensors (Kikuchi and Kanamori, 1991)
BASIS = np.array([[[0, 1, 0], [1, 0, 0], [0, 0, 0]],        # M1  strike-slip
                  [[1, 0, 0], [0, -1, 0], [0, 0, 0]],       # M2  strike-slip (45 deg rotated)
                  [[0, 0, 0], [0, 0, 1], [0, 1, 0]],        # M3  vertical dip-slip
                  [[0, 0, 1], [0, 0, 0], [1, 0, 0]],        # M4  vertical dip-slip
                  [[-1, 0, 0], [0, 0, 0], [0, 0, 1]],       # M5  45 deg dip-slip
                  [[1, 0, 0], [0, 1, 0], [0, 0, 1]]], float)  # M6  explosion (volume change)
COMPS = ("Z", "N", "E")                                     # up, north, east


def read_structure(name):
    """Layers from top to bottom: thickness(km) Vp(km/s) Vs(km/s) density(g/cm3) Qp Qs; last line = half-space."""
    lay = [[float(x) for x in l.split()[:6]] for l in open(name) if l.strip() and not l.startswith("#")]
    return [(h * 1e3, a * 1e3, b * 1e3, r * 1e3, qp, qs) for h, a, b, r, qp, qs in lay]


def write_structure(name, text):
    """Save the text of a structure (lines: thickness Vp Vs density Qp Qs) as structures/name.txt and check it."""
    path = os.path.join("structures", name + ".txt")
    with open(path, "w") as f:
        f.write(text.strip("\n") + "\n")
    lay = read_structure(path)
    for i, (h, a, b, r, *_) in enumerate(lay):
        if not 1.5 < a / b < 3.0 or not 1500 <= r <= 4000 or (h <= 0) != (i == len(lay) - 1):
            print("check layer %d: Vp/Vs = %.2f, density = %.2f, thickness = %g km" % (i + 1, a / b, r / 1e3, h / 1e3))
    return path


def rigidity(layers, depth):
    """Rigidity (Pa) at a depth (km) of the layered structure.  At a boundary: the lower layer (as in the Green's functions)."""
    top = 0.0
    for i, l in enumerate(layers):
        if i == len(layers) - 1 or depth * 1e3 < top + l[0]:
            return l[3] * l[2] ** 2
        top += l[0]


def prem_rigidity(depth):
    """Rigidity (Pa) of PREM (Dziewonski and Anderson, 1981) at a depth (km), 3 - 770 km."""
    x = (6371.0 - depth) / 6371.0
    if depth < 15.0: vs, rho = 3.2, 2.6
    elif depth < 24.4: vs, rho = 3.9, 2.9
    elif depth < 220.0: vs, rho = 2.1519 + 2.3481 * x, 2.6910 + 0.6924 * x
    elif depth < 400.0: vs, rho = 8.9496 - 4.4597 * x, 7.1089 - 3.8045 * x
    elif depth < 600.0: vs, rho = 22.3512 - 18.5856 * x, 11.2494 - 8.0298 * x
    elif depth < 670.0: vs, rho = 9.9839 - 4.9324 * x, 5.3197 - 1.4836 * x
    else:
        vs = 22.3459 - 17.2473 * x - 2.0834 * x ** 2 + 0.9783 * x ** 3
        rho = 7.9565 - 6.4761 * x + 5.5283 * x ** 2 - 3.0807 * x ** 3
    return rho * 1e3 * (vs * 1e3) ** 2


# ------------------------------------------------ geometry on a sphere
def delta_azimuth(lat1, lon1, lat2, lon2):
    """Distance (km) and azimuth (deg, clockwise from north) from point 1 (epicenter) to point 2 (station)."""
    a, b = np.radians(90 - lat1), np.radians(90 - lat2)     # colatitudes L1, L2
    d = np.radians(lon2 - lon1)
    y = np.sin(b) * np.sin(d)
    x = np.cos(b) * np.sin(a) - np.sin(b) * np.cos(a) * np.cos(d)
    delta = np.arctan2(np.hypot(x, y), np.cos(a) * np.cos(b) + np.sin(a) * np.sin(b) * np.cos(d))
    return delta * 6371.0, np.degrees(np.arctan2(y, x)) % 360   # arctan2 keeps the quadrant


# ------------------------------------------------ SAC files (binary, evenly spaced)
def read_sac(name):
    """One SAC file with ObsPy -> header values that we need, and the record."""
    from obspy import read
    tr = read(name, format="SAC")[0]; s = tr.stats.sac
    h = dict(dt=tr.stats.delta, b=float(s.get("b", 0.0)), o=float(s.get("o", 0.0)), lat=float(s["stla"]), lon=float(s["stlo"]), npts=tr.stats.npts,
             sta=tr.stats.station, comp=tr.stats.channel)
    return h, tr.data.astype(float)


# ------------------------------------------------ processing of the waveforms (the same band-pass for the data and the Green's functions)
def bandpass(x, dt, band):
    """Causal Butterworth filter, 4 poles at each side.  band = (lowest, highest) frequency in Hz."""
    return sosfilt(butter(4, band, "bandpass", fs=1 / dt, output="sos"), x, axis=-1)


def bandpass_response(z, dt, band):
    """The same filter in the frequency domain: response at z = exp(i 2 pi f dt)."""
    h = 1.0
    for b0, b1, b2, a0, a1, a2 in butter(4, band, "bandpass", fs=1 / dt, output="sos"):
        h = h * (b0 + b1 / z + b2 / z ** 2) / (a0 + a1 / z + a2 / z ** 2)
    return h


def resample(x, t, t_new, antialias=True):
    """New sampling interval.  First remove the frequencies above the new Nyquist frequency (filter in both directions:
    no time shift), then take the values at the times t_new.
    Records near the source need this filter, because their short periods are strong.
    It is not necessary if the new values already show the wave (teleseismic body waves)."""
    old, new = t[1] - t[0], t_new[1] - t_new[0]
    if antialias and new > 1.5 * old:
        x = sosfiltfilt(butter(8, 0.8 * 0.5 / new, fs=1 / old, output="sos"), x)
    return np.interp(t_new, t, x)


def integrate(x, dt):
    """Velocity -> displacement (trapezoid rule, at the original sampling interval)."""
    return np.concatenate([[0.0], np.cumsum((x[1:] + x[:-1]) / 2) * dt])


# ------------------------------------------------ moment tensor <-> fault
def fault_from_vectors(n, d):
    """Strike, dip, rake (deg) from the unit normal n and the unit slip vector d."""
    if n[2] > 0:                       # the normal must point upward (n3 < 0): turn both vectors
        n, d = -n, -d
    dip = np.arccos(np.clip(-n[2], -1, 1))
    if np.sin(dip) < 1e-6:
        strike, rake = 0.0, np.arctan2(d[1], d[0])
    else:
        strike = np.arctan2(-n[0], n[1])
        rake = np.arctan2(-d[2] / np.sin(dip), d[0] * np.cos(strike) + d[1] * np.sin(strike))
    return np.degrees(strike) % 360, np.degrees(dip), np.degrees(rake)


def decompose(M):
    """Seismic moment, Mw, two fault planes, eps and double-couple percentage."""
    w, v = np.linalg.eigh(M)
    iso = np.trace(M) / 3
    dev = w - iso
    M0 = (dev[2] - dev[0]) / 2
    eps = -dev[1] / np.abs(dev).max()
    p, t = v[:, 0], v[:, 2]
    a, b = (t + p) / np.sqrt(2), (t - p) / np.sqrt(2)
    return dict(M0=M0, Mw=(np.log10(M0) - 9.1) / 1.5, planes=(fault_from_vectors(a, b), fault_from_vectors(b, a)),
                eps=eps, dc=100 * (1 - 2 * abs(eps)), iso=iso, T=t, P=p)


def mt_angle(A, B):
    """Difference of two mechanisms: 0 = same, 1 = no similarity, 2 = opposite (1 - normalized product)."""
    A = A - np.trace(A) / 3 * np.eye(3); B = B - np.trace(B) / 3 * np.eye(3)
    return 1 - np.sum(A * B) / np.sqrt(np.sum(A * A) * np.sum(B * B))
