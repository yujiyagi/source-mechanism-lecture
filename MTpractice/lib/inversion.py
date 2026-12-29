"""inversion.py - waveforms, Green's functions and moment tensor inversion with a search for the centroid.

read_records -> prepare (band, dt, wave) -> Greens (structure, the same band, dt, wave) -> search / solve"""
import glob, os
import numpy as np
from mtlib import *
from wavesyn import greens, combine, to_time
from errors import Errors, MODELS, VR_SHIFTED, SIGMA_T, _white

WAVES = ("displacement", "velocity")


def read_records(sacdir, epicenter, distance=(0, 1e9), exclude=()):
    """SAC files (ground velocity, response removed) -> list of stations.  Nothing is filtered here."""
    sta = {}
    for name in sorted(glob.glob(os.path.join(sacdir, "*.sac"))):
        h, x = read_sac(name)
        dist, az = delta_azimuth(*epicenter, h["lat"], h["lon"])
        if h["sta"] in exclude or not distance[0] <= dist <= distance[1]:
            continue
        t = h["b"] - h["o"] + np.arange(h["npts"]) * h["dt"]                       # time after the origin time
        x = x - x[t < 0].mean() if np.any(t < 0) else x - x.mean()                 # remove the offset before the P-wave
        s = sta.setdefault(h["sta"], dict(name=h["sta"], lat=h["lat"], lon=h["lon"], dist=float(dist), az=float(az), raw={}, t={}, raw_dt=h["dt"]))
        s["raw"][h["comp"][-1]] = x; s["t"][h["comp"][-1]] = t
    return sorted([s for s in sta.values() if set(s["raw"]) == set(COMPS)], key=lambda s: s["dist"])


class NotDecided(Exception):
    """Short message in the notebook, without the long list of the program lines."""
    def _render_traceback_(self):
        return ["STOP: " + str(self)]


def prepare(records, band, dt, length, wave="displacement", antialias=True):
    """Waveforms for the inversion: (integrate) -> new sampling interval dt -> band-pass filter.  New key 'obs': (Z N E, time)."""
    if band[1] >= 0.5 / dt:
        raise NotDecided("Not possible: the highest frequency %.3g Hz is above the Nyquist frequency %.3g Hz (DT = %g s). Use a smaller DT or a longer period." % (band[1], 0.5 / dt, dt))
    if wave not in WAVES:
        raise ValueError('wave must be "displacement" or "velocity"')
    n = int(round(length / dt)); out = []
    for s in records:
        obs = []
        for c in COMPS:
            t, x = s["t"][c], s["raw"][c]; x = integrate(x, s["raw_dt"]) if wave == "displacement" else x
            pre = int(max(0, -t[0]) // dt)                                          # start the filter before the origin time
            obs.append(bandpass(resample(x, t, np.arange(-pre, n) * dt, antialias), dt, band)[pre:])
        out.append(dict(s, obs=np.array(obs), wave=wave))                          # the raw record stays: we need the noise before the earthquake
    return out


class Greens:
    """Green's functions of M1-M6.  They are calculated once for each depth at a step of 'step' km in distance,
    and interpolated.  So we can move the epicenter freely without a new calculation."""

    def __init__(self, layers, band, dt, length, dmin, dmax, wave="displacement", step=2.5, stf=0.0):
        self.layers, self.band, self.dt, self.n, self.stf, self.wave = layers, band, dt, int(round(length / dt)), stf, wave
        self.r = np.arange(max(1.0, dmin - step), dmax + 2 * step, step); self.table = {}

    def _make(self, depth):
        npts = 2 ** int(np.ceil(np.log2(self.n)))
        L = 0.9e3 * (self.r[-1] + self.layers[-1][1] / 1e3 * npts * self.dt)
        g = greens(self.layers, depth * 1e3, self.r * 1e3, self.dt, npts, fmax=min(3 * self.band[1], 0.45 / self.dt), L=L, decay=12.0)
        # the azimuth is only in cos and sin: keep the coefficients of 1, cos(az), sin(az), cos(2az), sin(2az)
        ph = np.radians(np.arange(5) * 72.0)
        F = np.linalg.inv(np.stack([np.ones(5), np.cos(ph), np.sin(ph), np.cos(2 * ph), np.sin(2 * ph)], 1))
        T = np.zeros((len(self.r), 6, 5, 3, self.n))
        for q, M in enumerate(BASIS):
            u = np.array([to_time(combine(g["G"], M, np.full(len(self.r), np.degrees(a))), g,
                                  stf=("triangle", self.stf) if self.stf > 0 else None, velocity=self.wave == "velocity",
                                  response=lambda z: bandpass_response(z, self.dt, self.band))[1] for a in ph])       # band-pass filter in the frequency domain
            T[:, q] = np.moveaxis(np.tensordot(F, u[..., :self.n], 1), 0, 1)
        return T * 1e18                                          # for 1e18 N m

    def __call__(self, depth, dist, az):
        """(station, basis 6, component Z N E, time)"""
        if depth not in self.table:
            self.table[depth] = self._make(depth)
        T = self.table[depth]; a = np.radians(np.asarray(az)); x = (np.asarray(dist) - self.r[0]) / (self.r[1] - self.r[0])
        i = np.clip(x.astype(int), 0, len(self.r) - 2); w = (x - i)[:, None, None, None, None]
        c = np.stack([np.ones_like(a), np.cos(a), np.sin(a), np.cos(2 * a), np.sin(2 * a)], 1)
        u = np.einsum("sk,sqkct->sqct", c, (1 - w) * T[i] + w * T[i + 1])
        ca, sa = np.cos(a)[:, None, None], np.sin(a)[:, None, None]
        return np.stack([u[:, :, 0], u[:, :, 1] * ca - u[:, :, 2] * sa, u[:, :, 1] * sa + u[:, :, 2] * ca], 2)


def _shift(x, s, dt):
    """Delay by s seconds (any value: phase shift in the frequency domain)."""
    n = x.shape[-1]; f = np.fft.rfftfreq(2 * n, dt)
    return np.fft.irfft(np.fft.rfft(x, 2 * n) * np.exp(-2j * np.pi * f * s), 2 * n)[..., :n]


def solve(sta, gf, lat, lon, depth, time, err, ncomp=5, count=None, unknowns=None):
    """Least squares for one centroid, with the covariance matrix of the errors 'err' (see errors.py).
    Returns dict(m, M, cov (covariance of m), D, D_null, N, unknowns, distance, VR, syn, dist, az, ...decompose()).
    D        = sqrt(r' C^-1 r): Mahalanobis distance of the residual r = observed - calculated.  D_null: the same for the records themselves (no earthquake)
    distance = D / sqrt(N - P): about 1 if the residual is as large as the assumed errors.  N: number of independent values, P: number of unknowns
    VR       = 1 - D^2 / D_null^2: variance reduction.  With white errors it is the usual variance reduction.  With the shape error, 80 to 90% is already very good
    count: how many times each station is used (bootstrap).  unknowns: P (default: only the tensor)."""
    da = np.array([delta_azimuth(lat, lon, s["lat"], s["lon"]) for s in sta]); obs = np.stack([s["obs"] for s in sta])
    G = _shift(gf(depth, da[:, 0], da[:, 1])[:, :ncomp], time, gf.dt); c = np.ones(len(sta)) if count is None else np.asarray(count, float)
    A, d = err.apply(G), err.apply(obs)                                              # values divided by their errors
    H = np.einsum("s,sqt,spt->qp", c, A, A); m = np.linalg.solve(H, np.einsum("s,sqt,st->q", c, A, d)); r = d - np.einsum("sqt,q->st", A, m)
    d2, n2 = np.sum(r * r, 1), np.sum(d * d, 1); D2, D02 = c @ d2, c @ n2; N, P = c.sum() * d.shape[1], unknowns or ncomp; dis = np.sqrt(D2 / (N - P))
    M = np.tensordot(m, BASIS[:ncomp], 1) * 1e18; cov = np.linalg.inv(H) * max(1.0, dis ** 2)       # if the distance is larger than 1, the errors are larger too
    return dict(lat=lat, lon=lon, depth=depth, time=time, model=err.model, D=np.sqrt(D2), D_null=np.sqrt(D02), N=int(N), unknowns=P, distance=dis, VR=1 - D2 / D02, m=m, cov=cov, M=M,
                station_distance=np.sqrt(d2 / d.shape[1]), station_VR=1 - d2 / n2, dist=da[:, 0], az=da[:, 1], syn=np.einsum("sqct,q->sct", G, m), **decompose(M))


def depth_information(sta, gf, lat, lon, depths, times, err):
    """Which wave decides the depth?  Smallest D / sqrt(number of values) at each depth, for four cases:
    "both waves"             one moment tensor explains all components (the same as search())
    "both, ratio not used"   the same, but the size of the transverse component (Love wave) can change freely
    "only Rayleigh"          only the up and radial components
    "only Love"              only the transverse component"""
    da = np.array([delta_azimuth(lat, lon, s["lat"], s["lon"]) for s in sta]); size = np.exp(np.linspace(np.log(0.25), np.log(4), 33))
    obs = np.stack([s["obs"] for s in sta]); case = ("both waves", "both, ratio not used", "only Rayleigh", "only Love"); out = {k: np.full(len(depths), np.inf) for k in case}
    Q, k = err.Q, err.k; W, T = [], []                                               # W: for (all, Rayleigh, Love), in the components up, radial, transverse
    for C, az in zip(err.C, np.radians(da[:, 1])):
        T.append(np.array([[1, 0, 0], [0, np.cos(az), np.sin(az)], [0, -np.sin(az), np.cos(az)]])); R = np.kron(T[-1], np.eye(k)); C = R @ C @ R.T
        W.append([_white(C), _white(C[:2 * k, :2 * k]), _white(C[2 * k:, 2 * k:])])
    T = np.array(T); part = (slice(0, 3), slice(0, 2), slice(2, 3))

    def apply(X, j):                                                                # X (station, ..., 3, k)
        X = X[..., part[j], :]; X = X.reshape(X.shape[:-2] + (-1,)); return np.stack([x @ w[j].T for x, w in zip(X, W)])
    D = np.einsum("sab,sbt->sat", T, obs) @ Q; d = [apply(D, j) for j in range(3)]

    def left(N, b, dd):                                                             # what remains after the least squares
        e, U = np.linalg.eigh(N); y = U.T @ b; ok = e > 1e-6 * e[-1]; return dd - np.sum(y[ok] ** 2 / e[ok])
    for i, z in enumerate(depths):
        G = np.einsum("sab,sqbt->sqat", T, gf(z, da[:, 0], da[:, 1])[:, :5])
        for t in times:
            g = _shift(G, t, gf.dt) @ Q; L = g.copy(); L[:, :, :2] = 0; A, B = apply(g - L, 0), apply(L, 0); v = []
            for x in (1.0, *size):
                Y = A + x * B; v.append(left(np.einsum("sqt,spt->qp", Y, Y), np.einsum("sqt,st->q", Y, d[0]), np.sum(d[0] ** 2)))
            new = [v[0] / d[0].size, min(v) / d[0].size]
            for j in (1, 2):
                Y = apply(g, j); new.append(left(np.einsum("sqt,spt->qp", Y, Y), np.einsum("sqt,st->q", Y, d[j]), np.sum(d[j] ** 2)) / d[j].size)
            for n, v in zip(case, new): out[n][i] = min(out[n][i], np.sqrt(max(v, 0)))
    return out


def _grid(sta, gf, lats, lons, depths, times, err, ncomp, C):
    """D^2 at all points: [depth, lat, lon, time].  C: number of times each station is used, (bootstrap, station)."""
    n, nt = gf.n, len(times); d = err.apply(np.stack([s["obs"] for s in sta])); dd = np.sum(d * d, 1); V = np.full((len(depths), len(lats), len(lons), nt), np.nan)
    f = np.fft.rfftfreq(2 * n, gf.dt)                                                # delay of each centroid time and projection on the columns of Q, as one matrix
    S = np.fft.irfft(np.fft.rfft(np.eye(n), 2 * n)[:, :, None] * np.exp(-2j * np.pi * np.outer(f, times)), 2 * n, axis=1)[:, :n]        # (time, new time, delay)
    S = np.einsum("abt,bk->akt", S, err.Q).reshape(n, -1)
    best, arg = np.full(len(C), np.inf), np.zeros((len(C), 4))
    for a, z in enumerate(depths):
        for b, la in enumerate(lats):
            for c, lo in enumerate(lons):
                da = np.array([delta_azimuth(la, lo, s["lat"], s["lon"]) for s in sta]); G = gf(z, da[:, 0], da[:, 1])[:, :ncomp]
                Y = (G @ S).reshape(len(sta), ncomp, 3, err.k, nt).reshape(len(sta), ncomp, -1, nt)
                Y = np.stack([np.einsum("ij,qjt->qit", W, y, optimize=True) for W, y in zip(err.W, Y)])
                N = np.einsum("sqit,spit->sqpt", Y, Y, optimize=True); B = np.einsum("sqit,si->sqt", Y, d, optimize=True)
                P, R = np.einsum("bs,sqpt->bqpt", C, N), np.einsum("bs,sqt->bqt", C, B)
                x = np.linalg.solve(np.moveaxis(P, 3, 1), np.moveaxis(R, 2, 1)[..., None])[..., 0]
                e = (C @ dd)[:, None] - np.einsum("btq,bqt->bt", x, R); V[a, b, c] = e[0]; j = e.argmin(1); e = e[np.arange(len(C)), j]; new = e < best
                best[new] = e[new]; arg[new] = np.stack([np.full(len(C), z), np.full(len(C), la), np.full(len(C), lo), np.asarray(times)[j]], 1)[new]
    return V, arg


def search(sta, gf, lats, lons, depths, times, err, ncomp=5, progress=True, bootstrap=0, seed=0):
    """Grid search: least squares at every point, and the point with the smallest Mahalanobis distance is the centroid.
    Returns the distance D / sqrt(N - P) as an array [depth, lat, lon, time] and the best solution.
    bootstrap = 100: repeat with 100 sets of randomly chosen stations; the solutions are in the key 'boot'."""
    times = np.asarray(times, float); C = np.ones((1, len(sta))); P = ncomp + sum(len(x) > 1 for x in (lats, lons, depths, times))
    if bootstrap:
        C = np.vstack([C, np.random.default_rng(seed).multinomial(len(sta), np.ones(len(sta)) / len(sta), bootstrap).astype(float)])
    V, arg = _grid(sta, gf, lats, lons, depths, times, err, ncomp, C); r = [solve(sta, gf, q[1], q[2], q[0], q[3], err, ncomp, count=c, unknowns=P) for q, c in zip(arg, C)]
    V = np.sqrt(np.maximum(V, 0) / (r[0]["N"] - P))
    if progress:
        for z, v in zip(depths, V): print("depth %5.1f km   smallest distance %.2f" % (z, v.min()))
    if bootstrap: r[0]["boot"] = r[1:]
    return V, r[0]


def uncertainty(r, number=400, seed=0):
    """Standard errors that come from the covariance matrix of m: Mw, and the angle (degrees) between the moment tensors.
    The centroid is fixed, and errors that are not in C are not included (for example an error that is common to all stations): the real error is usually larger."""
    m = np.random.default_rng(seed).multivariate_normal(r["m"], r["cov"], number); M = np.tensordot(m, BASIS[:m.shape[1]], 1)
    mw = np.array([decompose(x * 1e18)["Mw"] for x in M]); c = np.einsum("aij,ij->a", M, r["M"]) / np.sqrt(np.einsum("aij,aij->a", M, M) * np.sum(r["M"] ** 2))
    return float(mw.std()), float(np.degrees(np.sqrt(np.mean(np.arccos(np.clip(c, -1, 1)) ** 2))))


def time_shifts(sta, r, dt, maxshift):
    """For each station, the time shift (s) of the synthetic waveform that fits best (+: the observed wave is late)."""
    out = []; lag = np.arange(-maxshift, maxshift + 1e-9, 0.1)
    for s, y in zip(sta, r["syn"]):
        n = y.shape[1]; f = np.fft.rfftfreq(2 * n, dt); X = np.sum(np.fft.rfft(s["obs"], 2 * n) * np.conj(np.fft.rfft(y, 2 * n)), 0)
        cc = (np.exp(2j * np.pi * np.outer(lag, f)) @ (X * np.where((f == 0) | (f == f[-1]), 1, 2))).real; out.append(lag[np.argmax(cc)])
    return np.array(out)


def station_table(sta, r, dt, maxshift=8):
    """Fit of each station.  distance and VR: the same two numbers as for all stations.  shift: time that fits best (+: the observed wave is late).
    ratio: observed / calculated amplitude.  similarity: correlation of the two waves after the time shift (1: same shape, -1: upside down)."""
    print("%-6s %6s %5s | %8s %6s | %8s %7s %11s" % ("sta", "dist", "az", "distance", "VR", "shift s", "ratio", "similarity")); lag = time_shifts(sta, r, dt, maxshift)
    for i, (s, y) in enumerate(zip(sta, r["syn"])):
        o = s["obs"]; z = _shift(y, lag[i], dt) if lag[i] >= 0 else _shift(y[:, ::-1], -lag[i], dt)[:, ::-1]; c = np.sum(o * z) / np.sqrt(np.sum(o * o) * np.sum(z * z))
        print("%-6s %6.0f %5.0f | %8.1f %5.0f%% | %+8.1f %7.2f %11.2f" % (s["name"], r["dist"][i], r["az"][i], r["station_distance"][i], 100 * r["station_VR"][i], lag[i], np.sqrt(np.sum(o ** 2) / np.sum(y ** 2)), c))


def correct(records, gain={}, clock={}):
    """Correct a record when you know the reason.  gain: {"PR01": 0.5} multiplies the record; -1 turns it upside down.
    clock: {"PR02": -3.0} moves the record by -3 s."""
    out = []
    for s in records:
        s = dict(s, raw={c: x * gain.get(s["name"], 1.0) for c, x in s["raw"].items()}, t={c: t + clock.get(s["name"], 0.0) for c, t in s["t"].items()}); out.append(s)
    return out


def show(r, name=""):
    """One line with the result.  distance: D / sqrt(N - P), about 1 or less is good.  VR: variance reduction, 80 to 90% is very good (white errors: near 100%)."""
    print("%-24s distance %5.2f  VR %3.0f%% | Mw %.2f | %3.0f/%2.0f/%4.0f or %3.0f/%2.0f/%4.0f | DC %3.0f%% | depth %4.1f km  time %+5.1f s  lat %.2f lon %.2f"
          % (name, r["distance"], 100 * r["VR"], r["Mw"], *r["planes"][0], *r["planes"][1], r["dc"], r["depth"], r["time"], r["lat"], r["lon"]))


def linearized(sta, gf, lat, lon, depth, time, err, iterations=8, damping=0.02, progress=True):
    """Moment tensor and centroid by linearized inversion (the idea of the Global CMT).
    The waveform is not linear in the centroid, so we use small changes from the present point and repeat:
    d - s = sum G dm + (ds/dlat) dlat + (ds/dlon) dlon + (ds/dz) dz + (ds/dt) dt   (5 + 4 unknowns)
    The covariance matrix is the same as for the grid search."""
    kmlat, kmlon = 1 / 111.19, 1 / (111.19 * np.cos(np.radians(lat)))
    def syn(la, lo, z, t, m):
        da = np.array([delta_azimuth(la, lo, s["lat"], s["lon"]) for s in sta])
        return err.apply(np.einsum("sqct,q->sct", _shift(gf(z, da[:, 0], da[:, 1])[:, :5], t, gf.dt), m)).ravel()
    d = err.apply(np.stack([s["obs"] for s in sta])).ravel(); path = []
    r = solve(sta, gf, lat, lon, depth, time, err, unknowns=9)
    for it in range(iterations + 1):
        path.append(r)
        if progress:
            print("%d: lat %7.3f  lon %8.3f  depth %5.1f km  time %5.1f s  distance %.2f  VR %3.0f%%" % (it, r["lat"], r["lon"], r["depth"], r["time"], r["distance"], 100 * r["VR"]))
        if it == iterations or (it > 1 and abs(path[-2]["distance"] - r["distance"]) < 1.5e-3 * r["distance"]):
            break
        p = np.array([r["lat"], r["lon"], r["depth"], r["time"]]); h = np.array([2 * kmlat, 2 * kmlon, 1.0, 0.5]); m = r["m"]
        D = np.stack([(syn(*(p + h * e), m) - syn(*(p - h * e), m)) / 2 for e in np.eye(4)], 1)      # change for a step h
        G = np.stack([syn(*p, e) for e in np.eye(5)], 1); A = np.hstack([G, D]); q = d - G @ m
        size = np.sum(D * D, 0).max(); N = A.T @ A; N[range(5, 9), range(5, 9)] += damping * size     # damping: keep the step small
        dp = np.clip(np.linalg.solve(N, A.T @ q)[5:], -5, 5) * h                                      # at most 10 km, 5 km, 2.5 s
        new = p + dp; new[2] = float(np.clip(round(new[2]), 2, 100))     # 1 km step: the tables are used again
        r = solve(sta, gf, *new, err, unknowns=9)
    return path


def check_records(sta):
    """Table of the records before the inversion.  Amplitude is compared with the median of the stations at similar distance."""
    a = np.array([np.abs(s["obs"]).max(1) for s in sta]); d = np.array([s["dist"] for s in sta])
    trend = np.median(a.max(1) * d); print("%-6s %7s %6s %10s %10s %10s   %s" % ("sta", "dist", "az", "max up", "max north", "max east", "amplitude / usual"))
    for s, x in zip(sta, a):
        q = x.max() * s["dist"] / trend; flag = "  <-- check" if not 0.25 < q < 4 else "  <-- check one component" if x.min() < 0.01 * x.max() else ""
        print("%-6s %7.0f %6.0f %10.1e %10.1e %10.1e   %8.2g%s" % (s["name"], s["dist"], s["az"], *x, q, flag))
