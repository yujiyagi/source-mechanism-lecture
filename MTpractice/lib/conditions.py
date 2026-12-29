"""conditions.py - figures and tables that help you to decide the conditions of the inversion:
frequency band, velocity structure, sampling interval, velocity or displacement, and the errors of the data."""
import numpy as np
import matplotlib.pyplot as plt
from mtlib import *
from inversion import WAVES, NotDecided, Greens, prepare, solve, uncertainty, _shift
from errors import MODELS, VR_SHIFTED, SIGMA_T, VELOCITY, Errors, noise_power, covariance, wave_forms, time_covariance, shape_covariance, envelope

INK, BLUE, RED, OCHRE, GREEN, GREY = "#001734", "#2A5F94", "#C64110", "#C98A1B", "#2F7A57", "#8A94A8"
COLORS = (RED, BLUE, OCHRE, GREEN, INK)


# ------------------------------------------------ travel times
def first_arrival(layers, depth, x, phase="P"):
    """First arrival (s) of P or S at the distance x (km): direct wave (mean slowness) and head waves."""
    z, x, top, seg = depth * 1e3, x * 1e3, 0.0, []
    for l in layers:
        bot = top + l[0] if l[0] > 0 else 1e9
        seg.append((top, bot, l[1] if phase == "P" else l[2])); top = bot
    tt = sum((min(b, z) - a) / v for a, b, v in seg if a < z)
    best = np.hypot(x, z) / (z / tt)
    for k in range(1, len(seg)):
        zk, vk = seg[k][0], seg[k][2]
        if zk <= z or any(v >= vk for a, b, v in seg[:k]):
            continue
        q = [((b - a) + max(0.0, b - max(a, z)), v) for a, b, v in seg[:k]]          # down from the source, up to the surface
        best = min(best, x / vk + sum(h * np.sqrt(1 / v ** 2 - 1 / vk ** 2) for h, v in q))
    return best


def rotate(s):
    """Transverse component of the raw record."""
    a = np.radians(s["az"]); return -np.sin(a) * s["raw"]["N"] + np.cos(a) * s["raw"]["E"]


def plot_records(records, structures, depth, tmax=None):
    """All records, and the P- and S-waves enlarged.  structures: {"name": layers, ...}.  Lines: calculated arrival times.
    In the enlarged figures, time 0 is the arrival calculated with the first structure."""
    names = list(structures); first = structures[names[0]]; n = len(records)
    tmax = tmax or records[-1]["dist"] / 2.2 + 40
    fig, ax = plt.subplots(1, 3, figsize=(14, 0.5 * n + 1.8), sharey=True, gridspec_kw=dict(wspace=0.05, width_ratios=(1.5, 1, 1)))
    for i, s in enumerate(records):
        t, z, h = s["t"]["Z"], s["raw"]["Z"], rotate(s)
        q = (t > -20) & (t < tmax); ax[0].plot(t[q], 0.45 * z[q] / np.abs(z[q]).max() + i, color="k", lw=0.7)
        ax[0].text(tmax, i - 0.25, "%.0e m/s" % np.abs(z[q]).max(), ha="right", fontsize=8, color=GREY)
        for j, (x, ph, w) in enumerate(((z, "P", 10), (h, "S", 20))):
            t0 = first_arrival(first, depth, s["dist"], ph); a = ax[j + 1]
            q = (t > t0 - w) & (t < t0 + 1.5 * w); g = (t > t0 - w) & (t < t0 + 0.4 * w)
            a.plot(t[q] - t0, np.clip(0.4 * x[q] / np.abs(x[g]).max(), -0.48, 0.48) + i, color="k", lw=0.9)
            for k, name in enumerate(names):
                ta = first_arrival(structures[name], depth, s["dist"], ph)
                a.plot([ta - t0] * 2, [i - 0.42, i + 0.42], color=COLORS[k], lw=2.2, label="calculated: " + name if i == 0 and j == 0 else None)
                ax[0].plot([ta] * 2, [i - 0.42, i + 0.42], color=COLORS[k], lw=1.4)
            a.set_xlim(-w, 1.5 * w); a.set_xlabel("Time after the calculated %s-wave (s)" % ph)
    ax[0].set_yticks(range(n), ["%s  %.0f km  %.0f\N{DEGREE SIGN}" % (s["name"], s["dist"], s["az"]) for s in records]); ax[0].set_ylim(n - 0.4, -0.7); ax[0].set_xlim(-20, tmax)
    ax[0].set_xlabel("Time after the origin time (s)"); ax[0].set_title("Up"); ax[1].set_title("P-wave (up)"); ax[2].set_title("S-wave (transverse)")
    fig.legend(loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.0)); fig.subplots_adjust(top=1 - 0.75 / fig.get_figheight())
    return fig


def arrival_test(records, layers, depth, late, phase="P"):
    """late: {"station": seconds}, read from the enlarged figure: observed arrival - calculated arrival (+: the observed wave is late).
    A difference that grows with the distance shows an error of the velocity.  A constant difference shows an error of the origin time or the depth."""
    x = np.array([s["dist"] for s in records if s["name"] in late]); y = np.array([late[s["name"]] for s in records if s["name"] in late])
    if len(x) < 3:
        print("Read at least three stations at different distances."); return
    b, a = np.polyfit(x, y, 1); t = np.array([first_arrival(layers, depth, d, phase) for d in x]); v = np.polyfit(x, t, 1)[0]
    print("%s: observed - calculated = %+.2f s %+.2f s per 100 km" % (phase, a, 100 * b))
    print("   mean velocity along the paths: structure %.2f km/s, observation %.2f km/s  ->  the structure is %.1f%% %s" % (1 / v, 1 / (v + b), abs(100 * ((v + b) / v - 1)), "too fast" if b > 0 else "too slow"))


# ------------------------------------------------ frequency band
def expected_duration(mw):
    """Usual source duration (s): proportional to the cube root of the moment (about 5 s for Mw 6; it can be 2 times different)."""
    return 5.0 * 10 ** (0.5 * (mw - 6.0))


def fault_length(mw, strike_slip=False):
    """Usual length of the fault (km): stress drop 3 MPa, length = 2 x width (about 14 km for Mw 6; it can be 2 times different).
    strike_slip: a shallow strike-slip fault.  Its width stops at about 20 km, so a large earthquake is much longer
    (area from the moment: Irikura and Miyake for Mw 6.5 to 7.4, Murotani et al. for larger earthquakes; width 19.5 km)."""
    m0 = 10 ** (1.5 * mw + 9.1); L = np.sqrt(2 * np.pi) * (7 / 16 * m0 / 3e6) ** (1 / 3) / 1e3
    if not strike_slip or mw < 6.5: return L
    return max(L, (4.24e-11 * np.sqrt(m0 * 1e7) if mw < 7.4 else m0 * 1e-17) / 19.5)


def point_source(records, mw, band=None, length=None, vs=3.5, strike_slip=False):
    """Can we treat the source as a point source?  Two conditions, and both are necessary (L: length of the fault):
    distance > 2 L (all parts of the fault have a similar distance and direction), wavelength > 5 L (all parts arrive at a similar time).
    Inside these limits the waves of a moving rupture and of a point source differ by about 10%.  length: write it if you know it (km).
    strike_slip=True: a shallow strike-slip earthquake (much longer than other faults above Mw 7)."""
    L = fault_length(mw, strike_slip) if length is None else length; T = 5 * L / vs
    print("fault length L        %s %.0f km (Mw %.1f)" % ("about" if length is None else "", L, mw))
    near = ["%s (%.0f km)" % (s["name"], s["dist"]) for s in records if s["dist"] < 2 * L]
    print("distance > 2 L        %.0f km.   Too near: %s" % (2 * L, ", ".join(near) if near else "no station"))
    print("wavelength > 5 L      %.0f km, so the period must be longer than %.0f s (surface wave, %.1f km/s)" % (5 * L, T, vs))
    if band: print("your shortest period  %.0f s%s" % (1 / band[1], "   <-- too short: the source does not look like a point source" if 1 / band[1] < T else ""))


def spectra(records, length, comp="Z"):
    """Amplitude spectra (velocity) of the signal and of the noise before the earthquake, as a density: they can be compared."""
    f = np.geomspace(1 / 100, 1.0, 60); out = []
    for s in records:
        t, x, dt = s["t"][comp], s["raw"][comp], s["raw_dt"]; row = []
        for a, b in ((0, length), (t[0], -5)):
            y = x[(t >= a) & (t < b)]; y = (y - y.mean()) * np.hanning(len(y)); m = 8 * len(y); g = np.fft.rfftfreq(m, dt); p = np.abs(np.fft.rfft(y, m)) ** 2 * dt / np.sum(np.hanning(len(y)) ** 2)
            row.append(np.array([np.sqrt(np.mean(p[(g >= u / 1.15) & (g <= u * 1.15)])) if np.any((g >= u / 1.15) & (g <= u * 1.15)) else np.nan for u in f]))
        out.append(row)
    return f, np.array(out)


def plot_noise(records, length, mw, band=None, comp="Z"):
    """Signal / noise against the period.  Left limit (short periods): size of the source.  Right limit (long periods): noise."""
    f, S = spectra(records, length, comp); T = 1 / f; R = S[:, 0] / S[:, 1]; fig, ax = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw=dict(wspace=0.25))
    ax[0].loglog(T, np.nanmedian(S[:, 0], 0), color=INK, lw=2.2, label="earthquake"); ax[0].loglog(T, np.nanmedian(S[:, 1], 0), color=GREY, lw=2.2, label="noise before it")
    ax[0].set_ylabel("Velocity spectrum (m/s/$\\sqrt{Hz}$), median"); ax[0].legend(frameon=False)
    for r in R: ax[1].loglog(T, r, color=GREY, lw=0.8)
    ax[1].loglog(T, np.nanmedian(R, 0), color=INK, lw=2.5, label="median of the stations"); ax[1].axhline(3, color=RED, lw=1, ls="--"); ax[1].text(1.1, 3.3, "3", color=RED)
    ax[1].set_ylabel("Earthquake / noise"); ax[1].set_ylim(0.3, None); d = 5 * fault_length(mw) / 3.5
    for a in ax:
        a.axvline(d, color=OCHRE, lw=2, ls=":", label="point source, Mw %.1f: longer than %.0f s" % (mw, d))
        if band: a.axvspan(1 / band[1], 1 / band[0], color=BLUE, alpha=0.15, lw=0, label="your band")
        a.set_xlabel("Period (s)"); a.set_xlim(1, 100); a.set_xticks([1, 2, 5, 10, 20, 50, 100], ["1", "2", "5", "10", "20", "50", "100"]); a.minorticks_off()
    ax[1].legend(frameon=False, fontsize=9)
    print("Longest period with earthquake / noise > 3 (from the short-period side):")
    for s, r in zip(records, R):
        ok = r > 3; k = np.where(~ok & (T > 8))[0]; lim = T[k.max() + 1] if len(k) and k.max() + 1 < len(T) else (T[0] if not len(k) else np.nan)
        print("  %-6s %5.0f km   %s" % (s["name"], s["dist"], "100 s or longer" if not len(k) else "%.0f s" % lim))
    return fig


def path_error(records, band, error=0.03, vs=3.5):
    """How long is the path, in wavelengths of the surface wave?  An error of the velocity becomes an error of the time."""
    T = 1 / band[1]; print("shortest period %.0f s: wavelength about %.0f km.  Error of the velocity: %.0f%%" % (T, vs * T, 100 * error))
    print("%-6s %8s %14s %14s %22s" % ("sta", "dist km", "wavelengths", "time error s", "time error / period"))
    for s in records:
        e = s["dist"] / vs * error; print("%-6s %8.0f %14.1f %14.1f %22.2f%s" % (s["name"], s["dist"], s["dist"] / vs / T, e, e / T, "   <-- larger than 1/4" if e / T > 0.25 else ""))


# ------------------------------------------------ sampling interval
def plot_sampling(record, band, dts, length, wave="velocity", comp="Z"):
    """The same record with different sampling intervals, without and with the anti-alias filter, after the same band-pass filter."""
    fig, ax = plt.subplots(len(dts), 2, figsize=(13, 1.7 * len(dts) + 0.8), sharex=True, sharey=True, squeeze=False, gridspec_kw=dict(wspace=0.05, hspace=0.12))
    k = COMPS.index(comp); fine = prepare([record], band, max(0.1, record["raw_dt"]), length, wave)[0]["obs"][k]; tf = np.arange(len(fine)) * max(0.1, record["raw_dt"]); a = np.abs(fine).max()
    print("%6s %12s %26s %14s %14s" % ("dt s", "Nyquist Hz", "samples in shortest period", "error, no filter", "error, filter"))
    for i, dt in enumerate(dts):
        e = []
        for j, aa in enumerate((False, True)):
            if band[1] >= 0.5 / dt:
                ax[i, j].text(0.5, 0.5, "not possible: the band is above the Nyquist frequency", transform=ax[i, j].transAxes, ha="center", color=RED); e.append(np.nan); continue
            y = prepare([record], band, dt, length, wave, aa)[0]["obs"][k]; t = np.arange(len(y)) * dt; r = np.interp(t, tf, fine)
            e.append(np.sum((y - r) ** 2) / np.sum(r ** 2)); ax[i, j].plot(tf, fine / a, color=GREY, lw=2.5); ax[i, j].plot(t, y / a, "o-", color=RED, ms=3, lw=1)
            ax[i, j].text(0.99, 0.95, "error %.3f" % e[-1], transform=ax[i, j].transAxes, ha="right", va="top", color=RED)
        ax[i, 0].set_ylabel("dt = %g s" % dt); ax[i, 0].set_yticks([]); ax[i, 0].set_ylim(-1.5, 1.5)
        print("%6g %12.3f %26.1f %14.3f %14.3f" % (dt, 0.5 / dt, 1 / band[1] / dt, *e))
    ax[0, 0].set_title("Resampling → filter"); ax[0, 1].set_title("Filter → resampling"); [a_.set_xlabel("Time after the origin time (s)") for a_ in ax[-1]]
    fig.suptitle("%s, period %.0f to %.0f s   (grey: correct wave)" % (record["name"], 1 / band[1], 1 / band[0]), y=1.0, fontsize=11); return fig


# ------------------------------------------------ velocity or displacement
def plot_waves(record, band, dt, length, comp="Z"):
    """Velocity and displacement of the same record in the same band, and their spectra."""
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.8), gridspec_kw=dict(width_ratios=(1.6, 1), wspace=0.15)); k = COMPS.index(comp)
    for i, (w, c) in enumerate(zip(WAVES, (INK, RED))):
        y = prepare([record], band, dt, length, w)[0]["obs"][k]; t = np.arange(len(y)) * dt; ax[0].plot(t, y / np.abs(y).max() - 2.2 * i, color=c, lw=1.4)
        ax[0].text(0, 0.55 - 2.2 * i, w, color=c, weight="bold"); f = np.fft.rfftfreq(4 * len(y), dt); Y = np.abs(np.fft.rfft(y, 4 * len(y))); ax[1].loglog(1 / f[1:], Y[1:] / Y.max(), color=c, lw=2, label=w)
    ax[0].set_yticks([]); ax[0].set_xlabel("Time after the origin time (s)"); ax[1].set_xlabel("Period (s)"); ax[1].set_ylabel("Spectrum (max. = 1)"); ax[1].legend(frameon=False)
    ax[1].set_xlim(0.5 / band[1], 2 / band[0]); q = [v for v in (2, 5, 10, 20, 30, 50, 100, 200) if 0.5 / band[1] < v < 2 / band[0]]; ax[1].set_xticks(q, q); ax[1].minorticks_off(); ax[1].set_ylim(0.02, 1.3); ax[1].axvspan(1 / band[1], 1 / band[0], color=BLUE, alpha=0.12, lw=0); return fig


# ------------------------------------------------ errors of the data
def _median_noise(records):
    """Median power spectrum of the ground velocity before the earthquake (all stations and components)."""
    q = [noise_power(s, c) for s in records for c in COMPS]; lo, hi = max(f[0] for f, p in q), min(f[-1] for f, p in q); f = np.geomspace(lo, hi, 80)
    return f, np.exp(np.median([np.interp(np.log(f), np.log(g), np.log(np.maximum(p, 1e-300))) for g, p in q], 0))


def plot_noise_color(records, band, dt, length, comp="Z", station=0):
    """The noise before the earthquake as velocity and as displacement (the integral): time series, power spectrum, autocorrelation."""
    s = records[station]; t, x, d = s["t"][comp], s["raw"][comp], s["raw_dt"]; x = x[t < -5] - x[t < -5].mean(); t = t[t < -5]; y = np.concatenate([[0], np.cumsum((x[1:] + x[:-1]) / 2)]) * d; y = y - np.polyval(np.polyfit(t, y, 1), t)
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.9), gridspec_kw=dict(wspace=0.28, width_ratios=(1.3, 1, 1))); f, p = _median_noise(records); q = p / (2 * np.pi * f) ** 2; T = 1 / f; i = np.argmin(abs(T - 10))
    for k, (name, z, w, c) in enumerate((("velocity", x, p, INK), ("displacement", y, q, RED))):
        ax[0].plot(t, z / np.abs(z).max() - 2.3 * k, color=c, lw=0.6); ax[0].text(t[0], 1.05 - 2.3 * k, name, color=c, weight="bold")
        ax[1].loglog(T, w / w[i], color=c, lw=2.2, label=name); C = covariance(f, p, dt, int(length / dt), band, name); r = C[0] / C[0, 0]; m = int(60 / dt); ax[2].plot(np.arange(m) * dt, r[:m], color=c, lw=2, label=name)
    ax[0].set_yticks([]); ax[0].set_ylim(-3.5, 1.5); ax[0].set_xlabel("Time before the earthquake (s)"); ax[0].set_title("Noise of %s" % s["name"]); ax[1].set_xlim(1, 100); ax[1].set_xticks([1, 2, 5, 10, 20, 50, 100], ["1", "2", "5", "10", "20", "50", "100"]); ax[1].minorticks_off()
    ax[1].axvspan(1 / band[1], 1 / band[0], color=BLUE, alpha=0.15, lw=0); ax[1].axhline(1, color=GREY, ls=":", lw=1.5); ax[1].set_xlabel("Period (s)"); ax[1].set_title("Power (10 s = 1).  White: flat"); ax[1].legend(frameon=False)
    ax[2].axhline(0, color=GREY, lw=1); ax[2].plot([0], [1], "o", color="0.4", ms=8, label="white noise: only this point"); ax[2].set_xlabel("Difference of the time (s)"); ax[2].set_title("Correlation in your band"); ax[2].legend(frameon=False, fontsize=9)
    k = (f >= band[0]) & (f <= band[1]); a = np.polyfit(np.log(f[k]), np.log(p[k]), 1)[0]
    print("noise power in your band: velocity ~ f^%.1f, displacement ~ f^%.1f    (white: f^0, red: negative)" % (a, a - 2)); return fig


def plot_errors(record, band, dt, length, wave="velocity", sigma_t=SIGMA_T, vr=VR_SHIFTED, comp="Z"):
    """The three errors of one record.  Left: the observed wave, and the same wave moved by -2, -1, +1 and +2 standard deviations (time error).
    Middle: the envelope, and the observed wave with the shape error (one standard deviation).  Right: size of the three errors at each time."""
    s = prepare([record], band, dt, length, wave)[0]; k = COMPS.index(comp); y = s["obs"][k]; n = len(y); t = np.arange(n) * dt; a = np.abs(y).max() / 100; st = sigma_t * s["dist"] / VELOCITY
    time = np.sqrt(np.diag(time_covariance(s["obs"], s["az"], st, dt))[k * n:(k + 1) * n]); shape = np.sqrt(np.diag(shape_covariance(s["obs"], vr)))[k * n:(k + 1) * n]; noise = np.sqrt(covariance(*noise_power(s, comp), dt, n, band, wave)[0, 0])
    q = abs(t - t[np.argmax(np.abs(y))]) < 4 / band[1]; fig, ax = plt.subplots(1, 3, figsize=(14, 3.8), gridspec_kw=dict(wspace=0.22))
    for j, m in enumerate((-2, -1, 1, 2)): ax[0].plot(t, _move(y[None], m * st, dt)[0] / a, color=BLUE, lw=0.9, label="moved" if j == 0 else None)
    ax[0].plot(t, y / a, color=INK, lw=2, label="observed"); ax[0].set_ylabel("% of the largest value"); ax[0].set_title("Time error: moved by %.1f and %.1f s" % (st, 2 * st)); ax[0].legend(frameon=False)
    ax[1].fill_between(t, (y - shape) / a, (y + shape) / a, color=RED, alpha=0.3, lw=0, label="shape error"); ax[1].plot(t, envelope(s["obs"])[k] / a, color=GREY, ls="--", label="envelope"); ax[1].plot(t, y / a, color=INK, lw=2); ax[1].set_title("Shape error: %.2f x envelope" % np.sqrt((1 - vr) / 2)); ax[1].legend(frameon=False, fontsize=9)
    for x in ax[:2]: x.set_xlim(t[q][0], t[q][-1]); x.set_ylim(-140, 180)
    for e, c, name in ((time, BLUE, "time error"), (shape, RED, "shape error"), (np.full(n, noise), INK, "noise")): ax[2].plot(t, e / a, color=c, lw=2, label=name)
    ax[2].set_ylim(0, None); ax[2].set_xlim(0, t[-1]); ax[2].legend(frameon=False); ax[2].set_title("Size of the errors at each time"); [x.set_xlabel("Time after the origin time (s)") for x in ax]; fig.suptitle("%s, %.0f km, component %s" % (s["name"], s["dist"], comp), y=1.04, fontsize=11)
    print("time error:  %.1f%% x %.0f km / %.1f km/s = %.2f s;  largest %.0f%% of the wave" % (100 * sigma_t, s["dist"], VELOCITY, st, time.max() / a))
    print("shape error: sqrt((1 - %.2f) / 2) = %.2f x envelope;  largest %.0f%% of the wave" % (vr, np.sqrt((1 - vr) / 2), shape.max() / a)); print("noise:       measured before the earthquake;  %.1f%% of the wave" % (noise / a)); return fig


def plot_covariance(sta, number, band, dt, model=MODELS[1]):
    """The covariance matrix of one station (sta: prepared records, number: which station) next to its waves.
    One picture for each part of the matrix and one for the sum: 3 x 3 blocks (up, north, east), time against time.
    red: the errors at the two times have the same sign; blue: opposite sign.  The matrices are those of the program, written back to time."""
    s = sta[number]; o = s["obs"]; n = o.shape[1]; t = np.arange(3 * n) * dt; a = np.abs(o).max(); part = model.split("+"); part = part + [model] if len(part) > 1 else part
    fig = plt.figure(figsize=(4.6 * len(part), 4.9)); w = 0.80 / len(part)
    for j, p in enumerate(part):
        e = Errors(sta, band, dt, p); K = np.kron(np.eye(3), e.Q); C = K @ e.C[number] @ K.T / a ** 2; v = np.abs(C).max(); x = (j + 0.16) / len(part)
        ax = fig.add_axes([x, 0.10, w, 0.68]); ax.imshow(C, cmap="RdBu_r", vmin=-v, vmax=v, extent=(0, 3 * n * dt, 3 * n * dt, 0), aspect="auto", interpolation="nearest"); ax.set_yticks([]); ax.set_xticks([(k + 0.5) * n * dt for k in range(3)], ["Up", "North", "East"])
        for k in (1, 2): ax.axvline(k * n * dt, color=GREY, lw=0.8); ax.axhline(k * n * dt, color=GREY, lw=0.8)
        top = fig.add_axes([x, 0.79, w, 0.10]); top.plot(t, o.ravel(), color=INK, lw=1); top.set_xlim(0, t[-1]); top.axis("off"); top.set_title("%s: largest size %.1f%%" % (p if p != model or len(part) == 1 else "sum", 100 * np.sqrt(np.diag(C)).max()), fontsize=11)
        left = fig.add_axes([x - 0.10 / len(part), 0.10, 0.09 / len(part), 0.68]); left.plot(-o.ravel(), t, color=INK, lw=1); left.set_ylim(t[-1], 0); left.axis("off")
    fig.suptitle("%s, %.0f km: covariance matrix of the errors (size: %% of the largest wave)" % (s["name"], s["dist"]), y=1.0, fontsize=11); return fig


def error_experiment(records, layers, band, dt, length, M, depth, wave="velocity", shift=SIGMA_T, vr=VR_SHIFTED, number=100, seed=0):
    """An earthquake with a known answer, at the stations of your records: calculated waves with two random errors.
    time error:  the Rayleigh wave and the Love wave of each station come early or late (normal distribution; standard deviation 'shift' x travel time)
    shape error: a random wave with the size of the envelope of each component is added, so that only 'vr' of the record can be explained
    We solve it 'number' times with new random errors.  Depth and centroid time are fixed at the true values.
    real error: angle between the estimated and the true moment tensor (root mean square).  reported error: the angle that least squares gives."""
    rng = np.random.default_rng(seed); d = np.array([s["dist"] for s in records]); gf = Greens(layers, band, dt, length, d.min() - 3, d.max() + 3, wave); sta = prepare(records, band, dt, length, wave); lat, lon = _epicenter(sta); Q = wave_forms(sta[0]["obs"].shape[1], dt, band)
    m0 = np.linalg.lstsq(BASIS[:5].reshape(5, 9).T, M.reshape(9) / 1e18, rcond=None)[0]; da = np.array([delta_azimuth(lat, lon, s["lat"], s["lon"]) for s in sta]); y = np.einsum("q,sqct->sct", m0, gf(depth, da[:, 0], da[:, 1])[:, :5]); out = {k: [] for k in MODELS}
    root = [np.linalg.cholesky(S + 1e-9 * np.trace(S) * np.eye(len(S))) for S in (shape_covariance(u, vr, Q) for u in y)]
    for i in range(number):
        obs = []
        for s, u, a, S in zip(sta, y, np.radians(da[:, 1]), root):
            e = np.array([0, -np.sin(a), np.cos(a)]); love = e[:, None] * (e @ u); t = rng.normal(0, shift * s["dist"] / VELOCITY, 2)
            obs.append(dict(s, obs=_move(u - love, t[0], dt) + _move(love, t[1], dt) + (S @ rng.normal(size=len(S))).reshape(3, -1) @ Q.T))
        for k in MODELS:
            r = solve(obs, gf, lat, lon, depth, 0.0, Errors(obs, band, dt, k)); c = np.sum(r["M"] * M) / np.sqrt(np.sum(r["M"] ** 2) * np.sum(M ** 2)); out[k].append((np.degrees(np.arccos(np.clip(c, -1, 1))), uncertainty(r)[1], r["Mw"] - decompose(M)["Mw"]))
    print("time error %.1f%% of the travel time (%.1f to %.1f s), shape error for VR = %.0f%%\n%-18s %12s %16s %12s" % (100 * shift, shift * d.min() / VELOCITY, shift * d.max() / VELOCITY, 100 * vr, "ERROR", "real error", "reported error", "Mw - true"))
    for k, x in out.items(): x = np.array(x); print("%-18s %8.1f deg %12.1f deg %+12.2f" % (k, np.sqrt(np.mean(x[:, 0] ** 2)), np.sqrt(np.mean(x[:, 1] ** 2)), x[:, 2].mean()))


def _move(x, t, dt):
    return _shift(x, t, dt) if t >= 0 else _shift(x[:, ::-1], -t, dt)[:, ::-1]


def _epicenter(sta):
    """Epicenter from the distances and azimuths of the stations."""
    lat, lon = np.mean([s["lat"] for s in sta]), np.mean([s["lon"] for s in sta])
    for _ in range(20):
        q = np.array([delta_azimuth(lat, lon, s["lat"], s["lon"]) for s in sta]); a, b = np.radians(q[:, 1]), np.radians([s["az"] for s in sta]); d = np.array([s["dist"] for s in sta])
        lat += np.mean(q[:, 0] * np.cos(a) - d * np.cos(b)) / 111.19; lon += np.mean(q[:, 0] * np.sin(a) - d * np.sin(b)) / 111.19 / np.cos(np.radians(lat))
    return lat, lon


# ------------------------------------------------ all conditions together
def check_conditions(records, band, dt, wave, structure, length, mw=None, error=MODELS[1]):
    """Stops if a condition is not decided or not possible, and shows what your conditions mean."""
    for name, v, sec in (("BAND", band, "frequency band"), ("STRUCTURE", structure, "velocity structure"), ("DT", dt, "sampling interval"), ("WAVE", wave, "velocity or displacement"), ("ERROR", error, "errors of the data")):
        if v is None:
            raise NotDecided("%s is not decided yet. Go back to the section '%s'." % (name, sec))
    if wave not in WAVES: raise NotDecided('WAVE must be "displacement" or "velocity".')
    if error not in MODELS: raise NotDecided('ERROR must be "white" or "noise+time+shape".')
    if not 0 < band[0] < band[1]: raise NotDecided("BAND must be (lowest, highest) frequency in Hz, for example (0.02, 0.05).")
    if band[1] > 0.6 * 0.5 / dt:
        raise NotDecided("Not possible: the highest frequency %.3g Hz is too close to the Nyquist frequency %.3g Hz. Use a smaller DT." % (band[1], 0.5 / dt))
    d = max(s["dist"] for s in records); T1, T2 = 1 / band[1], 1 / band[0]
    print("period             %.0f to %.0f s   (wavelength of the surface wave: about %.0f to %.0f km)" % (T1, T2, 3.5 * T1, 3.5 * T2))
    print("sampling           %g s: %.0f values in the shortest period" % (dt, T1 / dt))
    print("number of data     %d values, but only %d independent ones (the wave forms that can pass the filter)" % (3 * len(records) * int(length / dt), 3 * len(records) * wave_forms(int(length / dt), dt, band).shape[1]))
    print("time window        %g s: the wave with 2.5 km/s arrives at %.0f km after %.0f s" % (length, d, d / 2.5))
    print("structure          %s" % structure); print("waveform           %s" % wave); print("errors             %s" % error)
    if error == "white": print("  <-- the time error and the shape error are not included")
    if length < d / 2.5 + T2 / 2: print("  <-- the window may be too short for the surface wave of the far stations")
    if mw is not None:
        L = fault_length(mw); near = [s["name"] for s in records if s["dist"] < 2 * L]
        print("point source       fault length about %.0f km for Mw %.1f: distance > %.0f km, period > %.0f s" % (L, mw, 2 * L, 5 * L / 3.5))
        if T1 < 5 * L / 3.5: print("  <-- the period is too short: the source may not be a point source (section 'frequency band')")
        if near: print("  <-- too near for a point source: " + ", ".join(near))
