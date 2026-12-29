"""mtplot.py - focal mechanism diagram (lower hemisphere, equal-area projection) and figures of the results."""
import numpy as np
from mtlib import decompose


def beachball(ax, M, color="#2A5F94", axes=True, n=301):
    x, y = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n))   # x: east, y: north
    r = np.hypot(x, y); inside = r <= 1
    i = 2 * np.arcsin(np.clip(r, 0, 1) / np.sqrt(2)); az = np.arctan2(x, y)   # r = sqrt(2) sin(i/2)
    g = np.stack([np.sin(i) * np.cos(az), np.sin(i) * np.sin(az), np.cos(i)])
    amp = np.einsum("iab,ij,jab->ab", g, M / np.abs(M).max(), g)      # P-wave radiation pattern
    ax.contourf(x, y, np.where(inside, amp, np.nan), [0, 1e9], colors=[color])
    ax.contour(x, y, np.where(inside, amp, np.nan), [0], colors="k", linewidths=0.8)
    t = np.linspace(0, 2 * np.pi, 361); ax.plot(np.sin(t), np.cos(t), "k", lw=1.2)
    if axes:
        d = decompose(M)
        for k, c in (("P", "k"), ("T", "w")):
            v = d[k] if d[k][2] >= 0 else -d[k]
            s = np.sqrt(2) * np.sin(np.arccos(np.clip(v[2], -1, 1)) / 2); a = np.arctan2(v[1], v[0])
            ax.text(s * np.sin(a), s * np.cos(a), k, color=c, ha="center", va="center", fontsize=13, weight="bold")
    ax.set_xlim(-1.05, 1.05); ax.set_ylim(-1.05, 1.05); ax.set_aspect("equal"); ax.axis("off"); ax.patch.set_alpha(0)


# ------------------------------------------------ figures of the results
def plot_waveforms(sta, r, dt, title=""):
    """Observed (black) and synthetic (orange) waveforms; r: result of solve() or search()."""
    import matplotlib.pyplot as plt
    n = len(sta); fig, ax = plt.subplots(n, 3, figsize=(10, 0.62 * n + 1.2), sharex=True, squeeze=False, gridspec_kw=dict(hspace=0.1, wspace=0.05))
    for i, (s, y) in enumerate(zip(sta, r["syn"])):
        a = np.abs(s["obs"]).max(); t = np.arange(y.shape[1]) * dt
        for c in range(3):
            q = ax[i, c]; q.plot(t, s["obs"][c] / a, "k", lw=1.1); q.plot(t, y[c] / a, color="#C64110", lw=1.1)
            q.set_ylim(-1.3, 1.3); q.set_yticks([]); q.set_xlim(0, t[-1]); [q.spines[k].set_visible(False) for k in ("top", "right", "left")]
            if i == 0: q.set_title(("Up", "North", "East")[c], fontsize=11)
        ax[i, 0].set_ylabel("%s\n%.0f km %.0f\N{DEGREE SIGN}" % (s["name"], r["dist"][i], r["az"][i]), rotation=0, ha="right", va="center", fontsize=9)
        ax[i, 2].text(1, 0.98, "%.1f, %.0f%%" % (r["station_distance"][i], 100 * r["station_VR"][i]), transform=ax[i, 2].transAxes, ha="right", va="top", fontsize=8, color="0.35")
    ax[-1, 1].set_xlabel("Time after the origin time (s)"); fig.suptitle(title + "distance %.2f, VR %.0f%%   (black: observed, orange: synthetic)" % (r["distance"], 100 * r["VR"]), fontsize=11, y=1 - 0.15 / fig.get_figheight(), va="top"); fig.subplots_adjust(top=1 - 0.7 / fig.get_figheight(), bottom=0.5 / fig.get_figheight())
    return fig


def plot_search(V, r, lats, lons, depths, times, solutions=(), hypocenter=None, mechanisms=None, sta=()):
    """Misfit against depth, centroid time and place."""
    label = "Distance D / $\\sqrt{N - P}$"
    import matplotlib.pyplot as plt
    a, b, c, e = np.unravel_index(np.argmin(V), V.shape); depths = np.asarray(depths, float)
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.4), gridspec_kw=dict(wspace=0.3))
    v = V.min((1, 2, 3)); ax[0].plot(depths, v, "-", color="0.5", zorder=1); ax[0].set_xlabel("Centroid depth (km)"); ax[0].set_ylabel(label)
    dy = max(v.max() - v.min(), 0.01); dx = depths.max() - depths.min() or 1.0
    ax[0].set_ylim(v.min() - 0.2 * dy, v.max() + 0.35 * dy); ax[0].set_xlim(depths.min() - 0.08 * dx, depths.max() + 0.08 * dx)
    if mechanisms is None:
        ax[0].plot(depths, v, "o", color="0.3")
    else:
        for i, (z, y, M) in enumerate(zip(depths, v, mechanisms)):
            q = ax[0].inset_axes([z - 0.045 * dx, y - 0.09 * dy, 0.09 * dx, 0.18 * dy], transform=ax[0].transData, zorder=3)
            beachball(q, M, color="#C64110" if i == a else "0.35", axes=False, n=121)
    ax[1].plot(times, V.min((0, 1, 2)), color="#2A5F94"); ax[1].plot(times[e], V.min(), "o", color="#C64110")
    ax[1].set_xlabel("Centroid time - origin time (s)"); ax[1].set_ylabel(label)
    m = V.min((0, 3)); q = ax[2].pcolormesh(lons, lats, m, cmap="viridis_r", shading="nearest"); fig.colorbar(q, ax=ax[2], label=label)
    if "boot" in r:
        j = np.random.default_rng(0).normal(0, 0.12, (2, len(r["boot"])))
        ax[2].plot([x["lon"] for x in r["boot"]] + j[0] * (lons[1] - lons[0]), [x["lat"] for x in r["boot"]] + j[1] * (lats[1] - lats[0]), "o", color="w", mec="k", mew=0.5, ms=4, label="bootstrap")
    ax[2].plot(r["lon"], r["lat"], "*", color="#C64110", mec="w", ms=17, label="this study")
    if hypocenter is not None: ax[2].plot(hypocenter[1], hypocenter[0], "x", color="k", ms=10, mew=2.5, label="hypocenter")
    for s, k in zip(solutions, "sD^v"): ax[2].plot(s["lon"], s["lat"], k, color="w", mec="k", ms=9, label=s["name"])
    ax[2].set_xlim(lons[0] - 0.5 * (lons[1] - lons[0]), lons[-1] + 0.5 * (lons[1] - lons[0])); ax[2].set_ylim(lats[0] - 0.5 * (lats[1] - lats[0]), lats[-1] + 0.5 * (lats[1] - lats[0]))
    ax[2].set_aspect(1 / np.cos(np.radians(np.mean(lats)))); ax[2].set_xlabel("Longitude"); ax[2].set_ylabel("Latitude")
    ax[2].legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=9, frameon=False)
    return fig


def plot_stations(sta, epicenter):
    """Stations around the epicenter (direction and distance)."""
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(5, 5)); ax = fig.add_subplot(projection="polar"); ax.set_theta_zero_location("N"); ax.set_theta_direction(-1)
    a = np.radians([s["az"] for s in sta]); d = [s["dist"] for s in sta]; ax.plot(a, d, "^", color="#2A5F94", ms=9); ax.plot(0, 0, "*", color="#C64110", ms=16)
    for s, x, y in zip(sta, a, d): ax.annotate(s["name"], (x, y), xytext=(5, 4), textcoords="offset points", fontsize=8)
    ax.set_title("Stations: direction and distance (km)", fontsize=11); return fig


def plot_shifts(sta, shift):
    """Time shift of each station against the distance.  +: the observed wave is later than the calculated one."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 3.6)); d = [s["dist"] for s in sta]; ax.axhline(0, color="0.7", lw=0.8); ax.plot(d, shift, "o", color="#C64110", ms=9)
    for s, x, y in zip(sta, d, shift): ax.annotate(s["name"], (x, y), xytext=(6, 5), textcoords="offset points", fontsize=9)
    ax.set_xlim(0, max(d) * 1.15); ax.margins(y=0.15); ax.set_xlabel("Distance (km)"); ax.set_ylabel("Observed - calculated (s)"); return fig


def plot_depth(depths, V, mechanisms, label="Distance D / $\\sqrt{N - P}$"):
    """Smallest misfit at each depth with the mechanism.  label: name of the misfit."""
    import matplotlib.pyplot as plt
    z = np.asarray(depths, float); v = V.reshape(len(z), -1).min(1); fig, ax = plt.subplots(figsize=(8, 4.2)); ax.plot(z, v, "-", color="0.5")
    dx = np.ptp(z) or 1.0; dy = max(np.ptp(v), 0.01); ax.set_xlim(z.min() - 0.08 * dx, z.max() + 0.08 * dx); ax.set_ylim(v.min() - 0.2 * dy, v.max() + 0.2 * dy)
    for i, M in enumerate(mechanisms):
        beachball(ax.inset_axes([z[i] - 0.05 * dx, v[i] - 0.09 * dy, 0.1 * dx, 0.18 * dy], transform=ax.transData, zorder=3), M, color="#C64110" if i == v.argmin() else "0.35", axes=False, n=121)
    ax.set_xlabel("Depth (km)"); ax.set_ylabel(label); return fig


def plot_information(depths, curves, label="the distance"):
    """Misfit against depth for each case of depth_information().  Every curve starts from its smallest value."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for (k, v), (c, l, m) in zip(curves.items(), (("#001734", "-", "o"), ("#B8860B", "--", "x"), ("#C64110", "-", "s"), ("#2A5F94", "-", "^"))):
        ax.plot(depths, v - v.min(), l, marker=m, color=c, label=k)
    ax.set_xlabel("Depth (km)"); ax.set_ylabel("Increase of " + label); ax.legend(frameon=False); return fig


def plot_mechanisms(names, tensors):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, len(names), figsize=(2.7 * len(names), 3), squeeze=False)
    for a, n, M in zip(ax[0], names, tensors): beachball(a, M); a.set_title(n, fontsize=11)
    return fig
