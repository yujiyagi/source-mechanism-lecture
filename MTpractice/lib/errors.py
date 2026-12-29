"""errors.py - the errors of the waveforms and their covariance matrix C.

Least squares needs the errors of the data:   m_hat = (A' C^-1 A)^-1 A' C^-1 d
Two models of the errors:
  "white"               C = sigma^2 I                      every value has an independent error of the same size (ordinary least squares)
  "noise+time+shape"    C = C_noise + C_time + C_shape     the three errors that we know

C_noise: the noise of the ground and of the seismometer.  We measure it: power spectrum of the record before the earthquake.
C_time:  the calculated wave can be too early or too late, because the structure is not exact.  Size: 1.5% of the travel time (distance / 3.5 km/s).
  1. move the observed wave by many small times (normal distribution, standard deviation sigma_t)
  2. the covariance of the moved waves is C_time.  It is large where the wave changes quickly, and zero where there is no wave
  The Rayleigh wave (up and radial) and the Love wave (transverse) move independently, because they are sensitive to different parts of the structure.
C_shape: the size and the form of the calculated wave are wrong too (structure, local structure below the station).
  The size of this error is proportional to the envelope e(t) of the observed wave:   C_shape = sigma_s^2 diag(e(t)^2).  Each component (up, north, east) has its own envelope.
  sigma_s comes from catalogs.  Agencies that move the calculated wave to the best time still explain only about 80% of the records (variance reduction VR).
  The other 20% is the shape error:  sigma_s = sqrt((1 - 0.80) / 2) = 0.32.   (The 2: for a wave, the mean of e^2 is 2 x the mean of the square of the wave)
"white" uses the same 80%:  sigma = sqrt(1 - 0.80) = 0.45 x RMS of the record.

C does not need a solution, so we calculate it only once.  To move the observed wave is the idea of Hallo and Gallovic (2016).
sigma_s and sigma_t are our choices, not results.  Too small: we trust the calculated waves too much.  Too large: the program accepts a bad fit.

Independent values: the band-pass filter removes most wave forms.  Only a few can pass (columns of Q; 23 of 200 values for 20 to 50 s).
We use Q'd, Q'A and Q'CQ, so a smaller sampling interval does not give more data.  All errors pass the same filter."""
import numpy as np
from scipy.signal import butter, sosfreqz, hilbert
from mtlib import *

MODELS = ("white", "noise+time+shape")
VR_SHIFTED, SIGMA_T, VELOCITY = 0.80, 0.015, 3.5            # usual variance reduction after the time shift,  time error / travel time,  velocity of the surface wave (km/s)


class Errors:
    """Errors of the prepared records 'sta' (made with the same band and dt).  model: one of MODELS, or a part of the second one, for example "noise+time".
    vr: variance reduction that defines the size of the shape error (and of the white error).  sigma_t: time error / travel time.
    apply(X): X (station, ..., 3 components, time) -> independent values divided by their errors (station, ..., number)."""

    def __init__(self, sta, band, dt, model=MODELS[1], vr=VR_SHIFTED, sigma_t=SIGMA_T):
        part = model.split("+")
        if not (part == ["white"] or set(part) <= {"noise", "time", "shape"}):
            raise ValueError("model must be one of " + ", ".join(MODELS))
        self.model, self.dt, self.C, self.W = model, dt, [], []; n = self.n = sta[0]["obs"].shape[1]
        self.Q = wave_forms(n, dt, band); k = self.k = self.Q.shape[1]
        size = np.sqrt([np.mean((s["obs"] @ self.Q) ** 2) for s in sta]); dist = np.array([s["dist"] for s in sta])
        weak = np.maximum(1, 0.5 * np.median(size * dist) / dist / size)              # a record that is much too small does not get a very small error
        for s, a, w in zip(sta, size, weak):
            C = np.zeros((3 * k, 3 * k))
            if "white" in part: C += (1 - vr) * (a * w) ** 2 * np.eye(3 * k)
            if "noise" in part:
                for c in range(3): C[c * k:(c + 1) * k, c * k:(c + 1) * k] += self.Q.T @ covariance(*noise_power(s, COMPS[c]), dt, n, band, s["wave"]) @ self.Q
            if "time" in part: C += time_covariance(s["obs"], s["az"], sigma_t * s["dist"] / VELOCITY, dt, self.Q)
            if "shape" in part: C += w ** 2 * shape_covariance(s["obs"], vr, self.Q)
            self.C.append(C); self.W.append(_white(C))

    def apply(self, X):
        Y = X @ self.Q; Y = Y.reshape(Y.shape[:-2] + (-1,)); return np.stack([y @ W.T for y, W in zip(Y, self.W)])


def envelope(obs):
    """Envelope of each component (3 components, time)."""
    n = obs.shape[1]; return np.abs(hilbert(np.pad(obs, ((0, 0), (n // 2, n // 2))), axis=1))[:, n // 2:n // 2 + n]


def shape_covariance(obs, vr=VR_SHIFTED, Q=None):
    """C_shape of one station: an independent error at each time and component, proportional to the envelope of this component.
    With Q: only the part that passes the filter, and the sum of the variances of each component is (1 - vr) x the energy of this component."""
    e2 = envelope(obs) ** 2
    if Q is None: return np.diag((1 - vr) / 2 * e2.ravel())
    k = Q.shape[1]; C = np.zeros((3 * k, 3 * k))
    for c in range(3):
        S = Q.T @ (e2[c][:, None] * Q); C[c * k:(c + 1) * k, c * k:(c + 1) * k] = S * (1 - vr) * np.sum(obs[c] ** 2) / np.trace(S)
    return C


def time_covariance(obs, az, sigma, dt, Q=None):
    """C_time of one station: covariance of the observed wave (Z N E, time) that is moved by times with the standard deviation sigma (s)."""
    n = obs.shape[1]; Q = np.eye(n) if Q is None else Q; f = np.fft.rfftfreq(2 * n, dt); Y = np.fft.rfft(obs, 2 * n)
    tau, w = np.polynomial.hermite_e.hermegauss(15); w = w / w.sum()                  # 15 times and their weights: exact mean for the normal distribution
    a = np.radians(az); e = np.array([0, -np.sin(a), np.cos(a)]); love = e[:, None] * (e @ Y); C = 0
    for wave in (Y - love, love):                                                    # Rayleigh wave, Love wave
        F = np.array([(np.fft.irfft(wave * np.exp(-2j * np.pi * f * x * sigma), 2 * n)[:, :n] @ Q).ravel() for x in tau])
        F = F - w @ F; C = C + (F.T * w) @ F
    return C


def wave_forms(n, dt, band):
    """The wave forms that can pass the band-pass filter (columns): eigenvectors of the covariance of filtered white noise, eigenvalue > 1% of the largest."""
    e, U = np.linalg.eigh(covariance(np.array([1e-4, 0.5 / dt]), np.ones(2), dt, n, band, "velocity")); return U[:, e > 0.01 * e.max()]


def _white(C):
    """W with W C W' = I"""
    w, U = np.linalg.eigh((C + C.T) / 2); return (U / np.sqrt(np.maximum(w, 1e-10 * w.max()))).T


# ------------------------------------------------ noise before the earthquake (for the figures that help you to choose the band and the waveform)
def noise_power(s, comp):
    """Power spectrum of the ground velocity before the earthquake (one-sided, (m/s)^2/Hz), smoothed: (frequency, power)."""
    t, x, dt = s["t"][comp], s["raw"][comp], s["raw_dt"]; x = x[t < -5]
    if len(x) * dt < 60:
        raise ValueError("%s: we need 60 s or more of the record before the earthquake" % s["name"])
    x = x - x.mean(); w = np.hanning(len(x)); m = 4 * len(x); p = np.abs(np.fft.rfft(x * w, m)) ** 2 * 2 * dt / np.sum(w ** 2)
    g = np.fft.rfftfreq(m, dt); f = np.geomspace(2 / (len(x) * dt), 0.4 / dt, 80); c = np.concatenate([[0], np.cumsum(p)])
    a, b = np.searchsorted(g, f / 1.3), np.searchsorted(g, f * 1.3); return f, (c[b] - c[a]) / np.maximum(b - a, 1)


def gain(f, dt, band, wave):
    """Power gain of our processing for the ground velocity: band-pass filter, and integration if we use the displacement."""
    h = np.abs(sosfreqz(butter(4, band, "bandpass", fs=1 / dt, output="sos"), f, fs=1 / dt)[1]) ** 2
    return h / np.maximum(2 * np.pi * f, 1e-9) ** 2 if wave == "displacement" else h


def covariance(f, p, dt, n, band, wave):
    """Covariance matrix (n x n) of noise with the power spectrum p(f) after the processing.  The autocovariance is the Fourier transform of the power spectrum."""
    g = np.fft.rfftfreq(8 * n, dt); q = np.interp(g, f, p) * gain(g, dt, band, wave); q[0] = 0
    r = np.fft.irfft(q, 8 * n)[:n] / (2 * dt); i = np.arange(n); return r[np.abs(i[:, None] - i[None, :])]
