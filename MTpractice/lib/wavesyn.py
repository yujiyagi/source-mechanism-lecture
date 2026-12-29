"""wavesyn.py - seismograms of a point source in a flat layered elastic medium
(wavenumber integration with reflection/transmission matrices).  numpy only.
You do not need to read this file for the practice."""
import numpy as np
def _j0j1(x):
    """J0, J1 for x >= 0 (Abramowitz and Stegun 9.4.1-9.4.6, error < 1e-7)."""
    x = np.asarray(x, float)
    j0 = np.empty_like(x); j1 = np.empty_like(x)
    s = x <= 3.0
    y = (x[s] / 3.0) ** 2
    j0[s] = 1 + y * (-2.2499997 + y * (1.2656208 + y * (-0.3163866 + y * (0.0444479 + y * (-0.0039444 + y * 0.0002100)))))
    j1[s] = x[s] * (0.5 + y * (-0.56249985 + y * (0.21093573 + y * (-0.03954289 + y * (0.00443319 + y * (-0.00031761 + y * 0.00001109))))))
    b = ~s; xb = x[b]; z = 3.0 / xb
    f0 = 0.79788456 + z * (-0.00000077 + z * (-0.00552740 + z * (-0.00009512 + z * (0.00137237 + z * (-0.00072805 + z * 0.00014476)))))
    t0 = xb - 0.78539816 + z * (-0.04166397 + z * (-0.00003954 + z * (0.00262573 + z * (-0.00054125 + z * (-0.00029333 + z * 0.00013558)))))
    f1 = 0.79788456 + z * (0.00000156 + z * (0.01659667 + z * (0.00017105 + z * (-0.00249511 + z * (0.00113653 + z * -0.00020033)))))
    t1 = xb - 2.35619449 + z * (0.12499612 + z * (0.00005650 + z * (-0.00637879 + z * (0.00074348 + z * (0.00079824 + z * -0.00029166)))))
    j0[b] = f0 * np.cos(t0) / np.sqrt(xb)
    j1[b] = f1 * np.cos(t1) / np.sqrt(xb)
    return j0, j1


def bessel_terms(x):
    """J_n(x) and J_n'(x) for n = 0, 1, 2 and n J_n(x) / x (x >= 0)."""
    x = np.asarray(x, float)
    j0, j1 = _j0j1(x)
    small = x < 0.5
    xs = np.where(small, 1.0, x)
    j2 = np.where(small, x ** 2 / 8 - x ** 4 / 96 + x ** 6 / 3072, 2 * j1 / xs - j0)
    j1x = np.where(small, 0.5 - x ** 2 / 16 + x ** 4 / 384, j1 / xs)          # J1 / x
    j2x = np.where(small, x / 8 - x ** 3 / 96 + x ** 5 / 3072, j2 / xs)       # J2 / x
    J = (j0, j1, j2)
    dJ = (-j1, j0 - j1x, j1 - 2 * j2x)
    nJx = (np.zeros_like(x), j1x, 2 * j2x)
    return J, dJ, nJx


# ------------------------------------------------------------------ small matrix helpers
def _inv2(a):
    det = a[..., 0, 0] * a[..., 1, 1] - a[..., 0, 1] * a[..., 1, 0]
    out = np.empty_like(a)
    out[..., 0, 0] = a[..., 1, 1] / det; out[..., 1, 1] = a[..., 0, 0] / det
    out[..., 0, 1] = -a[..., 0, 1] / det; out[..., 1, 0] = -a[..., 1, 0] / det
    return out


def _solve2(a, b):
    """Solution of a x = b for 2 x 2 matrices (faster than numpy.linalg.solve)."""
    det = a[..., 0, 0] * a[..., 1, 1] - a[..., 0, 1] * a[..., 1, 0]; b = np.asarray(b)
    if b.ndim < 2 or b.shape[:-2] != a.shape[:-2]: b = np.broadcast_to(b, a.shape[:-2] + b.shape[-2:])
    out = np.empty(np.broadcast_shapes(a.shape[:-2], b.shape[:-2]) + b.shape[-2:], complex)
    out[..., 0, :] = (a[..., 1, 1, None] * b[..., 0, :] - a[..., 0, 1, None] * b[..., 1, :]) / det[..., None]
    out[..., 1, :] = (a[..., 0, 0, None] * b[..., 1, :] - a[..., 1, 0, None] * b[..., 0, :]) / det[..., None]
    return out


def _diag2(a, b):
    out = np.zeros(a.shape + (2, 2), complex)
    out[..., 0, 0] = a; out[..., 1, 1] = b
    return out


# ------------------------------------------------------------------ layer matrices
def _psv_vectors(k, nu, ga, mu):
    """Columns: P and SV waves.  Rows: U (vertical disp), V (horizontal disp),
    P (normal traction), S (shear traction).  'down' decays as exp(-nu z)."""
    m = mu * (k * k + ga * ga)
    D = np.stack([np.stack([-nu, -k + 0 * nu], -1), np.stack([k + 0 * nu, ga], -1),
                  np.stack([m, 2 * mu * k * ga], -1), np.stack([-2 * mu * k * nu, -m], -1)], -2)
    U = np.stack([np.stack([nu, -k + 0 * nu], -1), np.stack([k + 0 * nu, -ga], -1),
                  np.stack([m, -2 * mu * k * ga], -1), np.stack([2 * mu * k * nu, -m], -1)], -2)
    return D, U


def _rt_psv(Da, Ua, Db, Ub):
    """Interface R/T for P-SV between medium a (above) and b (below)."""
    A = np.concatenate([Db, -Ua], -1)                     # [Td; Rd] for downgoing incidence
    X = np.linalg.solve(A, Da)
    Td, Rd = X[..., :2, :], X[..., 2:, :]
    B = np.concatenate([Ua, -Db], -1)                     # [Tu; Ru] for upgoing incidence
    Y = np.linalg.solve(B, Ub)
    Tu, Ru = Y[..., :2, :], Y[..., 2:, :]
    return Rd, Td, Ru, Tu


def _rt_sh(mua, gaa, mub, gab):
    """Interface R/T for SH.  Vectors: down (1, -mu ga), up (1, mu ga)."""
    a, b = mua * gaa, mub * gab
    Rd = (a - b) / (a + b); Td = 2 * a / (a + b)
    Ru = (b - a) / (a + b); Tu = 2 * b / (a + b)
    return Rd, Td, Ru, Tu


# ------------------------------------------------------------------ main routine
def surface_response(omega, k, model, isrc):
    """Surface displacement for unit jumps at the source level.
    model: list of (h, alpha, beta, rho) with complex velocities; the source lies at
    the bottom of layer isrc (layers isrc and isrc + 1 have the same properties).
    Returns G_psv (..., 2, 3): rows (U, V) at the surface, columns unit jumps in (U, V, S);
            G_sh  (..., 2):    W at the surface for unit jumps in (W, T)."""
    n = len(model)
    k = np.asarray(k, complex)
    nus, gas, mus, Ds, Us = [], [], [], [], []
    for h, a, b, rho in model:
        nu = np.sqrt(k * k - omega * omega / (a * a))
        ga = np.sqrt(k * k - omega * omega / (b * b))
        mu = rho * b * b
        D, U = _psv_vectors(k, nu, ga, mu)
        nus.append(nu); gas.append(ga); mus.append(mu); Ds.append(D); Us.append(U)
    hs = [m[0] for m in model]
    Ed = [_diag2(np.exp(-nus[j] * hs[j]), np.exp(-gas[j] * hs[j])) for j in range(n - 1)]
    Es = [np.exp(-gas[j] * hs[j]) for j in range(n - 1)]
    same = [model[j][1:] == model[j + 1][1:] for j in range(n - 1)]
    I2 = np.broadcast_to(np.eye(2, dtype=complex), k.shape + (2, 2))
    Z2 = np.zeros(k.shape + (2, 2), complex)
    rt, rts = [], []
    for j in range(n - 1):
        if same[j]:
            rt.append((Z2, I2, Z2, I2)); rts.append((0.0, 1.0, 0.0, 1.0))
        else:
            rt.append(_rt_psv(Ds[j], Us[j], Ds[j + 1], Us[j + 1]))
            rts.append(_rt_sh(mus[j], gas[j], mus[j + 1], gas[j + 1]))
    # generalized reflection looking down, at the bottom of each layer
    Rdn = [None] * n; Rdn_s = [None] * n
    for j in range(n - 2, -1, -1):
        Rd, Td, Ru, Tu = rt[j]; rd, td, ru, tu = rts[j]
        if j == n - 2:
            Rdn[j], Rdn_s[j] = Rd, rd * np.ones(k.shape, complex)
        else:
            M = Ed[j + 1] @ Rdn[j + 1] @ Ed[j + 1]
            Rdn[j] = Rd + Tu @ _solve2(I2 - M @ Ru, M @ Td)
            ms = Es[j + 1] * Rdn_s[j + 1] * Es[j + 1]
            Rdn_s[j] = rd + tu * ms * td / (1 - ms * ru)
    # generalized reflection looking up, at the top of each layer
    D0, U0 = Ds[0], Us[0]
    Rfs = -_solve2(D0[..., 2:, :], U0[..., 2:, :])
    Rup = [None] * n; Rup_s = [None] * n
    Rup[0], Rup_s[0] = Rfs, np.ones(k.shape, complex)
    for j in range(0, isrc):
        Rd, Td, Ru, Tu = rt[j]; rd, td, ru, tu = rts[j]
        N = Ed[j] @ Rup[j] @ Ed[j]
        Rup[j + 1] = Ru + Td @ _solve2(I2 - N @ Rd, N @ Tu)
        ns = Es[j] * Rup_s[j] * Es[j]
        Rup_s[j + 1] = ru + td * ns * tu / (1 - ns * rd)
    # source: jumps -> radiated down / up amplitudes (same medium on both sides)
    s = isrc
    Dsrc, Usrc = Ds[s], Us[s]
    A = np.concatenate([Dsrc, -Usrc], -1)
    rhs = np.zeros(k.shape + (4, 3), complex)
    rhs[..., 0, 0] = 1; rhs[..., 1, 1] = 1; rhs[..., 3, 2] = 1
    X = np.linalg.solve(A, rhs)
    sd, su = X[..., :2, :], X[..., 2:, :]
    RA = Ed[s] @ Rup[s] @ Ed[s]
    # reflection of everything below the source, seen from the source level
    if s + 1 <= n - 2:
        RB = Ed[s + 1] @ Rdn[s + 1] @ Ed[s + 1]
    else:
        RB = Z2
    u = _solve2(I2 - RB @ RA, su + RB @ sd)      # upgoing just above the source
    a = Ed[s] @ u                                        # at the top of layer s
    for j in range(s - 1, -1, -1):
        Rd, Td, Ru, Tu = rt[j]
        N = Ed[j] @ Rup[j] @ Ed[j]
        a = Ed[j] @ _solve2(I2 - Rd @ N, Tu @ a)
    G = (D0[..., :2, :] @ Rfs + U0[..., :2, :]) @ a
    # SH
    gs = gas[s]; ms_ = mus[s]
    sd_w, su_w = 0.5 * np.ones(k.shape, complex), -0.5 * np.ones(k.shape, complex)       # unit jump in W
    sd_t, su_t = -0.5 / (ms_ * gs), -0.5 / (ms_ * gs)                                      # unit jump in T
    ra = Es[s] * Rup_s[s] * Es[s]
    rb = Es[s + 1] * Rdn_s[s + 1] * Es[s + 1] if s + 1 <= n - 2 else 0.0
    out_sh = []
    for sd_, su_ in ((sd_w, su_w), (sd_t, su_t)):
        uu = (su_ + rb * sd_) / (1 - rb * ra)
        aa = Es[s] * uu
        for j in range(s - 1, -1, -1):
            rd, td, ru, tu = rts[j]
            nn = Es[j] * Rup_s[j] * Es[j]
            aa = Es[j] * tu * aa / (1 - rd * nn)
        out_sh.append(2 * aa)                            # free surface: W = (1 + 1) * up amplitude
    return G, np.stack(out_sh, -1)


def _complex_model(layers, omega_r, wref=2 * np.pi):
    out = []
    for h, a, b, rho, qa, qb in layers:
        if omega_r > 0:
            ca = a * (1 + np.log(omega_r / wref) / (np.pi * qa) + 0.5j / qa)
            cb = b * (1 + np.log(omega_r / wref) / (np.pi * qb) + 0.5j / qb)
        else:
            ca, cb = a * (1 + 0.5j / qa), b * (1 + 0.5j / qb)
        out.append((h, ca, cb, rho))
    return out


def split_at_source(layers, zs):
    """Insert an interface at the source depth.  Returns new layers and the index of
    the layer whose bottom is the source level."""
    out, z = [], 0.0
    for i, L in enumerate(layers):
        h = L[0]
        last = i == len(layers) - 1
        if (last or zs < z + h) and zs > z:
            out.append((zs - z,) + tuple(L[1:]))
            isrc = len(out) - 1
            out.append(((z + h - zs) if not last else 0.0,) + tuple(L[1:]))
            out.extend(layers[i + 1:])
            return out, isrc
        out.append(L); z += h
    raise ValueError("source depth")


def moment_rate(kind, duration, dt, n):
    """Moment-rate function sampled at dt (area 1).  kind: "triangle" (total length
    = duration) or "sin2" ((2/tau) sin^2(pi t / tau), 0 < t < tau = duration)."""
    t = np.arange(n) * dt
    if kind == "triangle":
        h = duration / 2
        r = np.clip(1 - np.abs(t - h) / h, 0, None)
    elif kind == "box":
        r = np.where(t < duration, 1.0, 0.0)
    elif kind == "sin2":
        r = np.where(t < duration, np.sin(np.pi * t / duration) ** 2, 0.0)
    else:
        raise ValueError(kind)
    return r / (r.sum() * dt)


def synthetics(layers, zs, M, receivers, dt, npts, fmax=None, half_duration=0.0,
               L=None, kfactor=1.5, verbose=False, stf=None):
    """layers: list of (thickness m, vp m/s, vs m/s, density kg/m3, Qp, Qs); the last
    one is the half-space (thickness ignored).  zs: source depth (m).
    M: 3x3 moment tensor (N m) in North, East, Down.
    receivers: list of (distance m, azimuth deg from North).
    Returns time (s) and displacement (n_rec, 3, npts): Up, Radial, Transverse (m)."""
    zs = float(zs)
    # compute on a window twice as long, damped more strongly, and keep the first half:
    # a permanent offset at the end of the record then leaks back by exp(-6) only
    npts_out = npts
    npts = 2 * npts
    z_if = np.cumsum([l[0] for l in layers[:-1]])
    if np.any(np.abs(z_if - zs) < 1.0):
        zs += 1.0                                       # keep the source off an interface
    lay, isrc = split_at_source(layers, zs)
    T = npts * dt
    wI = 6.0 / T
    # spectrum of the moment-rate function at the complex frequencies
    if stf is None and half_duration > 0:
        stf = ("triangle", 2 * half_duration)
    if stf is None:
        rate_spec = None
    else:
        r = moment_rate(stf[0], stf[1], dt, npts) if isinstance(stf, tuple) else np.r_[stf, np.zeros(npts - len(stf))] / (np.sum(stf) * dt)
        rate_spec = np.fft.rfft(r * np.exp(-wI * np.arange(npts) * dt)) * dt
    f = np.fft.rfftfreq(npts, dt)
    if fmax is None:
        fmax = f[-1]
    rmax = max(r for r, _ in receivers)
    vmax = max(l[1] for l in layers); vmin = min(l[2] for l in layers)
    if L is None:
        L = 2 * (rmax + vmax * T)
    dk = 2 * np.pi / L
    kmax_all = kfactor * 2 * np.pi * fmax / vmin + 25.0 / zs
    k = np.arange(1, int(kmax_all / dk) + 2) * dk
    # source medium and moment tensor pieces
    a_s, b_s, rho_s = lay[isrc][1], lay[isrc][2], lay[isrc][3]
    M = np.asarray(M, float)
    Mnn, Mee, Mzz = M[0, 0], M[1, 1], M[2, 2]
    Mne, Mnz, Mez = M[0, 1], M[0, 2], M[1, 2]
    rr = np.array([r for r, _ in receivers]); phi = np.radians([p for _, p in receivers])
    nrec = len(rr)
    out = np.zeros((nrec, 3, len(f)), complex)
    for i, fr in enumerate(f):
        if fr > fmax:
            break
        w = 2 * np.pi * fr - 1j * wI
        cm = _complex_model(lay, 2 * np.pi * fr)
        kmax = kfactor * 2 * np.pi * max(fr, 0.05 * fmax) / vmin + 25.0 / zs
        kk = k[k <= kmax]
        G, Gs = surface_response(w, kk, cm, isrc)
        ca, cb = cm[isrc][1], cm[isrc][2]
        mu = rho_s * cb * cb; lam = rho_s * ca * ca - 2 * mu
        lp = lam + 2 * mu
        # jumps for each azimuthal term: (dU, dV, dS), (dW, dT)
        terms = {
            (0, "c"): ((Mzz / lp, 0, kk * ((Mnn + Mee) / 2 - lam * Mzz / lp)), (0, 0)),
            (1, "c"): ((0, -1j * Mnz / mu, 0), (Mez / mu, 0)),
            (1, "s"): ((0, -1j * Mez / mu, 0), (-Mnz / mu, 0)),
            (2, "c"): ((0, 0, kk * (Mnn - Mee) / 2), (0, 1j * kk * Mne)),
            (2, "s"): ((0, 0, kk * Mne), (0, 1j * kk * (Mee - Mnn) / 2)),
        }
        x = np.outer(rr, kk)
        J, dJ, nJx = bessel_terms(x)
        uz = np.zeros(nrec, complex); ur = np.zeros(nrec, complex); up = np.zeros(nrec, complex)
        wk = kk * dk / (4 * np.pi ** 2)
        for (nn, typ), (psv, sh) in terms.items():
            dU, dV, dS = (np.broadcast_to(np.asarray(v, complex), kk.shape) for v in psv)
            dW, dT = (np.broadcast_to(np.asarray(v, complex), kk.shape) for v in sh)
            Uz = G[:, 0, 0] * dU + G[:, 0, 1] * dV + G[:, 0, 2] * dS
            Vh = G[:, 1, 0] * dU + G[:, 1, 1] * dV + G[:, 1, 2] * dS
            W = Gs[:, 0] * dW + Gs[:, 1] * dT
            Uk = 1j * Vh
            C, S = np.cos(nn * phi), np.sin(nn * phi)
            A = 2 * np.pi * (1j) ** (nn - 1)
            Jn, dJn, nJ = J[nn], dJ[nn], nJx[nn]
            iz = 2 * np.pi * (1j) ** nn * (Jn @ (wk * Uz))
            jr_u = dJn @ (wk * Uk); jr_w = nJ @ (wk * W)
            jp_u = nJ @ (wk * Uk); jp_w = dJn @ (wk * W)
            if typ == "c":
                uz += iz * C
                ur += A * (jr_u * C + jr_w * S)
                up += A * (-jp_u * S + jp_w * C)
            else:
                uz += iz * S
                ur += A * (jr_u * S - jr_w * C)
                up += A * (jp_u * C + jp_w * S)
        # moment function = integral of the moment-rate function
        src = (1.0 if rate_spec is None else rate_spec[i]) / (1j * w)
        out[:, 0, i] = -uz * src          # Up = - (positive down)
        out[:, 1, i] = ur * src
        out[:, 2, i] = up * src
        if verbose and i % 50 == 0:
            print(f"  {fr:.2f} Hz, {len(kk)} wavenumbers")
    # taper the top 10 % of the band
    taper = np.where(f <= 0.9 * fmax, 1.0, np.where(f <= fmax, 0.5 * (1 + np.cos(np.pi * (f - 0.9 * fmax) / (0.1 * fmax))), 0.0))
    out *= taper
    t = np.arange(npts) * dt
    u = np.fft.irfft(out, n=npts, axis=-1) / dt * np.exp(wI * t)
    return t[:npts_out], u[..., :npts_out]


def mt_from_sdr(strike, dip, rake, M0=1.0):
    """Moment tensor (north, east, down) from strike, dip, rake in degrees (Aki and Richards)."""
    f, d, l = np.radians([strike, dip, rake])
    n = np.array([-np.sin(d) * np.sin(f), np.sin(d) * np.cos(f), -np.cos(d)])
    s = np.array([np.cos(l) * np.cos(f) + np.cos(d) * np.sin(l) * np.sin(f),
                  np.cos(l) * np.sin(f) - np.cos(d) * np.sin(l) * np.cos(f), -np.sin(l) * np.sin(d)])
    return M0 * (np.outer(n, s) + np.outer(s, n))


def moment_from_mw(mw):
    """Seismic moment (N m) from moment magnitude."""
    return 10 ** (1.5 * mw + 9.1)


# ------------------------------------------------------------------ Green's function table
GF_NAMES = ("Z0A", "R0A", "Z0B", "R0B", "Z1", "R1", "T1", "Z2", "R2", "T2")


def greens(layers, zs, distances, dt, npts, fmax=None, L=None, kfactor=1.5, decay=25.0):
    """Ten elementary Green's functions for each distance (response to a step in moment),
    as spectra at complex frequencies.  combine() builds any moment tensor and azimuth from them.
    Returns dict(G=(distance, 10, frequency), f, wI, dt, npts, fmax)."""
    zs = float(zs)
    z_if = np.cumsum([l[0] for l in layers[:-1]])
    if np.any(np.abs(z_if - zs) < 1.0):
        zs += 1.0
    lay, isrc = split_at_source(layers, zs)
    n_int = 2 * npts
    T = n_int * dt
    wI = 6.0 / T
    f = np.fft.rfftfreq(n_int, dt)
    if fmax is None:
        fmax = f[-1]
    rr = np.asarray(distances, float)
    vmax = max(l[1] for l in layers); vmin = min(l[2] for l in layers)
    if L is None:
        L = 2 * (rr.max() + vmax * T)
    dk = 2 * np.pi / L
    k = np.arange(1, int((kfactor * 2 * np.pi * fmax / vmin + decay / zs) / dk) + 2) * dk
    rho_s = lay[isrc][3]
    G = np.zeros((len(rr), 10, len(f)), complex)
    B = bessel_terms(np.outer(rr, k))                              # used for all frequencies
    for i, fr in enumerate(f):
        if fr > fmax:
            break
        w = 2 * np.pi * fr - 1j * wI
        cm = _complex_model(lay, 2 * np.pi * fr)
        kk = k[k <= kfactor * 2 * np.pi * max(fr, 0.05 * fmax) / vmin + decay / zs]
        Gp, Gs = surface_response(w, kk, cm, isrc)
        ca, cb = cm[isrc][1], cm[isrc][2]
        mu = rho_s * cb * cb; lam = rho_s * ca * ca - 2 * mu; lp = lam + 2 * mu
        J, dJ, nJx = [[x[:, :len(kk)] for x in y] for y in B]
        wk = kk * dk / (4 * np.pi ** 2)

        def psv(dU, dV, dS):
            Uz = Gp[:, 0, 0] * dU + Gp[:, 0, 1] * dV + Gp[:, 0, 2] * dS
            Uk = 1j * (Gp[:, 1, 0] * dU + Gp[:, 1, 1] * dV + Gp[:, 1, 2] * dS)
            return wk * Uz, wk * Uk

        def sh(dW, dT):
            return wk * (Gs[:, 0] * dW + Gs[:, 1] * dT)

        A = [2 * np.pi * (1j) ** (n - 1) for n in range(3)]
        Zf = [2 * np.pi * (1j) ** n for n in range(3)]
        uz, uk = psv(1 / lp, 0, -kk * lam / lp)                      # n = 0, Mzz
        G[:, 0, i] = Zf[0] * (J[0] @ uz); G[:, 1, i] = A[0] * (dJ[0] @ uk)
        uz, uk = psv(0, 0, kk)                                       # n = 0, (Mnn + Mee) / 2
        G[:, 2, i] = Zf[0] * (J[0] @ uz); G[:, 3, i] = A[0] * (dJ[0] @ uk)
        uz, uk = psv(0, -1j / mu, 0); ws = sh(1 / mu, 0)              # n = 1
        G[:, 4, i] = Zf[1] * (J[1] @ uz)
        G[:, 5, i] = A[1] * (dJ[1] @ uk + nJx[1] @ ws)
        G[:, 6, i] = A[1] * (nJx[1] @ uk + dJ[1] @ ws)
        uz, uk = psv(0, 0, kk); ws = sh(0, 1j * kk)                  # n = 2
        G[:, 7, i] = Zf[2] * (J[2] @ uz)
        G[:, 8, i] = A[2] * (dJ[2] @ uk + nJx[2] @ ws)
        G[:, 9, i] = A[2] * (nJx[2] @ uk + dJ[2] @ ws)
    return dict(G=G, f=f, wI=wI, dt=dt, npts=npts, fmax=fmax)


def combine(G, M, az):
    """Spectra of the three components (up, radial, transverse) for moment tensor M and azimuth az (deg)."""
    M = np.asarray(M, float)
    Mnn, Mee, Mzz, Mne, Mnz, Mez = M[0, 0], M[1, 1], M[2, 2], M[0, 1], M[0, 2], M[1, 2]
    p = np.radians(np.asarray(az, float))[..., None]
    c1, s1, c2, s2 = np.cos(p), np.sin(p), np.cos(2 * p), np.sin(2 * p)
    a1 = Mnz * c1 + Mez * s1; b1 = Mez * c1 - Mnz * s1
    a2 = (Mnn - Mee) / 2 * c2 + Mne * s2; b2 = Mne * c2 - (Mnn - Mee) / 2 * s2
    g = [G[..., j, :] for j in range(10)]
    uz = Mzz * g[0] + (Mnn + Mee) / 2 * g[2] + a1 * g[4] + a2 * g[7]
    ur = Mzz * g[1] + (Mnn + Mee) / 2 * g[3] + a1 * g[5] + a2 * g[8]
    ut = b1 * g[6] + b2 * g[9]
    return np.stack([-uz, ur, ut], -2)


def to_time(spec, table, stf=None, delay=0.0, velocity=False, response=None):
    """Back to the time domain.  stf: moment-rate function, e.g. ("triangle", length in s);
    delay: time delay (s).  velocity=True: ground velocity instead of displacement.
    response: function of z = exp(i w dt), for example a digital filter.  A filter in the frequency domain is more exact:
    the spectrum ends at fmax, and without a filter this sharp end makes oscillations, also before the origin time."""
    f, wI, dt, npts, fmax = table["f"], table["wI"], table["dt"], table["npts"], table["fmax"]
    n_int = 2 * npts
    w = 2 * np.pi * f - 1j * wI
    if stf is None:
        rs = 1.0
    else:
        r = moment_rate(stf[0], stf[1], dt, n_int) if isinstance(stf, tuple) else np.r_[stf, np.zeros(n_int - len(stf))] / (np.sum(stf) * dt)
        rs = np.fft.rfft(r * np.exp(-wI * np.arange(n_int) * dt)) * dt
    src = rs * (1.0 if velocity else 1 / (1j * w)) * np.exp(-1j * w * np.asarray(delay, float)[..., None] if np.ndim(delay) else -1j * w * delay)
    if response is not None:
        src = src * response(np.exp(1j * w * dt))
    taper = np.where(f <= 0.9 * fmax, 1.0, np.where(f <= fmax, 0.5 * (1 + np.cos(np.pi * (f - 0.9 * fmax) / (0.1 * fmax))), 0.0))
    t = np.arange(n_int) * dt
    u = np.fft.irfft(spec * src * taper, n=n_int, axis=-1) / dt * np.exp(wI * t)
    return t[:npts], u[..., :npts]
