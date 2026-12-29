"""okada.py - displacement of the surface by a rectangular fault in a uniform elastic half-space.
Written from the equations of Okada (1985, Bull. Seismol. Soc. Am., 75, 1135-1154), equations 25 to 29.
Okada (1992, Bull. Seismol. Soc. Am., 82, 1018-1040) gives the same displacement at the surface.
Note: the displacement depends on the slip, the fault geometry and the ratio of the elastic constants (Poisson's ratio).
The rigidity itself is not an input."""
import numpy as np


def _corner(xi, eta, q, sd, cd, m):
    """Terms of one corner of the fault: (ux, uy, uz) for the strike slip and for the dip slip.  sd, cd: sine and cosine of the dip; m: mu / (lambda + mu)."""
    y = eta * cd + q * sd; d = eta * sd - q * cd; R = np.sqrt(xi ** 2 + eta ** 2 + q ** 2); X = np.sqrt(xi ** 2 + q ** 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        th = np.where(np.abs(q) < 1e-9, 0.0, np.arctan(xi * eta / (q * R)))
        a = np.where(R + eta < 1e-9 * R, 0.0, 1 / (R * (R + eta))); b = np.where(R + xi < 1e-9 * R, 0.0, 1 / (R * (R + xi)))
        log = np.where(R + eta < 1e-9 * R, -np.log(R - eta), np.log(R + eta)); Rd = R + d
        if cd > 1e-6:                                                                # the usual case
            I5 = np.where(np.abs(xi) < 1e-9, 0.0, m * 2 / cd * np.arctan((eta * (X + q * cd) + X * (R + X) * sd) / (xi * (R + X) * cd)))
            I4 = m / cd * (np.log(Rd) - sd * log); I3 = m * (y / (cd * Rd) - log) + sd / cd * I4; I1 = -m * xi / (cd * Rd) - sd / cd * I5
        else:                                                                        # vertical fault
            I5 = -m * xi * sd / Rd; I4 = -m * q / Rd; I3 = m / 2 * (eta / Rd + y * q / Rd ** 2 - log); I1 = -m / 2 * xi * q / Rd ** 2
        I2 = -m * log - I3; ra = R * a                                               # ra = 1 / (R + eta)
        strike = (xi * q * a + th + I1 * sd, y * q * a + q * cd * ra + I2 * sd, d * q * a + q * sd * ra + I4 * sd)
        dip = (q / R - I3 * sd * cd, y * q * b + cd * th - I1 * sd * cd, d * q * b + sd * th - I5 * sd * cd)
    return np.array(strike), np.array(dip)


def seafloor(north, east, strike, dip, rake, depth, length, width, slip, poisson=0.25):
    """Displacement (north, east, up; m) at the surface.  north, east: place of the points (m) from the center of the fault.
    strike, dip, rake (deg); depth of the center of the fault, length, width (m); slip (m)."""
    s, dl, r = np.radians([strike, dip, rake]); sd, cd = np.sin(dl), np.cos(dl); n, e = np.asarray(north, float), np.asarray(east, float)
    x = n * np.cos(s) + e * np.sin(s) + length / 2                                   # along the strike, from the lower corner of the fault
    y = n * np.sin(s) - e * np.cos(s) + width / 2 * cd                               # to the left of the strike (updip side)
    low = depth + width / 2 * sd; p, q = y * cd + low * sd, y * sd - low * cd; m = 1 - 2 * poisson; u = np.zeros((3,) + np.shape(x))
    for xi, eta, sign in ((x, p, 1), (x, p - width, -1), (x - length, p, -1), (x - length, p - width, 1)):
        ss, ds = _corner(xi, eta, q, sd, cd, m); u -= sign * slip / (2 * np.pi) * (np.cos(r) * ss + np.sin(r) * ds)
    return u[0] * np.cos(s) + u[1] * np.sin(s), u[0] * np.sin(s) - u[1] * np.cos(s), u[2]
