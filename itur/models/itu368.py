"""Smooth-Earth ground-wave prediction (the physics behind ITU-R P.368), numpy/scipy only.

Independent implementation from textbook theory (Norton flat Earth at short range,
Fock/Wait residue series beyond). It is NOT the ITU reference software (LFMF).
Vertical polarisation; antenna heights below 50 m.
"""
from functools import lru_cache
import numpy as np
from scipy.special import airy, ai_zeros, wofz

C = 299_792_458.0
EPS0 = 8.8541878128e-12
A_EARTH = 6_370_000.0
W = np.exp(-2j * np.pi / 3)
X_SWITCH = 0.05          # flat-Earth below this normalised distance


def _airy_zeros(n):
    """Magnitudes of the first n zeros of Ai and of Ai'."""
    m = min(n, 50)
    a, ap, _, _ = ai_zeros(m)
    s = np.arange(m + 1, n + 1)
    def big(z, c):
        return z ** (2 / 3) * (1 + c / z ** 2)
    a = np.r_[-a, big(3 * np.pi * (4 * s - 1) / 8, 5 / 48)]
    ap = np.r_[-ap, big(3 * np.pi * (4 * s - 3) / 8, -7 / 48)]
    return a, ap


@lru_cache(maxsize=64)
def _roots(q, n=2500, steps=200):
    """Roots t of w2'(t) - q w2(t) = 0, returned as u = t*W, so W Ai'(u) = q Ai(u)."""
    a, ap = _airy_zeros(n)
    from_q0 = abs(q) < np.sqrt(ap)
    u = np.where(from_q0, -ap, -a).astype(complex)

    def slope(v, z):
        # du/dq when starting at q=0, du/dp (p=1/q) when starting at q=infinity
        return np.where(from_q0, 1 / (W * v - z ** 2 / W),
                        W / (1 - W ** 2 * v * z ** 2))

    end = np.where(from_q0, q, 1 / q if q else 0)
    h = end / steps
    for i in range(steps):
        z = i * h
        k1 = slope(u, z)
        k2 = slope(u + h * k1 / 2, z + h / 2)
        k3 = slope(u + h * k2 / 2, z + h / 2)
        k4 = slope(u + h * k3, z + h)
        u = u + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    for _ in range(3):                                  # Newton polish
        ai, aip, _, _ = airy(u)
        u = u - (W * aip - q * ai) / (W * u * ai - q * aip)
    return u


def field(d_km, eps, sigma, f_mhz, h_tx=2.0, h_rx=2.0, p_w=1000.0, n_s=301.0):
    """Return (field strength dB(uV/m), basic transmission loss dB)."""
    if not (0.01 <= f_mhz <= 30 and d_km > 0 and 0 <= h_tx <= 50 and 0 <= h_rx <= 50):
        raise ValueError("input out of range")
    omega = 2 * np.pi * f_mhz * 1e6
    k = omega / C
    a_e = A_EARTH / (1 - 0.04665 * np.exp(0.005577 * n_s))
    nu = (a_e * k / 2) ** (1 / 3)
    eta = eps - 1j * sigma / (omega * EPS0)
    delta = np.sqrt(eta - 1) / eta
    q = complex(-1j * nu * delta)
    d = d_km * 1000
    theta = d / a_e
    x = nu * theta

    if x < X_SWITCH:
        p = -0.5j * k * d * delta ** 2
        att = 1 - 1j * np.sqrt(np.pi * p) * wofz(-np.sqrt(p))
        att *= (1 + 1j * k * h_tx * delta) * (1 + 1j * k * h_rx * delta)
    else:
        u = _roots(q)
        t = u / W
        terms = np.exp(-1j * x * t) / (t - q ** 2)
        keep = (-x * t.imag) < 40
        u, t, terms = u[keep], t[keep], terms[keep]
        base = airy(u)[0]
        for h in (h_tx, h_rx):
            terms = terms * airy((t - k * h / nu) * W)[0] / base
        att = np.sqrt(-1j * np.pi * x) * terms.sum() * np.sqrt(theta / np.sin(theta))

    e = 300e3 * np.sqrt(p_w / 1000) / d_km * abs(att)     # uV/m
    e_db = 20 * np.log10(e)
    loss = 142.0 + 20 * np.log10(f_mhz) - (e_db - 10 * np.log10(p_w / 1000))
    return float(e_db), float(loss)


def millington(sections, f_mhz, **kw):
    """Mixed path. sections = [(length_km, eps, sigma), ...] from TX to RX."""
    def one_way(secs):
        total, start = 0.0, 0.0
        for length, eps, sigma in secs:
            end = start + length
            total += field(end, eps, sigma, f_mhz, **kw)[0]
            if start:
                total -= field(start, eps, sigma, f_mhz, **kw)[0]
            start = end
        return total
    return (one_way(sections) + one_way(sections[::-1])) / 2