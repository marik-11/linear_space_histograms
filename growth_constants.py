import math
from math import expm1, lgamma, log, sqrt

import numpy as np


def is_prime(m):
    if m < 2:
        return False
    i = 2
    while i * i <= m:
        if m % i == 0:
            return False
        i += 1
    return True


def next_prime_square_root(n):
    q = math.isqrt(n)
    while q * q < n or not is_prime(q):
        q += 1
    return q


def log_binomial(top, bottom):
    return lgamma(top + 1) - lgamma(bottom + 1) - lgamma(top - bottom + 1)


def affine_log_count(n):
    q = next_prime_square_root(n)
    k = n // q
    return log_binomial(q * q + k - 2, k - 2)


def tiered_log_count(n):
    q = next_prime_square_root(n)
    k = n // q
    total = 0.0
    j = 1
    while k // j >= 3:
        high = k // j
        low = max(k // (j + 1), 2)
        if high > low:
            width = high - low
            hosts = (q * q) // (j * (j + 1))
            total += log_binomial(j * hosts + width, width)
        j += 1
    return total


def rankin_small_part(n):
    d = math.isqrt(n) + 1
    m = n * (n - 1) // 2
    weights = [k * (k - 1) / 2 for k in range(3, d + 1)]

    def value(s):
        return s * m + sum(-log(-expm1(-s * w)) for w in weights)

    lo, hi = 1e-12, 1.0
    for _ in range(200):
        a = lo + (hi - lo) / 3
        b = hi - (hi - lo) / 3
        if value(a) < value(b):
            hi = b
        else:
            lo = a
    return value(lo)


def lower_constant(terms=20000000):
    total = sum((1 + log(j)) / (j * (j + 1)) for j in range(1, terms + 1))
    return total, total + (2 + log(terms)) / terms


def hyperbola_path_count(n):
    caps = [0] + [n // j for j in range(1, n + 1)]
    ways = [1]
    for j in range(n, 0, -1):
        top = caps[j]
        updated = [0] * (top + 1)
        running = 0
        for h in range(top + 1):
            if h < len(ways):
                running += ways[h]
            updated[h] = running
        ways = updated
    return sum(ways)


NU = 1.5
MU0 = 1.15


def reward(m):
    return 1 - m + m * m / 2


def log_factor(m, nu, mu0):
    lam = np.log1p(m * m) + nu * np.minimum(m, mu0)
    return -np.log(-np.expm1(-lam))


def integrate(f, a, b, pieces=400, order=24):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    total = 0.0
    edges = np.linspace(0.0, 1.0, pieces + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        t = 0.5 * (hi - lo) * nodes + 0.5 * (hi + lo)
        w = 0.5 * (hi - lo) * weights
        total += np.sum(w * f(a + (b - a) * t**2) * 2 * t * (b - a))
    return total


def xi_long(nu=NU, mu0=MU0):
    near = integrate(lambda m: log_factor(m, nu, mu0), 0.0, mu0)
    far = integrate(lambda s: log_factor(1 / s, nu, mu0) / s**2, 1e-9, 1 / mu0)
    return math.pi + nu * reward(mu0) + near + far


def xi_short(ell, nu=NU):
    near = integrate(lambda m: -np.log(-np.expm1(-(np.log1p(m * m) + nu * m))), 0.0, ell)
    return math.pi + nu * reward(ell) + near


def xi_constant(nu=NU, mu0=MU0):
    short = max(xi_short(e, nu) for e in np.linspace(0.002, 1.16, 300))
    return max(xi_long(nu, mu0), short), xi_long(nu, mu0), short


def constrained_sequence_count(n):
    d = math.isqrt(n) + 1
    budget = lambda m: n - m * d + m * (m - 1) // 2
    state = np.zeros((n + 2, n + 2))
    for e in range(1, min(n, budget(1)) + 1):
        state[e, e] += 1
    total = state.sum()
    h = 1
    while True:
        h += 1
        cap = n // h
        room = budget(h)
        suffix = np.cumsum(state[::-1, :], axis=0)[::-1, :]
        nxt = np.zeros_like(state)
        for e in range(1, cap + 1):
            hi = min(n + 1, room - e)
            if hi < 0:
                continue
            width = min(hi + 1, n + 2 - e)
            nxt[e, e:e + width] = suffix[e, :width]
        if nxt.sum() == 0:
            break
        state = nxt
        total += state.sum()
    return total + 1


if __name__ == "__main__":
    print("S", lower_constant())
    print("n tiered_B affine_B")
    for e in (2, 3, 4, 5, 6, 8, 10, 12):
        n = 10 ** e
        base = 0.5 * sqrt(n) * log(n)
        print(n, round((tiered_log_count(n) - base) / sqrt(n), 3),
              round((affine_log_count(n) - base) / sqrt(n), 3))
    print("n path_ratio two_pi")
    for n in (100, 400, 1600, 6400, 25600):
        print(n, round(log(hyperbola_path_count(n)) / sqrt(n), 3), round(2 * math.pi, 4))
    print("xi", xi_constant())
    print("n constrained_ratio")
    for n in (100, 225, 400, 625):
        print(n, round(log(constrained_sequence_count(n)) / sqrt(n), 3))
    print("n rankin_B")
    for e in (4, 6, 8):
        n = 10 ** e
        print(n, round((rankin_small_part(n) - 0.5 * sqrt(n) * log(n)) / sqrt(n), 3))
