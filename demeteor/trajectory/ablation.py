"""
A meteoroid that slows down: the single-body equations, fitted along the solved line.

The physics is ASMODEUS's (its models/meteor.py), the model vamos flies its ablating meteoroids
with. Written per unit of the initial mass, mu = m / m0, it needs two numbers and the entry speed:

    dv/dt   = -K rho(h) v^2 mu^(-1/3) + g along the line
    dmu/dt  = -sigma K rho(h) v^3 mu^(2/3)

K = Gamma A / (rho_m^(2/3) m0^(1/3)) is the initial drag factor [m2 kg-1] and sigma = Lambda / (2 Q
Gamma) the ablation coefficient [s2 m-2]: drag, shape, bulk density, mass, heat transfer and heat of
ablation are only ever seen in those two combinations, so those two are what a trajectory can tell.
rho(h) is a density profile, the 1976 standard by default, or the MSIS profile ASMODEUS used.

The geometry stays the straight line the first stage fitted: what gravity bends in a second or two is
metres, and drag acts along the path. Only the motion along the line, and the clocks, are fitted
here, starting from the constant-speed solution.

What ASMODEUS had wrong, and this does not copy: its flight ended below an absolute log-mass of -18,
1.5e-8 kg, which stopped a smaller meteoroid before it started; its adaptive step judged the error by
max(|dv|, d ln m) with the second signed, so ablation never shortened a step; and its Reynolds number
was handed the density already divided by the viscosity. Here the mass is relative, the integrator is
scipy's, and the drag coefficient is the constant ASMODEUS settled on.
"""
import math

import numpy as np
import scipy as sp

from demeteor.physics.atmosphere import DENSITY_PROFILES

from .documents import JobError, SolveError
from .geodesy import geodetic

#: WGS84's gravitational parameter [m3 s-2]
GM = 3.986004418e14

#: Bounds on the fitted parameters: log10 of K [m2 kg-1] and of sigma [s2 m-2], and the speed [m/s]
LOG_K = (-6.0, 3.0)
LOG_SIGMA = (-12.0, -5.0)
SPEED = (1e3, 1.5e5)
#: Where a meteoroid counts as gone: ln of the fraction of its mass left
GONE = -25.0
#: Absolute steps of the finite differences, by parameter: distance [m], speed [m/s], log10 K, log10
#: sigma, then per clock its offset [s] and rate. Absolute, not relative: least_squares scales its
#: step by the parameter's own value, which for a clock at zero is a step of nothing and a derivative
#: of zero, so the clocks stayed where they started. Each moves a position by centimetres to metres,
#: far above the integrator's millimetres.
STEPS = {'s0': 0.1, 'v0': 0.2, 'log_k': 1e-4, 'log_sigma': 1e-4, 'offset': 1e-4, 'rate': 1e-5}
#: Where the fit starts, as (log10 K, log10 sigma): one meteoroid barely slows, another a lot
STARTS = ((-3.0, -7.7), (-1.5, -7.7), (0.0, -7.7))


class AlongLine:
    """
    The air and gravity along one line, tabulated once, so that the integrator asks a table and not
    a geodesy routine at every step.
    """
    def __init__(self, point, direction, along, atmosphere: str, margin=300e3, step=100.0):
        self.point, self.direction = point, direction
        self.s = np.arange(along.min() - margin, along.max() + margin + step, step)
        positions = point + np.outer(self.s, direction)
        heights = geodetic(positions)[2]
        density = DENSITY_PROFILES[atmosphere](heights)
        self.log_density = np.log(np.maximum(density, 1e-300))
        radius = np.linalg.norm(positions, axis=1)
        self.gravity = -GM * (positions @ direction) / radius ** 3
        self.heights = heights

    def air(self, s: float) -> tuple[float, float]:
        return (math.exp(np.interp(s, self.s, self.log_density)), float(np.interp(s, self.s, self.gravity)))


def fly(air: AlongLine, t0, s0, v0, k, sigma, times) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Distance along the line, speed and ln(mu) at `times`, from (s0, v0, mu = 1) at t0, forwards and,
    for any time before t0, backwards. Times after the meteoroid is gone keep its last state.
    """
    times = np.asarray(times, dtype=float)

    def derivative(t, y):
        s, v, log_mu = y
        density, gravity = air.air(s)
        drag = k * density * v * v * math.exp(-log_mu / 3)
        return [v, gravity - drag, -sigma * drag * v]

    def gone(t, y):
        return y[2] - GONE
    gone.terminal = True

    out = np.empty((3, times.size))
    for mask, end in ((times >= t0, times.max(initial=t0)), (times < t0, times.min(initial=t0))):
        if not np.any(mask):
            continue
        if end == t0:
            out[:, mask] = np.array([[s0], [v0], [0.0]])
            continue
        # LSODA at 1e-8 holds positions to a few millimetres at a fifth of what DOP853 at 1e-9 cost
        solution = sp.integrate.solve_ivp(derivative, (t0, end), [s0, v0, 0.0], method='LSODA', dense_output=True,
                                          rtol=1e-8, atol=[1e-3, 1e-5, 1e-8], events=gone if end > t0 else None)
        if solution.status == -1:
            raise SolveError(f"The flight could not be integrated: {solution.message}")
        reached = solution.t[-1]
        clipped = np.clip(times[mask], min(t0, reached), max(t0, reached))
        out[:, mask] = solution.sol(clipped)
    return out[0], out[1], out[2]


def fit(job, sights, along, range_, sine, point, direction, linear, owner) -> dict:
    """
    The single-body motion along the line, the clocks with it, and each observer's jitter.

    `linear` is the constant-speed solution the fit starts from: (s0, v, offsets, rates). Returns what
    solve() needs: the parameters, their covariance, the clocks, the residuals along the line, chi2,
    the degrees of freedom, the jitter used for every point, and the model's speed at each point.
    """
    air = AlongLine(point, direction, along, job.atmosphere)
    t0 = float(sights.second.min())
    spatial = range_ * sights.sigma / sine
    given = np.isfinite(sights.time_sigma)
    jitter = np.where(given, sights.time_sigma, 0.0)
    estimate = job.jitter == 'estimate' and not np.all(given)

    observers = list(owner)
    has_rate = [owner[k][1] is not None for k in observers]
    n_clock = len(observers) + sum(has_rate)

    def unpack(x):
        s0, v0, log_k, log_sigma = x[:4]
        offsets = np.zeros(len(job.observers))
        rates = np.zeros(len(job.observers))
        rest = iter(x[4:])
        for k, rated in zip(observers, has_rate, strict=True):
            offsets[k] = next(rest)
            if rated:
                rates[k] = next(rest)
        return s0, v0, 10 ** log_k, 10 ** log_sigma, offsets, rates

    def corrected_times(offsets, rates):
        return (sights.second + offsets[sights.observer]
                + rates[sights.observer] * (sights.second - sights.centre[sights.observer]))

    def model(x, air_=air):
        s0, v0, k, sigma, offsets, rates = unpack(x)
        times = corrected_times(offsets, rates)
        s, v, log_mu = fly(air_, t0, s0, v0, k, sigma, times)
        return s, v, log_mu

    def residuals(x, jitter, along_=along, spatial_=spatial, air_=air):
        s, v, _ = model(x, air_)
        return (along_ - s) / np.sqrt(spatial_ ** 2 + (v * jitter) ** 2)

    s_lin, v_lin, offsets_lin, rates_lin = linear
    clocks = []
    for k, rated in zip(observers, has_rate, strict=True):
        clocks.append(offsets_lin[k])
        if rated:
            clocks.append(rates_lin[k])
    lower = [-np.inf, SPEED[0], LOG_K[0], LOG_SIGMA[0]] + [-np.inf] * n_clock
    upper = [np.inf, SPEED[1], LOG_K[1], LOG_SIGMA[1]] + [np.inf] * n_clock

    steps = [STEPS['s0'], STEPS['v0'], STEPS['log_k'], STEPS['log_sigma']]
    for rated in has_rate:
        steps.append(STEPS['offset'])
        if rated:
            steps.append(STEPS['rate'])
    steps = np.array(steps)

    def jacobian(x, jitter):
        base = residuals(x, jitter)
        columns = []
        for index, step in enumerate(steps):
            # Forwards unless that leaves the bounds
            step = step if x[index] + step <= upper[index] else -step
            moved = x.copy()
            moved[index] += step
            columns.append((residuals(moved, jitter) - base) / step)
        return np.column_stack(columns)

    def solve_from(x0, jitter):
        return sp.optimize.least_squares(residuals, x0, jac=jacobian, args=(jitter,), bounds=(lower, upper),
                                         method='trf', x_scale='jac', xtol=1e-12, ftol=1e-12, gtol=1e-12,
                                         max_nfev=400)

    # From the constant-speed solution, at a few strengths of drag: a meteoroid that barely slows
    # leaves K and sigma loosely tied, and the best start is the one that ends lowest
    s_start = s_lin + v_lin * t0
    best = None
    for log_k, log_sigma in STARTS:
        x0 = np.array([s_start, min(max(v_lin, SPEED[0] * 1.01), SPEED[1] * 0.99), log_k, log_sigma] + clocks)
        attempt = solve_from(x0, jitter)
        if best is None or attempt.cost < best.cost:
            best = attempt
    result = best

    spent = len(along) / max(len(along) - result.x.size, 1)
    for _ in range(10 if estimate else 0):
        s, v, _ = model(result.x)
        residual = along - s
        updated = jitter.copy()
        for k in range(len(job.observers)):
            mine = (sights.observer == k) & ~given
            if np.count_nonzero(mine) < 4:
                continue
            excess = np.mean(spent * residual[mine] ** 2 - spatial[mine] ** 2)
            updated[mine] = math.sqrt(max(excess, 0.0)) / max(float(np.median(np.abs(v[mine]))), 1.0)
        moved = np.max(np.abs(updated - jitter))
        jitter = updated
        result = solve_from(result.x, jitter)
        if moved < 1e-7:
            break

    if not result.success:
        raise SolveError(f"The ablation model did not converge: {result.message}")
    chi2 = float(np.sum(result.fun ** 2))
    dof = len(along) - result.x.size
    if dof <= 0:
        raise JobError(f"{len(along)} points cannot fix a decelerating flight and its clocks with anything to spare")
    variance = 1.0 if job.sigma_given else chi2 / dof
    free, held = _determined(result)
    try:
        reduced = np.linalg.inv(result.jac[:, free].T @ result.jac[:, free]) * variance
    except np.linalg.LinAlgError:
        raise SolveError("The ablation model is singular: its speed and clocks cannot be told apart") from None
    # What the data cannot fix is held where the fit left it: no uncertainty of its own, and none
    # passed on to the rest
    covariance = np.zeros((result.x.size, result.x.size))
    covariance[np.ix_(free, free)] = reduced

    s, v, log_mu = model(result.x)
    return {
        'x': result.x, 'jac': result.jac, 'free': free, 'held': held, 'covariance': covariance, 'unpack': unpack,
        'residual': along - s,
        'chi2': chi2,
        'dof': dof, 'jitter': jitter, 'speeds': v, 'log_mu': log_mu, 't0': t0, 'air': air,
        'residuals': residuals, 'observers': observers, 'has_rate': has_rate,
    }


def _determined(result) -> tuple[list[int], list[int]]:
    """
    Which parameters the data fix, and which they do not: log K and log sigma pinned at a bound, or so
    loosely tied that the normal matrix is singular with them. A meteoroid that barely slows where it
    was seen says nothing about how it would have slowed: there K and sigma are not a result, and
    holding them keeps them from smearing an infinite uncertainty over the speed and the clocks.
    """
    n = result.x.size
    held = [index for index in (2, 3) if result.active_mask[index] != 0]
    for candidate in ([], [3], [2, 3]):
        trial = sorted(set(held) | set(candidate))
        free = [index for index in range(n) if index not in trial]
        normal = result.jac[:, free].T @ result.jac[:, free]
        if np.linalg.cond(normal) < 1e13:
            return free, trial
    return free, trial


def line_sensitivity(fitted, jitter, moved) -> np.ndarray:
    """
    How the fitted parameters move with the line, by the implicit function theorem: G = -(JtJ)^-1 Jt
    dr/dline, the residuals' derivative found by moving the line and nothing else. `moved(h)` gives
    (along, spatial, air) for the line moved by h in its four parameters.
    """
    jac = fitted['jac'][:, fitted['free']]
    columns = []
    for h in np.eye(4) * 1e-6:
        plus = fitted['residuals'](fitted['x'], jitter, *moved(h))
        minus = fitted['residuals'](fitted['x'], jitter, *moved(-h))
        columns.append((plus - minus) / 2e-6)
    derivative = np.column_stack(columns)
    sensitivity = np.zeros((fitted['x'].size, 4))
    sensitivity[fitted['free']] = -np.linalg.solve(jac.T @ jac, jac.T @ derivative)
    return sensitivity
