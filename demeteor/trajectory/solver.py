"""
A meteor's trajectory from lines of sight: least squares, in two stages.

**Geometry**, which needs no clock. Each observer sees the meteor in a plane through itself and the
trajectory; a line of sight off that plane is off by arcsin(d·n), n the plane's normal, and that is
the residual, one per point, divided by the point's sigma. The line -- a direction and an offset,
four parameters -- starts where the two observers' best-fitting planes meet (Ceplecha's method, the
pair crossing at the widest angle) and is refined by `scipy.optimize.least_squares`. Nothing about
when a point was seen enters, which is the point: clocks are the least reliable thing here.

**Timing.** Each line of sight crosses the line at some distance s along it. The model says
s = s0 + v (t + Δt_k), Δt_k the offset of observer k's clock, held at zero for the reference -- or,
with clock 'drift', Δt_k = a_k + b_k (t - t_k), a clock that runs linearly but at its own rate. Both
are linear in (s0, v, v·a_k, v·b_k) and solved directly. A point's weight is how well its line of sight fixes
s: an observer looking along the trajectory pins the direction and not the distance, and its
along-track uncertainty is range·σ / sin(angle between sight and line).

Errors come from the covariance of each stage, from the Jacobian of the first and the normal matrix of
the second, scaled by the reduced χ² where sigma was not given. The timing is solved on the fitted
line, so the line's own uncertainty is carried into the timing's by how the timing moves with it.

The result is an `amos-trajectory/1` document, made of plain numbers:

    format, software, epoch             the earliest reported time, which the model's time is from
    model:      name 'linear', parameters {s0 [m], v [m/s]}, line {point, direction} (ITRS)
    speed:      {value, sigma} [m/s]
    radiant:    where it comes from: itrs (unit vector), right_ascension, declination, their sigmas
                [deg], frame 'GCRS' -- the observed radiant, with no correction for the Earth's
                rotation or gravity, which belongs to an orbit
    begin, end: the first and last measured points along the line: time, ITRS x/y/z, latitude,
                longitude, height
    convergence: the angle between each pair of observers' planes [deg], and the largest
    residuals:  rms_angle [deg], rms_along [m], chi2 and degrees of freedom of each stage,
                sigma_estimated
    reference:  the observer whose clock is held
    observers:  per observer: id, clock {model, offset, sigma} [s], rms_angle, rms_along, and its
                points: time as reported, corrected time, the point on the line (ITRS and geodetic),
                range, along_track, residual_angle [deg, signed], residual_perpendicular [m, the gap
                between the sight and the line], residual_along [m, measured minus model], and
                absolute_magnitude where an apparent one was given
    warnings:   facts a caller may want to judge by; this module judges nothing

Whether any of it is good enough is the caller's business, as with the plate fit: the caller knows
which cameras these are.
"""
import datetime
import itertools
import math

import numpy as np
import scipy as sp
from astropy import units as u
from astropy.coordinates import GCRS, ITRS, CartesianRepresentation
from astropy.time import Time

from .documents import RESULT_FORMAT, SOFTWARE, Job, JobError, SolveError, iso, read_job
from . import ablation
from .geodesy import ecef, geodetic, line_of_sight

#: Planes crossing at less than this cannot fix a line at all [rad]: 0.01 degrees
DEGENERATE = math.radians(0.01)


def _unit(vector):
    return vector / np.linalg.norm(vector, axis=-1, keepdims=True)


def _perpendicular_basis(direction):
    """ Two unit vectors perpendicular to a unit vector and to each other. """
    helper = np.array([1.0, 0, 0]) if abs(direction[0]) < 0.9 else np.array([0, 1.0, 0])
    first = _unit(np.cross(direction, helper))
    return first, np.cross(direction, first)


class _Sights:
    """ Every point of every observer, flattened, with which observer it belongs to. """
    def __init__(self, job: Job):
        self.job = job
        self.origins, self.directions, self.sigmas, self.owner, self.seconds = [], [], [], [], []
        self.time_sigmas, self.centres = [], []
        for k, observer in enumerate(job.observers):
            origin = ecef(observer.latitude, observer.longitude, observer.height)
            self.origins.append(np.broadcast_to(origin, (len(observer.times), 3)))
            altitude = observer.altitude if job.refraction is None else job.refraction.geometric(observer.altitude)
            self.directions.append(line_of_sight(observer.latitude, observer.longitude, altitude, observer.azimuth))
            self.sigmas.append(np.radians(observer.sigma) if job.sigma_given else np.ones(len(observer.times)))
            self.owner.append(np.full(len(observer.times), k))
            self.seconds.append(job.seconds(observer))
            self.time_sigmas.append(observer.time_sigma)
            # Where a drifting clock's offset is quoted: mid-sighting, where it and the rate are
            # least correlated
            self.centres.append(float(np.mean(self.seconds[-1])))
        self.origin = np.concatenate(self.origins)
        self.direction = np.concatenate(self.directions)
        self.sigma = np.concatenate(self.sigmas)
        self.observer = np.concatenate(self.owner)
        self.second = np.concatenate(self.seconds)
        self.time_sigma = np.concatenate(self.time_sigmas)
        self.centre = np.array(self.centres)


def _plane_normal(directions):
    """ The normal of the plane through the origin that the directions lie closest to. """
    return np.linalg.svd(directions)[2][-1]


def _starting_line(job: Job, sights: _Sights):
    normals = [_plane_normal(directions) for directions in sights.directions]
    origins = [origins[0] for origins in sights.origins]
    best = None
    for i, j in itertools.combinations(range(len(normals)), 2):
        crossing = math.asin(min(1.0, np.linalg.norm(np.cross(normals[i], normals[j]))))
        if best is None or crossing > best[0]:
            best = (crossing, i, j)
    crossing, i, j = best
    if crossing < DEGENERATE:
        raise SolveError(f"Every pair of observers sees the meteor in nearly the same plane "
                         f"(at most {math.degrees(crossing):.4f} degrees apart): no line can be fixed")
    direction = _unit(np.cross(normals[i], normals[j]))
    matrix = np.array([normals[i], normals[j], direction])
    target = np.array([normals[i] @ origins[i], normals[j] @ origins[j], direction @ (origins[i] + origins[j]) / 2])
    return np.linalg.solve(matrix, target), direction


class _Line:
    """ A line parametrised by four numbers about a starting one: a tilt of the direction, a shift. """
    def __init__(self, point, direction):
        self.point0, self.direction0 = point, direction
        self.e1, self.e2 = _perpendicular_basis(direction)

    def __call__(self, parameters):
        a, b, c, d = parameters
        direction = _unit(self.direction0 + a * self.e1 + b * self.e2)
        point = self.point0 + c * self.e1 + d * self.e2
        # The point nearest the old one along the new line, so that it stays a fixed point of it
        return point - ((point - self.point0) @ direction) * direction, direction


def _angular_residuals(point, direction, sights: _Sights):
    """ arcsin(d·n) for every sight, n the normal of the plane through its observer and the line. """
    cross = np.cross(point - sights.origin, direction)
    length = np.linalg.norm(cross, axis=1)
    # A line through an observer leaves that observer no plane: the worst residual there is, rather
    # than a NaN that would stop the optimiser dead
    normal = cross / np.where(length > 0, length, 1.0)[:, None]
    residual = np.arcsin(np.clip(np.einsum('ij,ij->i', sights.direction, normal), -1, 1))
    return np.where(length > 0, residual, math.pi / 2)


def _closest(point, direction, sights: _Sights):
    """
    Where each sight passes the line: the point on the line, the distance along the line from
    `point`, the range from the observer, and the gap between the two at their closest.
    """
    w = sights.origin - point
    b = sights.direction @ direction
    d = w @ direction
    e = np.einsum('ij,ij->i', sights.direction, w)
    denominator = 1 - b ** 2
    if np.any(denominator < 1e-12):
        raise SolveError("A line of sight runs along the trajectory itself")
    along = (d - b * e) / denominator
    range_ = (b * d - e) / denominator
    on_line = point + np.outer(along, direction)
    on_sight = sights.origin + range_[:, None] * sights.direction
    return on_line, along, range_, np.linalg.norm(on_line - on_sight, axis=1), np.sqrt(denominator)


def _geometry(job: Job, sights: _Sights):
    point, direction = _starting_line(job, sights)
    line = _Line(point, direction)
    # Scale: a radian of tilt, and a shift in tens of kilometres, are what the optimiser moves by
    scale = np.array([1e-2, 1e-2, 1e4, 1e4])

    def residuals(parameters):
        return _angular_residuals(*line(parameters * scale), sights) / sights.sigma

    fit = sp.optimize.least_squares(residuals, np.zeros(4), loss=job.loss, method='trf', x_scale=1.0,
                                    xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=2000)
    if not fit.success:
        raise SolveError(f"The geometry did not converge: {fit.message}")

    point, direction = line(fit.x * scale)
    chi2 = float(np.sum(fit.fun ** 2))
    dof = len(fit.fun) - 4
    if dof <= 0:
        raise JobError(f"{len(fit.fun)} points cannot fix the four numbers of a line with anything to spare")
    variance = 1.0 if job.sigma_given else chi2 / dof
    try:
        covariance = np.linalg.inv(fit.jac.T @ fit.jac) * variance
    except np.linalg.LinAlgError:
        raise SolveError("The geometry is singular: the observers do not fix the line") from None

    # The direction's covariance, through the parametrisation, by central differences
    steps = np.eye(4) * 1e-7
    gradient = np.column_stack([(line((fit.x + h) * scale)[1] - line((fit.x - h) * scale)[1]) / 2e-7
                                for h in steps])
    direction_covariance = gradient @ covariance @ gradient.T

    def line_at(x):
        return line(x * scale)

    return point, direction, chi2, dof, variance, direction_covariance, line_at, fit.x, covariance


def _timing(job: Job, sights: _Sights, along, range_, sine, speed=None):
    """
    s = s0 + v (t + a_k + b_k (t - t_k)), linear in (s0, v, v a_k, v b_k) and solved directly.

    a_k is observer k's clock offset and b_k its rate, quoted at t_k, the middle of its sighting; the
    reference has neither, and with clock 'offset' nobody has a rate. Returns the solution, its
    covariance, which columns are whose ({observer: (offset column, rate column or None)}), the
    residuals along the line, χ² and the degrees of freedom.

    Each point weighs by how well it fixes its distance along the line: its direction's sigma at its
    range, spread along the line by 1 / sin(angle between sight and line), and, given a speed, its
    timestamp's own sigma at that speed.
    """
    k = len(job.observers)
    reference = [observer.id for observer in job.observers].index(job.reference)
    free = [index for index in range(k) if index != reference] if job.clock != 'fixed' else []

    columns = [np.ones_like(along), sights.second]
    owner = {}
    for index in free:
        mine = (sights.observer == index).astype(float)
        owner[index] = [len(columns), None]
        columns.append(mine)
        if job.clock == 'drift':
            owner[index][1] = len(columns)
            columns.append(mine * (sights.second - sights.centre[index]))
    design = np.column_stack(columns)
    uncertainty = range_ * sights.sigma / sine
    if speed is not None:
        uncertainty = np.hypot(uncertainty, abs(speed) * np.nan_to_num(sights.time_sigma))
    weight = 1 / uncertainty
    solution, *_ = np.linalg.lstsq(design * weight[:, None], along * weight, rcond=None)
    residual = along - design @ solution
    chi2 = float(np.sum((residual * weight) ** 2))
    dof = len(along) - design.shape[1]
    if dof <= 0:
        raise JobError(f"{len(along)} points cannot fix a speed and {design.shape[1] - 2} clock parameters "
                       f"with anything to spare")
    variance = 1.0 if job.sigma_given else chi2 / dof
    try:
        covariance = np.linalg.inv((design * weight[:, None]).T @ (design * weight[:, None])) * variance
    except np.linalg.LinAlgError:
        raise SolveError("The timing is singular: the clocks and the speed cannot be told apart") from None
    return solution, covariance, owner, residual, chi2, dof


def _deming(job: Job, sights: _Sights, along, range_, sine, start):
    """
    The timing again, with the timestamps' own errors in it, and those errors estimated.

    A frame is exposed on its camera's grid and stamped with an error of its own, so it is the time,
    the regressor, that is noisy. Least squares with the speed held in the weights then flattens the
    slope -- by v σ_t² / var(t), a quarter of a sigma at 5 ms -- and the fit that does not is Deming's:
    each residual over sqrt(σ_s² + v² σ_t²) with v free in it. σ_s is the sky noise along the track,
    range σ / sin(angle to the line); σ_t is the observer's jitter.

    Where a point's time_sigma was not given and jitter is 'estimate', each observer's is the scatter
    along the track that the sky noise does not explain, by moments, alternated with the fit until
    neither moves. Returns what _timing does, and the jitter used for every point.
    """
    solution, _, owner, *_ = start
    spatial = range_ * sights.sigma / sine
    given = np.isfinite(sights.time_sigma)
    jitter = np.where(given, sights.time_sigma, 0.0)
    estimate = job.jitter == 'estimate' and not np.all(given)
    design = _design(job, sights, owner)

    def fit(beta, jitter):
        def residuals(b):
            return (along - design @ b) / np.sqrt(spatial ** 2 + (b[1] * jitter) ** 2)
        result = sp.optimize.least_squares(residuals, beta, method='lm', xtol=1e-13, ftol=1e-13, gtol=1e-13)
        return result.x, result

    beta, result = fit(solution, jitter)
    # Residuals spread less than the noise by the parameters the fit spends on them
    spent = len(along) / max(len(along) - design.shape[1], 1)
    for _ in range(50):
        if not estimate:
            break
        residual = along - design @ beta
        updated = jitter.copy()
        for k in range(len(job.observers)):
            mine = (sights.observer == k) & ~given
            if np.count_nonzero(mine) < 4:
                continue
            excess = np.mean(spent * residual[mine] ** 2 - spatial[mine] ** 2)
            updated[mine] = math.sqrt(max(excess, 0.0)) / abs(beta[1])
        moved = np.max(np.abs(updated - jitter))
        jitter = updated
        beta, result = fit(beta, jitter)
        if moved < 1e-7:
            break

    residual = along - design @ beta
    chi2 = float(np.sum(result.fun ** 2))
    dof = len(along) - design.shape[1]
    variance = 1.0 if job.sigma_given else chi2 / dof
    try:
        covariance = np.linalg.inv(result.jac.T @ result.jac) * variance
    except np.linalg.LinAlgError:
        raise SolveError("The timing is singular: the clocks and the speed cannot be told apart") from None
    return beta, covariance, owner, residual, chi2, dof, jitter


def _design(job: Job, sights: _Sights, owner):
    """ The timing's design matrix for the columns `owner` names, as _timing builds it. """
    columns = [np.ones_like(sights.second), sights.second]
    for index, (_, rate_column) in owner.items():
        mine = (sights.observer == index).astype(float)
        columns.append(mine)
        if rate_column is not None:
            columns.append(mine * (sights.second - sights.centre[index]))
    return np.column_stack(columns)


def _radiant(direction, covariance, epoch: datetime.datetime) -> dict:
    """ -direction in GCRS, as right ascension and declination with their sigmas. """
    # A rotation, so it is the rotation's matrix that is wanted: ITRS to GCRS of the three axes. Both
    # frames are geocentric, so astropy adds no aberration, and an axis is as good as a position.
    obstime = Time(epoch)
    axes = ITRS(CartesianRepresentation(np.eye(3) * u.m), obstime=obstime).transform_to(GCRS(obstime=obstime))
    rotation = axes.cartesian.xyz.to_value(u.m)               # columns are the images of the axes
    radiant = rotation @ -direction
    rotated = rotation @ covariance @ rotation.T

    ra = math.atan2(radiant[1], radiant[0]) % math.tau
    dec = math.asin(np.clip(radiant[2], -1, 1))
    east = np.array([-math.sin(ra), math.cos(ra), 0.0])
    north = np.array([-math.sin(dec) * math.cos(ra), -math.sin(dec) * math.sin(ra), math.cos(dec)])
    itrs = -direction
    return {
        'itrs': {'x': float(itrs[0]), 'y': float(itrs[1]), 'z': float(itrs[2])},
        'frame': 'GCRS',
        'right_ascension': math.degrees(ra),
        'declination': math.degrees(dec),
        # On the sky, so a radiant near the pole does not get an enormous sigma in right ascension
        'sigma_right_ascension': math.degrees(math.sqrt(max(east @ rotated @ east, 0.0))) / max(math.cos(dec), 1e-12),
        'sigma_declination': math.degrees(math.sqrt(max(north @ rotated @ north, 0.0))),
        'sigma_on_sky': math.degrees(math.sqrt(max(np.trace(rotated), 0.0))),
    }


def _position(point) -> dict:
    latitude, longitude, height = geodetic(point)
    return {'x': float(point[0]), 'y': float(point[1]), 'z': float(point[2]),
            'latitude': float(latitude), 'longitude': float(longitude), 'height': float(height)}


def solve(document: dict) -> dict:
    """ An amos-trajectory-job/1 in, an amos-trajectory/1 out. Raises JobError or SolveError. """
    job = read_job(document)
    sights = _Sights(job)
    warnings = []
    if not job.sigma_given:
        warnings.append("No sigma was given: every point weighs the same, and sigma is estimated from the residuals")

    (point, direction, chi2_geometry, dof_geometry, variance, direction_covariance,
     line_at, line_parameters, line_covariance) = _geometry(job, sights)
    on_line, along, range_, gap, sine = _closest(point, direction, sights)
    if np.any(range_ <= 0):
        raise SolveError("The trajectory lies behind an observer: the solution is not one")
    # Without a sigma the geometry estimated one, in radians, from its own scatter; the timing
    # weighs by it in turn
    sigma_scale = math.sqrt(variance)
    if not job.sigma_given:
        sights.sigma = sights.sigma * sigma_scale

    solution, covariance, owner, residual, chi2_timing, dof_timing = _timing(job, sights, along, range_, sine)
    orientation = 1.0
    if solution[1] < 0:
        # It flew the other way along the line than the starting direction pointed
        orientation = -1.0
        direction, along = -direction, -along
        solution, covariance, owner, residual, chi2_timing, dof_timing = _timing(job, sights, along, range_, sine)
    # The timestamps' own errors, given or estimated, and the fit that is not biased by them. What the
    # job gave is kept apart: a motion model fitted later estimates its own, since a constant speed
    # reads a deceleration it cannot follow as jitter
    given_time_sigma = sights.time_sigma.copy()
    start = (solution, covariance, owner, residual, chi2_timing, dof_timing)
    solution, covariance, owner, residual, chi2_timing, dof_timing, jitter = _deming(
        job, sights, along, range_, sine, start)
    sights.time_sigma = jitter
    speed = solution[1]

    # The timing is solved on the fitted line, and the line is uncertain too: every observer's
    # distances along it shift with it, nearly by a constant each, which is just what an offset
    # absorbs. Left out, the offsets' sigmas came out a third too small (pulls of 1.5 over sixty
    # vamos meteors). The two stages see the noise across and along the path, which are
    # independent, so the line's part adds: G C Gt, G how the timing moves with the line.
    def timing_for(parameters):
        moved_point, moved_direction = line_at(parameters)
        _, moved_along, moved_range, _, moved_sine = _closest(moved_point, orientation * moved_direction, sights)
        return _timing(job, sights, moved_along, moved_range, moved_sine, speed)[0]

    step = 1e-6
    sensitivity = np.column_stack([(timing_for(line_parameters + h) - timing_for(line_parameters - h)) / (2 * step)
                                   for h in np.eye(4) * step])
    covariance = covariance + sensitivity @ line_covariance @ sensitivity.T
    s0, v = solution[0], solution[1]
    def ratio(column):
        """ c / v and its sigma, by the delta method, c being the solution's `column` """
        c = solution[column]
        variance_ = (covariance[column, column] / v ** 2 + c ** 2 * covariance[1, 1] / v ** 4
                     - 2 * c * covariance[1, column] / v ** 3)
        return c / v, math.sqrt(max(variance_, 0.0))

    offsets, offset_sigmas = np.zeros(len(job.observers)), np.zeros(len(job.observers))
    rates, rate_sigmas = np.zeros(len(job.observers)), np.zeros(len(job.observers))
    for index, (offset_column, rate_column) in owner.items():
        offsets[index], offset_sigmas[index] = ratio(offset_column)
        if rate_column is not None:
            rates[index], rate_sigmas[index] = ratio(rate_column)

    speed_sigma = math.sqrt(max(float(covariance[1, 1]), 0.0))
    point_speeds = np.full(along.shape, v)
    parameters = {'s0': float(s0), 'v': float(v)}

    if job.model == 'ablation':
        sights.time_sigma = given_time_sigma
        fitted = ablation.fit(job, sights, along, range_, sine, point, direction, (s0, v, offsets, rates), owner)

        def moved(h):
            moved_point, moved_direction = line_at(line_parameters + h)
            moved_direction = orientation * moved_direction
            _, moved_along, moved_range, _, moved_sine = _closest(moved_point, moved_direction, sights)
            return (moved_along, moved_range * sights.sigma / moved_sine,
                    ablation.AlongLine(moved_point, moved_direction, moved_along, job.atmosphere))

        sensitivity = ablation.line_sensitivity(fitted, fitted['jitter'], moved)
        fitted_covariance = fitted['covariance'] + sensitivity @ line_covariance @ sensitivity.T
        x = fitted['x']
        s0, v, k, sigma_ablation, offsets, rates = fitted['unpack'](x)
        errors = np.sqrt(np.maximum(np.diag(fitted_covariance), 0.0))
        offset_sigmas, rate_sigmas = np.zeros(len(job.observers)), np.zeros(len(job.observers))
        column = 4
        for index, rated in zip(fitted['observers'], fitted['has_rate'], strict=True):
            offset_sigmas[index] = errors[column]
            column += 1
            if rated:
                rate_sigmas[index] = errors[column]
                column += 1
        speed_sigma = float(errors[1])
        residual, chi2_timing, dof_timing = fitted['residual'], fitted['chi2'], fitted['dof']
        jitter = fitted['jitter']
        sights.time_sigma = jitter
        point_speeds = fitted['speeds']
        parameters = {
            't0': float(fitted['t0']), 's0': float(s0), 'v0': float(v),
            'k': float(k), 'log10_k_sigma': None if 2 in fitted['held'] else float(errors[2]),
            'sigma': float(sigma_ablation), 'log10_sigma_sigma': None if 3 in fitted['held'] else float(errors[3]),
            'atmosphere': job.atmosphere,
            # How much of the meteoroid the model has left at the last measured point
            'mass_left': float(np.exp(np.min(fitted['log_mu']))),
        }
        if fitted['held']:
            names = {2: 'K', 3: 'sigma'}
            warnings.append(f"No measurable {'deceleration' if 2 in fitted['held'] else 'ablation'}: "
                            f"{' and '.join(names[index] for index in fitted['held'])} held where the fit left "
                            f"{'them' if len(fitted['held']) > 1 else 'it'}, without an uncertainty")

    angle = _angular_residuals(point, direction, sights)
    corrected = (sights.second + offsets[sights.observer]
                 + rates[sights.observer] * (sights.second - sights.centre[sights.observer]))
    begin, end = int(np.argmin(along)), int(np.argmax(along))

    def at(index):
        return {'time': iso(job.epoch + datetime.timedelta(seconds=float(corrected[index]))),
                **_position(on_line[index])}

    convergence = []
    normals = [_unit(np.cross(observer_origin[0] - point, direction)) for observer_origin in sights.origins]
    for i, j in itertools.combinations(range(len(job.observers)), 2):
        crossing = math.degrees(math.asin(min(1.0, np.linalg.norm(np.cross(normals[i], normals[j])))))
        convergence.append({'observers': [job.observers[i].id, job.observers[j].id], 'angle': crossing})

    observers = []
    for k, observer in enumerate(job.observers):
        mine = np.flatnonzero(sights.observer == k)
        points = []
        for index, magnitude in zip(mine, observer.magnitude, strict=True):
            entry = {
                'time': iso(observer.times[index - mine[0]]),
                'corrected_time': iso(job.epoch + datetime.timedelta(seconds=float(corrected[index]))),
                **_position(on_line[index]),
                'range': float(range_[index]),
                'along_track': float(along[index]),
                'residual_angle': math.degrees(float(angle[index])),
                'residual_perpendicular': float(gap[index]),
                'residual_along': float(residual[index]),
                'speed': float(point_speeds[index]),
            }
            if math.isfinite(magnitude):
                entry['absolute_magnitude'] = float(magnitude - 5 * math.log10(range_[index] / 100e3))
            points.append(entry)
        observers.append({
            'id': observer.id,
            'clock': {'model': job.clock, 'offset': float(offsets[k]), 'sigma': float(offset_sigmas[k]),
                      'jitter': float(np.max(jitter[mine])) if len(mine) else 0.0,
                      'jitter_estimated': bool(job.jitter == 'estimate'
                                               and not np.all(np.isfinite(job.observers[k].time_sigma)))}
                     | ({'rate': float(rates[k]), 'rate_sigma': float(rate_sigmas[k]),
                         'at': iso(job.epoch + datetime.timedelta(seconds=float(sights.centre[k])))}
                        if job.clock == 'drift' else {}),
            'rms_angle': math.degrees(math.sqrt(float(np.mean(angle[mine] ** 2)))),
            'rms_along': math.sqrt(float(np.mean(residual[mine] ** 2))),
            'points': points,
        })
        if len(mine) < 3:
            warnings.append(f"Observer {observer.id} has {len(mine)} points: its plane is fixed by them exactly")

    return {
        'format': RESULT_FORMAT,
        'software': SOFTWARE,
        'epoch': iso(job.epoch),
        'model': {
            'name': job.model,
            'parameters': parameters,
            'line': {
                'point': {'x': float(point[0]), 'y': float(point[1]), 'z': float(point[2])},
                'direction': {'x': float(direction[0]), 'y': float(direction[1]), 'z': float(direction[2])},
            },
        },
        # For 'ablation', the speed at the first measured point, which is as near the entry speed as
        # the data come; for 'linear', the one speed there is
        'speed': {'value': float(v), 'sigma': speed_sigma},
        'radiant': _radiant(direction, direction_covariance, job.epoch),
        'begin': at(begin),
        'end': at(end),
        'convergence': {'pairs': convergence, 'largest': max(pair['angle'] for pair in convergence)},
        'residuals': {
            'rms_angle': math.degrees(math.sqrt(float(np.mean(angle ** 2)))),
            'rms_along': math.sqrt(float(np.mean(residual ** 2))),
            'chi2_geometry': chi2_geometry, 'dof_geometry': dof_geometry,
            'chi2_timing': chi2_timing, 'dof_timing': dof_timing,
            'sigma_estimated': not job.sigma_given,
            'sigma_scale': sigma_scale,
        },
        'reference': job.reference,
        'observers': observers,
        'warnings': warnings,
    }


def resample(result: dict, seconds) -> np.ndarray:
    """
    Where the model puts the meteor at these seconds after the epoch, on the reference clock: ITRS
    positions, (N, 3). The reduced output -- an even curve for drawing -- computed from the stored
    model rather than stored instead of the measurements.
    """
    model = result['model']
    point = np.array([model['line']['point'][axis] for axis in 'xyz'])
    direction = np.array([model['line']['direction'][axis] for axis in 'xyz'])
    seconds = np.asarray(seconds, dtype=float)
    parameters = model['parameters']
    if model['name'] == 'linear':
        s = parameters['s0'] + parameters['v'] * seconds
    elif model['name'] == 'ablation':
        along = np.array([point_['along_track'] for observer in result['observers'] for point_ in observer['points']])
        air = ablation.AlongLine(point, direction, along, parameters['atmosphere'])
        s, _, _ = ablation.fly(air, parameters['t0'], parameters['s0'], parameters['v0'], parameters['k'],
                               parameters['sigma'], seconds)
    else:
        raise ValueError(f"No resampling for model {model['name']!r}")
    return point + np.outer(s, direction)
