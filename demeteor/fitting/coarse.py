"""
A first solution, for a baseline too far out for the refinement to start from.

The refinement (driver.optimise) pairs every dot with the catalogue star nearest to it under the
baseline and then lets Nelder-Mead move twelve constants with that pairing fixed. Nelder-Mead
descends well; what it cannot do is change its mind about which star a dot is. A camera nudged by a
degree puts most dots nearest to the wrong star, and the descent then lands, precisely, on the
optimum of the wrong pairing.

So this finds the pairing first and leaves the plate to the optimiser. Everything happens on the
sensor, where a stale plate is simple: the catalogue is inverted through the baseline, and the camera
having moved since shows up as the dots being a rotated, scaled and shifted copy of where the stars
fell -- rotated about the zenith's point for a turn in azimuth, shifted for a tilt, scaled for a
radial constant that drifted. It is not exactly that, the lens being no pinhole, but the error is a
fraction of the shift itself, and the tolerance below swallows it.

For each rotation and scale on a grid, every dot votes for the shift that would put it on each star
within reach, in bins as wide as the tolerance; the right transform is the one where many dots agree,
and a wrong one gets the scattered few that chance gives. Votes are counted per *distinct dot*: a
score that a single dot can raise by sitting among many stars rewards nothing but crowding. The
winning pairs are then handed to Nelder-Mead fixed, for the six constants a moved camera changes,
and the plate it arrives at goes to the refinement, whose nearest stars are now the right ones.
"""
import logging
import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from demeteor.matching import Matcher
from demeteor.metrics import spherical
from demeteor.projections import BorovickaProjection

log = logging.getLogger('demeteor')

#: The constants a moved camera changes, by their place in BorovickaProjection's twelve: where the
#: optical axis meets the sensor (x0, y0), the turn about it (a0), the radial scale (V) and the tilt
#: of the zenith (epsilon, E). Only these, so that the radial polynomial's other four do not bend to
#: absorb a rotation before the rotation itself has been found; they are the refinement's. Fitting all
#: twelve here as well cost five times as long and recovered nothing more.
POINTING = np.array([True, True, True, False, False, True, False, False, False, False, True, True])

#: How many catalogue stars per dot are offered to the vote, brightest first. The dots are a
#: station's brightest stars, so their counterparts are among the brightest; a few times as many
#: leaves room for a detector reaching fainter than the catalogue's order would suggest, and not so
#: many that chance coincidences crowd the bins.
STARS_PER_DOT = 4


@dataclass
class Transform:
    """ Dots on the sensor mapped onto inverted stars: about `centre`, turned, scaled, then shifted """
    centre: NDArray
    rotation: float = 0.0
    scale: float = 1.0
    shift: NDArray = None

    def __call__(self, xy: NDArray) -> NDArray:
        c, s = math.cos(self.rotation), math.sin(self.rotation)
        turned = (xy - self.centre) @ np.array([[c, s], [-s, c]]) * self.scale + self.centre
        return turned if self.shift is None else turned + self.shift


def degrees_per_mm(plate: BorovickaProjection, centre: NDArray) -> float:
    """ The plate's angular scale near the zenith's point, by a finite difference """
    step = 0.05
    x = np.array([centre[0], centre[0] + step, centre[0]])
    y = np.array([centre[1], centre[1], centre[1] + step])
    z, a = plate(x, y)
    altaz = np.stack((math.tau / 4 - z, a), axis=1)
    across = spherical(altaz[0], altaz[1:])
    return float(np.degrees(np.mean(across)) / step)


def sensor_stars(matcher: Matcher, plate: BorovickaProjection, count: int, above: float,
                 near: tuple[NDArray, NDArray]) -> tuple[NDArray, NDArray]:
    """
    The brightest `count` catalogue stars above `above` degrees that the plate puts on the part of
    the sensor `near` covers -- a box, its lower and upper corners in millimetres -- inverted there.

    On the sensor first, brightest second: the brightest of the whole sky are mostly elsewhere for
    a camera that sees a fifth of it, and offered those, the vote never saw most dots' own stars.

    Returns their positions in millimetres and their indices into the whole catalogue, which is
    what a Matcher's pairing holds. Kept only where the plate takes them back to where they came
    from: past its fold a Borovička plate inverts a star to a point it does not project back from.
    """
    altaz = matcher.catalogue_altaz_np(masked=False)
    vmag = matcher.catalogue_vmag(masked=False)
    candidates = np.nonzero((altaz[:, 0] > math.radians(above)) & np.isfinite(vmag))[0]

    z, a = math.tau / 4 - altaz[candidates, 0], altaz[candidates, 1]
    x, y = plate.invert(z, a)
    back_z, back_a = plate(x, y)
    round_trip = spherical(np.stack((math.tau / 4 - back_z, back_a), axis=1), altaz[candidates])
    low, high = near
    with np.errstate(invalid='ignore'):
        good = (np.isfinite(x) & np.isfinite(y) & (round_trip < math.radians(0.01))
                & (x >= low[0]) & (x <= high[0]) & (y >= low[1]) & (y <= high[1]))
    brightest = np.argsort(vmag[candidates[good]], kind='stable')[:count]
    return np.stack((x[good][brightest], y[good][brightest]), axis=1), candidates[good][brightest]


def symmetric_grid(half: float, step: float) -> NDArray:
    """ 0, then outwards in both directions: ties go to the smaller change """
    n = math.ceil(half / step) if step > 0 else 0
    steps = np.arange(1, n + 1) * step
    return np.concatenate(([0.0], np.ravel(np.column_stack((steps, -steps)))))


def vote(dots: NDArray, tree: cKDTree, stars: NDArray, transform: Transform,
         reach: float, tolerance: float) -> tuple[int, NDArray | None]:
    """
    How many distinct dots agree on one shift, for this rotation and scale, and that shift.

    The shifts are binned `tolerance` wide and counted over boxes of two by two bins, so that a
    cluster on a bin edge is not split in half -- each dot once per box, however many stars it has
    in it, or a dot among many stars would outvote a transform that fits everything.
    """
    moved = transform(dots)
    neighbours = tree.query_ball_point(moved, r=reach)
    dot = np.repeat(np.arange(len(moved)), [len(n) for n in neighbours])
    if dot.size == 0:
        return 0, None
    star = np.concatenate([np.asarray(n, dtype=int) for n in neighbours])
    vectors = stars[star] - moved[dot]

    size = math.ceil(reach / tolerance) + 1
    width = 2 * size + 1
    cells = np.floor(vectors / tolerance).astype(int) + size
    # The four boxes each bin is in, by their lower corner
    corners = [cells - offset for offset in ((0, 0), (1, 0), (0, 1), (1, 1))]
    boxes = np.concatenate([c[:, 0] * width + c[:, 1] for c in corners])
    keys = np.unique(np.tile(dot, 4).astype(np.int64) * width * width + boxes)
    counts = np.bincount(keys % (width * width), minlength=width * width)
    best = int(np.argmax(counts))
    bx, by = divmod(best, width)

    inside = ((cells[:, 0] >= bx) & (cells[:, 0] <= bx + 1) &
              (cells[:, 1] >= by) & (cells[:, 1] <= by + 1))
    return int(counts[best]), np.median(vectors[inside], axis=0)


def search(dots: NDArray, stars: NDArray, centre: NDArray, *, reach: float, tolerance: float,
           rotation: float, scale: float) -> tuple[int, Transform]:
    """
    The rotation, scale and shift that most dots agree on. Lengths in millimetres, `rotation` in
    radians and `scale` as a fraction, both half-widths of what is searched.

    The grid is as fine as the tolerance at the dot furthest from the centre: one step of either
    moves no dot by more than a bin.
    """
    tree = cKDTree(stars)
    radius = max(float(np.max(np.hypot(*(dots - centre).T))), tolerance)
    best_score, best = -1, Transform(centre)
    for s in 1 + symmetric_grid(scale, tolerance / radius):
        for r in symmetric_grid(rotation, tolerance / radius):
            transform = Transform(centre, r, s)
            score, shift = vote(dots, tree, stars, transform, reach, tolerance)
            if score > best_score:
                best_score, best = score, Transform(centre, r, s, shift)
    return best_score, best


def pair(dots: NDArray, stars: NDArray, transform: Transform, tolerance: float) -> NDArray:
    """
    The star each dot lands on under `transform`, as an index into `stars`, or -1. A star claimed
    by two dots goes to the nearer, and the other is left out rather than paired twice.
    """
    distance, index = cKDTree(stars).query(transform(dots), distance_upper_bound=tolerance)
    index[~np.isfinite(distance)] = -1
    order = np.argsort(distance)
    seen = set()
    for i in order:
        if index[i] < 0:
            continue
        if index[i] in seen:
            index[i] = -1
        else:
            seen.add(index[i])
    return index


def prefit(matcher: Matcher, plate: BorovickaProjection, pairing: NDArray, iterations: int) -> BorovickaProjection:
    """
    Nelder-Mead on the pairs found, held fixed, for the pointing constants.

    `pairing` is an index into the whole catalogue for each dot, -1 for a dot without one. The
    matcher is left exactly as it was found: its dots' mask, its pairing and whether that was
    fixed, and its projection -- which Nelder-Mead otherwise leaves at the last plate it tried.
    """
    stars = matcher.sensor_data.stars
    mask = stars.mask.copy()
    kept = matcher.pairing.copy(), matcher.pairing_fixed, matcher.projection
    paired = pairing >= 0
    try:
        matcher.fix_pairing(True)
        stars.mask = mask & paired
        matcher.pairing = np.where(paired, pairing, 0)
        return BorovickaProjection(*matcher.minimize(x0=np.array(plate.as_tuple()), maxiter=iterations,
                                                     mask=POINTING, callback=None))
    finally:
        stars.mask = mask
        matcher.pairing, fixed, matcher._projection = kept
        matcher.fix_pairing(fixed)


def one_pass(matcher: Matcher, plate: BorovickaProjection, options: dict,
             *, first: bool) -> tuple[int, BorovickaProjection]:
    """
    The search from `plate`, and the pre-fit on what it found: how many dots agreed, and the plate.

    The first pass, from the baseline, leaves it exactly as it was when the search finds nothing
    better than the plate as it is, so a good baseline goes to the refinement untouched. The later
    ones fit regardless: near the answer the search agrees with the plate as it is, and refitting to
    the pairs it then finds is what carries a tilt the rest of the way.
    """
    dots = matcher.sensor_data.stars.xy[matcher.sensor_data.stars.mask]
    centre = np.array(plate.invert(np.array([1e-9]), np.array([0.0]))).ravel()
    per_mm = degrees_per_mm(plate, centre)
    reach = options['coarse_reach'] / per_mm
    tolerance = options['coarse_tolerance'] / per_mm

    above = max(0.0, (options['mask_low'] or 0.0) - options['coarse_reach'])
    # Where the dots are, and as far again as a star may have moved
    near = dots.min(axis=0) - reach, dots.max(axis=0) + reach
    stars, indices = sensor_stars(matcher, plate, STARS_PER_DOT * len(dots), above, near)
    if len(stars) < options['min_stars']:
        log.info(f"coarse: only {len(stars)} catalogue stars on the sensor")
        return 0, plate

    _, transform = search(dots, stars, centre, reach=reach, tolerance=tolerance,
                          rotation=math.radians(options['coarse_reach']), scale=options['coarse_scale'])
    found = pair(dots, stars, transform, tolerance)
    count = int(np.count_nonzero(found >= 0))
    unmoved = int(np.count_nonzero(pair(dots, stars, Transform(centre), tolerance) >= 0))
    # By a margin: on noisy dots a transform a hair from the identity can catch one or two more by
    # chance, and a prefit of six constants on those replaced even the true plate, a little worse
    if first and count <= unmoved + max(3, len(dots) // 20):
        log.info(f"coarse: {unmoved} of {len(dots)} dots already agree with the plate as it is")
        return unmoved, plate
    shift = transform.shift if transform.shift is not None else np.zeros(2)
    log.info(f"coarse: {count} of {len(dots)} dots agree on a turn of "
             f"{math.degrees(transform.rotation):+.2f} deg, scale {transform.scale:.4f} and a shift of "
             f"{np.hypot(*shift) * per_mm:.2f} deg on the sky")
    if count < options['min_stars']:
        return count, plate

    # Back to the whole catalogue and the whole set of dots, as the matcher indexes them
    pairing = np.full(matcher.sensor_data.stars.count, -1, dtype=int)
    pairing[np.nonzero(matcher.sensor_data.stars.mask)[0]] = np.where(found >= 0, indices[found], -1)
    return count, prefit(matcher, plate, pairing, options['iterations'])


def coarse(matcher: Matcher, baseline: BorovickaProjection, options: dict) -> BorovickaProjection:
    """
    A plate whose pairing can be trusted, from a baseline up to `coarse_reach` degrees out; the
    baseline itself if the dots do not agree on anything better.

    The options it reads, all degrees but the last: `coarse_reach`, how far on the sky a star may
    have moved, and how far in azimuth the camera may have turned; `coarse_tolerance`, how close a
    dot has to land to count; `coarse_scale`, the fraction the radial scale may have drifted by.

    Repeated from its own result while more dots agree each time, up to `coarse_passes`. A tilted
    camera is a rigid move on the sensor only locally, so the first pass may pair only the part of
    the sky where it holds; fitted to that part, the plate is right enough elsewhere for the next
    pass to pair the rest.
    """
    if matcher.sensor_data.stars.count_visible < options['min_stars']:
        return baseline

    plate, agreed = baseline, 0
    for _ in range(options['coarse_passes']):
        count, candidate = one_pass(matcher, plate, options, first=plate is baseline)
        if candidate is plate or count <= agreed:
            break
        plate, agreed = candidate, count
        if count == matcher.sensor_data.stars.count_visible:
            break
    if plate is baseline:
        log.info("coarse: keeping the baseline")
    return plate
