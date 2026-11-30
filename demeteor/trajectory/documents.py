"""
What a trajectory solver is given and what it hands back, as plain dictionaries.

Like the fitting driver's documents: a caller can hold them in memory or write them out as YAML, and
nothing in them is a numpy type, so `yaml.safe_dump` takes them as they are.

    amos-trajectory-job/1
        observers:              two or more
          - id:                 anything, as a string; the AMOS server sends the sighting's id
            location:           latitude, longitude [deg], height [m] above the WGS84 ellipsoid
            sigma:              optional, 1σ of every point of this observer [deg]
            time_sigma:         optional, 1σ of each frame's own timestamp [s]; estimated if left out
            points:             two or more, in any order
              - time:           ISO 8601 with its zone (UTC); microseconds are kept
                altitude:       [deg], geometric (no refraction)
                azimuth:        [deg], from north through east
                magnitude:      optional, apparent
                sigma:          optional, 1σ of this point on the sky [deg]; overrides the observer's
                time_sigma:     optional, 1σ of this point's timestamp [s]; overrides the observer's
        options:                optional
            model:              'linear' (constant speed along a straight line), or 'ablation' (the
                                single-body drag and ablation equations along it: ablation.py)
            atmosphere:         for 'ablation', the air density: 'us1976' (default) or 'asmodeus', the
                                MSIS profile ASMODEUS used
            clock:              'offset' (a constant per observer, fitted), 'drift' (a constant and a
                                rate, a clock that runs linearly but too fast or slow), or 'fixed'
            reference:          the id whose clock is held, by default the one with the most points
            loss:               'linear' (least squares) or 'soft_l1' (robust), for the geometry
            jitter:             'estimate' (default) each observer's time_sigma where it is not given,
                                from the scatter along the track, or 'none' (timestamps exact)
            refraction:         optional: the altitudes are apparent, refracted by an atmosphere of
                                pressure [hPa], temperature [C], humidity [0-1] and wavelength [um],
                                and the solver takes the refraction out. Absent, they are geometric.

`refraction` is there because a plate is fitted against catalogue stars as they appear, refracted
-- demeteor's own catalogue computes them for 1000 hPa at 550 nm -- and so it turns a trail into
apparent altitudes too: a minute of arc at 45 degrees, ten at 5. The caller says what the plate was
fitted with, and the solver applies ERFA's model the other way round. The light of a meteor at 100 km
crosses nearly all of the air a star's light does, so the astronomical refraction is the right one to
within a few per cent of itself.

`time_sigma` is for timestamps that no clock model can fix: a frame stamped a few milliseconds off on
its own, as a frame grabber or a busy computer will. A millisecond is 30 m along a meteor at 30 km/s,
which is as much as a tenth of a degree on the sky at 100 km, so it weighs a point's distance along
the line as the noise on the sky weighs its direction. Nobody knows it for a station, so by default
it is estimated: jitter scatters the points along the track and not across it, where the noise on
the sky does both, and what is left along the track over what that noise explains is the jitter.

`sigma` is what makes the residuals and the covariance mean something: each angular residual is
divided by it, so a camera with a poor plate counts for less than a good one, and χ² is a test of the
fit. With none anywhere, every point weighs the same and σ is estimated from the scatter afterwards,
which the result says.

The result, `amos-trajectory/1`, is described where it is built, in solver.py.
"""
import dataclasses
import datetime
import math

import numpy as np

JOB_FORMAT = 'amos-trajectory-job/1'
RESULT_FORMAT = 'amos-trajectory/1'

MODELS = ('linear', 'ablation')
ATMOSPHERES = ('us1976', 'asmodeus')
CLOCKS = ('offset', 'drift', 'fixed')
JITTERS = ('estimate', 'none')
LOSSES = ('linear', 'soft_l1')

try:
    from importlib.metadata import version

    SOFTWARE = f"demeteor {version('demeteor')}"
except Exception:                                       # not installed, running from a checkout
    SOFTWARE = "demeteor (unreleased)"


class JobError(ValueError):
    """ The job cannot be read, or holds too little to solve. Permanent: the same job fails again. """


class SolveError(RuntimeError):
    """ The job was read but has no solution: the geometry is degenerate, or the optimiser failed. """


@dataclasses.dataclass
class Observer:
    id: str
    latitude: float
    longitude: float
    height: float
    times: list[datetime.datetime]          # as reported
    altitude: np.ndarray                    # [deg]
    azimuth: np.ndarray                     # [deg]
    magnitude: np.ndarray                   # apparent; NaN where not given
    sigma: np.ndarray                       # [deg]; NaN where not given
    time_sigma: np.ndarray                  # [s]; NaN where not given


@dataclasses.dataclass
class Refraction:
    pressure: float                         # [hPa]
    temperature: float = 0.0                # [C]
    humidity: float = 0.0                   # [0-1]
    wavelength: float = 0.55                # [um]

    def geometric(self, altitude) -> np.ndarray:
        """
        Geometric altitude [deg] of apparent ones: z_true = z + (A + B tan^2 z) tan z, z the apparent
        zenith distance, A and B from erfa.refco -- the inverse ERFA's atoiq applies, and the one
        astropy's AltAz uses forwards. Below 3 degrees the tangent is held where ERFA holds it.
        """
        import erfa

        a, b = erfa.refco(self.pressure, self.temperature, self.humidity, self.wavelength)
        elevation = np.radians(np.asarray(altitude, dtype=float))
        tangent = np.cos(np.maximum(elevation, 0.05)) / np.sin(np.maximum(elevation, 0.05))
        return np.degrees(elevation - (a + b * tangent ** 2) * tangent)


@dataclasses.dataclass
class Job:
    observers: list[Observer]
    model: str
    clock: str
    reference: str
    loss: str
    epoch: datetime.datetime                # the earliest reported time
    refraction: Refraction | None = None
    jitter: str = 'estimate'
    atmosphere: str = 'us1976'

    def seconds(self, observer: Observer) -> np.ndarray:
        """ An observer's reported times as seconds after the epoch. """
        return np.array([(time - self.epoch).total_seconds() for time in observer.times])

    @property
    def sigma_given(self) -> bool:
        return all(np.all(np.isfinite(observer.sigma)) for observer in self.observers)


def _number(value, what: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise JobError(f"{what} is not a number: {value!r}") from None
    if not math.isfinite(number):
        raise JobError(f"{what} is not finite: {value!r}")
    return number


def _time(value, what: str) -> datetime.datetime:
    if isinstance(value, datetime.datetime):
        time = value
    else:
        try:
            time = datetime.datetime.fromisoformat(str(value))
        except ValueError:
            raise JobError(f"{what} is not an ISO 8601 time: {value!r}") from None
    if time.tzinfo is None:
        # Stations do report UTC without saying so, but a solver that guessed would be wrong by
        # hours for anybody who did not; the caller knows, so the caller says
        raise JobError(f"{what} has no time zone: {value!r}")
    return time.astimezone(datetime.UTC)


def _observer(data, index: int) -> Observer:
    if not isinstance(data, dict):
        raise JobError(f"Observer {index} is not a mapping")
    ident = str(data.get('id', index))
    what = f"Observer {ident}"
    location = data.get('location')
    if not isinstance(location, dict):
        raise JobError(f"{what} has no location")
    latitude = _number(location.get('latitude'), f"{what}'s latitude")
    longitude = _number(location.get('longitude'), f"{what}'s longitude")
    height = _number(location.get('height'), f"{what}'s height")
    if not -90 <= latitude <= 90:
        raise JobError(f"{what}'s latitude {latitude} is outside -90 to 90")

    observer_sigma = data.get('sigma')
    if observer_sigma is not None:
        observer_sigma = _number(observer_sigma, f"{what}'s sigma")
    observer_time_sigma = data.get('time_sigma')
    if observer_time_sigma is not None:
        observer_time_sigma = _number(observer_time_sigma, f"{what}'s time_sigma")

    points = data.get('points')
    if not isinstance(points, list) or len(points) < 2:
        raise JobError(f"{what} has {len(points) if isinstance(points, list) else 'no'} points; "
                       f"a line of sight from one point says nothing about where the meteor was")
    times, altitude, azimuth, magnitude, sigma, time_sigma = [], [], [], [], [], []
    for number, point in enumerate(points):
        where = f"{what}, point {number}"
        if not isinstance(point, dict):
            raise JobError(f"{where} is not a mapping")
        times.append(_time(point.get('time'), f"{where}'s time"))
        altitude.append(_number(point.get('altitude'), f"{where}'s altitude"))
        azimuth.append(_number(point.get('azimuth'), f"{where}'s azimuth"))
        magnitude.append(_number(point['magnitude'], f"{where}'s magnitude")
                         if point.get('magnitude') is not None else math.nan)
        point_sigma = point.get('sigma', observer_sigma)
        sigma.append(_number(point_sigma, f"{where}'s sigma") if point_sigma is not None else math.nan)
        if not -90 <= altitude[-1] <= 90:
            raise JobError(f"{where}'s altitude {altitude[-1]} is outside -90 to 90")
        if sigma[-1] <= 0:
            raise JobError(f"{where}'s sigma {sigma[-1]} is not positive")
        point_time_sigma = point.get('time_sigma', observer_time_sigma)
        time_sigma.append(math.nan if point_time_sigma is None
                          else _number(point_time_sigma, f"{where}'s time_sigma"))
        if time_sigma[-1] < 0:
            raise JobError(f"{where}'s time_sigma {time_sigma[-1]} is negative")

    return Observer(ident, latitude, longitude, height, times, np.array(altitude), np.array(azimuth),
                    np.array(magnitude), np.array(sigma), np.array(time_sigma))


def read_job(document: dict) -> Job:
    """ A job document, checked and as arrays. Raises JobError naming what is wrong. """
    if not isinstance(document, dict):
        raise JobError("A job is a mapping")
    if document.get('format') != JOB_FORMAT:
        raise JobError(f"Not a {JOB_FORMAT}: format is {document.get('format')!r}")

    data = document.get('observers')
    if not isinstance(data, list) or len(data) < 2:
        raise JobError(f"{len(data) if isinstance(data, list) else 'No'} observers; a trajectory needs two")
    observers = [_observer(entry, index) for index, entry in enumerate(data)]
    ids = [observer.id for observer in observers]
    if len(set(ids)) != len(ids):
        raise JobError(f"Observer ids are not unique: {ids}")

    options = document.get('options') or {}
    model = options.get('model', 'linear')
    if model not in MODELS:
        raise JobError(f"Unknown model {model!r}; known: {', '.join(MODELS)}")
    clock = options.get('clock', 'offset')
    if clock not in CLOCKS:
        raise JobError(f"Unknown clock {clock!r}; known: {', '.join(CLOCKS)}")
    loss = options.get('loss', 'linear')
    if loss not in LOSSES:
        raise JobError(f"Unknown loss {loss!r}; known: {', '.join(LOSSES)}")
    reference = options.get('reference')
    if reference is None:
        reference = max(observers, key=lambda observer: len(observer.times)).id
    elif str(reference) not in ids:
        raise JobError(f"The reference {reference!r} is not one of the observers {ids}")

    sigmas = [np.all(np.isfinite(observer.sigma)) for observer in observers]
    if any(sigmas) and not all(sigmas):
        raise JobError("Some points have a sigma and some do not: give it for all of them or for none")

    atmosphere = options.get('atmosphere', 'us1976')
    if atmosphere not in ATMOSPHERES:
        raise JobError(f"Unknown atmosphere {atmosphere!r}; known: {', '.join(ATMOSPHERES)}")
    jitter = options.get('jitter', 'estimate')
    if jitter not in JITTERS:
        raise JobError(f"Unknown jitter {jitter!r}; known: {', '.join(JITTERS)}")
    refraction = options.get('refraction')
    if refraction is not None:
        if not isinstance(refraction, dict) or 'pressure' not in refraction:
            raise JobError("refraction is a mapping with at least a pressure [hPa]")
        refraction = Refraction(**{key: _number(refraction[key], f"refraction's {key}")
                                   for key in ('pressure', 'temperature', 'humidity', 'wavelength')
                                   if key in refraction})
        if set(options['refraction']) - {'pressure', 'temperature', 'humidity', 'wavelength'}:
            raise JobError(f"Unknown refraction keys {sorted(set(options['refraction']) - {'pressure', 'temperature', 'humidity', 'wavelength'})}")

    epoch = min(time for observer in observers for time in observer.times)
    return Job(observers, model, clock, str(reference), loss, epoch, refraction, jitter, atmosphere)


def iso(time: datetime.datetime) -> str:
    return time.astimezone(datetime.UTC).isoformat(timespec='microseconds')
