import numpy as np

from . import constants

from astropy import units as u
from astropy.coordinates import Angle


class AirMass:
    def kasten_young(altitude: Angle,
                     elevation: u.Quantity = 0 * u.m):
        return np.where(
            altitude >= 0 * u.deg,
            AirDensity.isa(elevation) / AirDensity.isa(0 * u.m) / (np.sin(altitude) + 0.50572 * ((altitude.degree + 6.07995) ** (-1.6364))),
            np.inf
        )

    def pickering2002(altitude: u.Quantity,
                      elevation: u.Quantity = 0 * u.m):
        return np.where(
            altitude >= 0 * u.deg,
            AirDensity.isa(elevation) / AirDensity.isa(0 * u.m) / (np.sin(altitude + np.radians(244 / (165 + 47 * altitude.degree ** 1.1)))),
            np.inf
        )

    def attenuate(flux: u.Quantity,
                  air_mass: u.Quantity,
                  one: float = constants.AttenuationOneAirMassMag):
        return np.where(air_mass <= 100, flux * np.exp(-np.log(100) / 5 * one * air_mass), 0)


class AirDensity:
    def isa(altitude: u.Quantity):
        return 101325 * np.exp(-altitude.to(u.m) / (7990 * u.m)) * u.pascal


# The U.S. Standard Atmosphere, 1976 (NOAA-S/T 76-1562), as a mass density.
#
# AirDensity.isa above is a single exponential with an 8 km scale height, and what it returns is a
# *pressure* in pascals, which is all the air-mass ratios above need. A meteor needs the density
# where it flies, 70 to 150 km, where one exponential is out by an order of magnitude.
#
# Below 86 km the standard is a definition: seven layers of constant lapse rate in geopotential
# height, in hydrostatic equilibrium, which is computed here exactly. Above 86 km it is the
# integration of diffusion equations, published as tables; that part is the published table,
# interpolated linearly in log density.

#: Effective Earth radius the standard converts geometric height to geopotential height with [m]
US1976_EARTH_RADIUS = 6356766.0
US1976_G0 = 9.80665                 # m s-2
US1976_GAS_CONSTANT = 8.31432       # J K-1 mol-1, the standard's value, not CODATA's
US1976_MOLAR_MASS = 0.0289644       # kg mol-1, sea-level mean

#: (base geopotential height [m], lapse rate [K/m]) of the seven layers to 84.852 km geopotential,
#: which is 86 km geometric. The base temperatures and pressures follow from these and sea level.
_US1976_LAYERS = (
    (0.0, -0.0065),
    (11000.0, 0.0),
    (20000.0, 0.0010),
    (32000.0, 0.0028),
    (47000.0, 0.0),
    (51000.0, -0.0028),
    (71000.0, -0.0020),
)


def _us1976_bases():
    temperature, pressure = 288.15, 101325.0
    bases = []
    for (height, lapse), following in zip(_US1976_LAYERS, (*_US1976_LAYERS[1:], (84852.0, None)), strict=True):
        bases.append((height, lapse, temperature, pressure))
        top = following[0]
        temperature_top = temperature + lapse * (top - height)
        if lapse == 0:
            pressure *= np.exp(-US1976_G0 * US1976_MOLAR_MASS * (top - height) / (US1976_GAS_CONSTANT * temperature))
        else:
            pressure *= (temperature / temperature_top) ** (US1976_G0 * US1976_MOLAR_MASS / (US1976_GAS_CONSTANT * lapse))
        temperature = temperature_top
    return bases


_US1976_BASES = _us1976_bases()

#: Geometric height [km] and density [kg m-3] from 85 to 1000 km, as printed in "Tables of the U.S.
#: Standard Atmosphere, 1976", Table 1, at https://www.pdas.com/bigtables.html, which reproduces
#: Part 4 of the standard on a 5 km grid. Copied, not computed.
_US1976_UPPER = np.array([
    (85, 8.2195e-06), (90, 3.4400e-06), (95, 1.3873e-06), (100, 5.6044e-07), (105, 2.3325e-07),
    (110, 9.6734e-08), (115, 4.2794e-08), (120, 2.2199e-08), (125, 1.2918e-08), (130, 8.1494e-09),
    (135, 5.4647e-09), (140, 3.8313e-09), (145, 2.7805e-09), (150, 2.0752e-09), (160, 1.2336e-09),
    (170, 7.8155e-10), (180, 5.1940e-10), (190, 3.5807e-10), (200, 2.5407e-10), (220, 1.3671e-10),
    (240, 7.8550e-11), (260, 4.7420e-11), (280, 2.9710e-11), (300, 1.9159e-11), (350, 7.0011e-12),
    (400, 2.8028e-12), (450, 1.1843e-12), (500, 5.2148e-13), (600, 1.1367e-13), (700, 3.0698e-14),
    (800, 1.1358e-14), (900, 5.7587e-15), (1000, 3.5611e-15),
])
_US1976_UPPER_HEIGHT = _US1976_UPPER[:, 0] * 1000.0
_US1976_UPPER_LOG_DENSITY = np.log(_US1976_UPPER[:, 1])

#: Where the computed lower part hands over to the table: the table's first row. The computed
#: profile is defined up to 86 km and agrees with the table at 85 km to 0.02 %.
_US1976_HANDOVER = _US1976_UPPER_HEIGHT[0]


def us1976_density(height):
    """
    Air density of the 1976 standard atmosphere [kg m-3] at a geometric height [m] above sea level.

    Plain floats or numpy arrays in and out, for an integrator that calls it thousands of times per
    flight; `AirDensity.us1976` is the same with units. Above 1000 km, where the standard ends, the
    last scale height is carried on, which is negligible anyway.
    """
    height = np.asarray(height, dtype=float)
    result = np.empty_like(height)

    lower = height < _US1976_HANDOVER
    if np.any(lower):
        geopotential = US1976_EARTH_RADIUS * height[lower] / (US1976_EARTH_RADIUS + height[lower])
        index = np.searchsorted([base[0] for base in _US1976_BASES], geopotential, side='right') - 1
        index = np.clip(index, 0, len(_US1976_BASES) - 1)
        base_height, lapse, base_temperature, base_pressure = (np.array(column)[index] for column in zip(*_US1976_BASES, strict=True))
        temperature = base_temperature + lapse * (geopotential - base_height)
        exponent = US1976_G0 * US1976_MOLAR_MASS / US1976_GAS_CONSTANT
        with np.errstate(divide='ignore', invalid='ignore'):
            pressure = np.where(
                lapse == 0,
                base_pressure * np.exp(-exponent * (geopotential - base_height) / base_temperature),
                base_pressure * (base_temperature / temperature) ** (exponent / np.where(lapse == 0, 1, lapse)),
            )
        result[lower] = pressure * US1976_MOLAR_MASS / (US1976_GAS_CONSTANT * temperature)

    upper = ~lower
    if np.any(upper):
        h = height[upper]
        log_density = np.interp(h, _US1976_UPPER_HEIGHT, _US1976_UPPER_LOG_DENSITY)
        beyond = h > _US1976_UPPER_HEIGHT[-1]
        if np.any(beyond):
            slope = ((_US1976_UPPER_LOG_DENSITY[-1] - _US1976_UPPER_LOG_DENSITY[-2])
                     / (_US1976_UPPER_HEIGHT[-1] - _US1976_UPPER_HEIGHT[-2]))
            log_density[beyond] = _US1976_UPPER_LOG_DENSITY[-1] + slope * (h[beyond] - _US1976_UPPER_HEIGHT[-1])
        result[upper] = np.exp(log_density)

    return result if result.ndim else float(result)


def _us1976(height: u.Quantity) -> u.Quantity:
    """ The 1976 standard atmosphere's density at a geometric height. See us1976_density. """
    return us1976_density(height.to_value(u.m)) * u.kg / u.m**3


AirDensity.us1976 = staticmethod(_us1976)


def asmodeus_density(height):
    """
    Air density [kg m-3] at a geometric height [m], from the MSIS profile ASMODEUS used, interpolated
    linearly in log density between its 500 m steps -- as asmodeus does, minus its own one fault,
    which is none here: it returns the sea-level value below the ground and zero above 500 km, and so
    does this. Plain floats or numpy arrays, like us1976_density.

    Not a standard: one profile for one place and season. It is here so that what vamos flies and
    what the solver fits can be compared with what the thesis computed.
    """
    from ._asmodeus_msis import LOG_DENSITY_G_CM3

    table = np.asarray(LOG_DENSITY_G_CM3)
    height = np.asarray(height, dtype=float)
    result = np.exp(np.interp(height, np.arange(table.size) * 500.0, table)) * 1000.0
    result = np.where(height < 0, 1.2175, result)
    result = np.where(height >= 500e3, 0.0, result)
    return result if result.ndim else float(result)


#: The air density profiles by name, for a caller that is configured rather than coded
DENSITY_PROFILES = {'us1976': us1976_density, 'asmodeus': asmodeus_density}
