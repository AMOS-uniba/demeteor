"""
The few pieces of WGS84 geometry a trajectory needs, in plain numpy.

Positions are ITRS (Earth-fixed) Cartesian in metres; latitudes and longitudes geodetic, in degrees;
heights above the ellipsoid, in metres. astropy does all of this too, but a solver asks thousands of
times inside an optimiser, and these are exact to well under a millimetre at meteor heights.
"""
import numpy as np

WGS84_A = 6378137.0
WGS84_F = 1 / 298.257223563
WGS84_E2 = WGS84_F * (2 - WGS84_F)


def ecef(latitude, longitude, height) -> np.ndarray:
    """ ITRS position of geodetic coordinates; (..., 3). """
    lat, lon = np.radians(latitude), np.radians(longitude)
    n = WGS84_A / np.sqrt(1 - WGS84_E2 * np.sin(lat) ** 2)
    return np.stack([
        (n + height) * np.cos(lat) * np.cos(lon),
        (n + height) * np.cos(lat) * np.sin(lon),
        (n * (1 - WGS84_E2) + height) * np.sin(lat),
    ], axis=-1)


def geodetic(position) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ Latitude [deg], longitude [deg] and height [m] of ITRS positions (..., 3). Bowring, iterated. """
    position = np.asarray(position, dtype=float)
    x, y, z = position[..., 0], position[..., 1], position[..., 2]
    p = np.hypot(x, y)
    lat = np.arctan2(z, p * (1 - WGS84_E2))
    for _ in range(4):
        n = WGS84_A / np.sqrt(1 - WGS84_E2 * np.sin(lat) ** 2)
        height = p / np.cos(lat) - n
        lat = np.arctan2(z, p * (1 - WGS84_E2 * n / (n + height)))
    n = WGS84_A / np.sqrt(1 - WGS84_E2 * np.sin(lat) ** 2)
    height = p / np.cos(lat) - n
    return np.degrees(lat), np.degrees(np.arctan2(y, x)), height


def enu(latitude, longitude) -> np.ndarray:
    """ The local east, north and up unit vectors in ITRS, as the rows of a 3x3 matrix. """
    lat, lon = np.radians(latitude), np.radians(longitude)
    return np.array([
        [-np.sin(lon), np.cos(lon), 0.0],
        [-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)],
        [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)],
    ])


def line_of_sight(latitude, longitude, altitude, azimuth) -> np.ndarray:
    """
    ITRS unit vectors of directions seen at altitude and azimuth [deg] from a geodetic position.

    Azimuth from north through east. Geometric: no refraction and no aberration, which is what a plate
    fitted against catalogue positions produces, and what vamos observes through topocentric ITRS.
    """
    alt, az = np.radians(altitude), np.radians(azimuth)
    local = np.stack([np.cos(alt) * np.sin(az), np.cos(alt) * np.cos(az), np.sin(alt)], axis=-1)
    return local @ enu(latitude, longitude)
