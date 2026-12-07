"""
The 88 constellations: their stick figures, their IAU boundaries and where to write their names.

Shipped with demeteor beside the star catalogue, for the same reason the catalogue is: one copy for
everything that draws a sky. Sources and licences are in data/README.md:

- figures and label positions: d3-celestial by Olaf Frohn (BSD-3-Clause), after the IAU's
  constellation charts (CC BY 4.0);
- boundaries: Davenhall & Leggett (1989), CDS VizieR VI/49, the IAU's boundaries as Delporte (1930)
  gave them for 1875, interpolated every degree and precessed to J2000 here, as VI/49 did.

Everything is in FK5 J2000 and does not depend on the time: transformed to a moment's AltAz, the
lines precess and refract as the stars do. The boundaries were drawn along the parallels of 1875,
so at J2000 they no longer follow parallels exactly, which is why VI/49 interpolated them.

An area of the sky -- a camera's field of view -- can be asked for, and only what may cross it
comes back. A line is kept whole as long as any of it can reach the area, so it runs on past the
edge of the field rather than stopping short of it; drawing clips it at the edge.
"""
from __future__ import annotations

import functools
import itertools
import json
from dataclasses import dataclass
from importlib import resources

import numpy as np
from astropy import units as u
from astropy.coordinates import FK5, Angle, SkyCoord
from astropy.time import Time

J2000 = FK5(equinox=Time('J2000'))


@dataclass(frozen=True)
class Polylines:
    """
    Many polylines on the sky in one SkyCoord, so that a caller transforms all of them at once
    rather than one by one: vertex after vertex, each polyline starting at an index in `starts`.
    """
    #: Every vertex, in FK5 J2000
    coords: SkyCoord
    #: The index in `coords` of each polyline's first vertex, ascending; the last runs to the end
    starts: np.ndarray
    #: Each polyline's constellation, as the IAU abbreviates it ('And', 'UMa', 'Ser')
    codes: np.ndarray

    def __len__(self) -> int:
        return len(self.starts)

    def split(self, values: np.ndarray) -> list[np.ndarray]:
        """ Per-vertex `values` (anything as long as `coords`) cut into one array per polyline """
        return np.split(np.asarray(values), self.starts[1:])

    def vertices(self) -> list[SkyCoord]:
        """ Each polyline as a SkyCoord of its own -- convenient, but slower than transforming `coords` once """
        return [self.coords[start:end] for start, end in zip(self.starts, [*self.starts[1:], len(self.coords)])]


@dataclass(frozen=True)
class Labels:
    """ Where to write each constellation's name """
    #: IAU abbreviations ('And'); Serpens has two, one for each of its halves
    codes: np.ndarray
    #: Names in Latin ('Andromeda', 'Ursa Major')
    names: np.ndarray
    #: Positions, in FK5 J2000
    coords: SkyCoord


def _unit_vectors(ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
    ra, dec = np.radians(ra), np.radians(dec)
    return np.column_stack((np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)))


def _angles(vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """ Unit vectors back to RA in [0, 360) and Dec, degrees """
    x, y, z = vectors.T
    return np.degrees(np.arctan2(y, x)) % 360, np.degrees(np.arcsin(np.clip(z, -1, 1)))


def _densify(polylines: list[np.ndarray], step: float) -> list[np.ndarray]:
    """
    Each segment, a great-circle arc between two vertices, cut into pieces of at most `step`
    degrees: a projection bends a long arc, and drawn as one straight chord it would cut across
    the curve -- the figures have segments of twenty degrees and more.
    """
    dense = []
    for vectors in polylines:
        pieces = [vectors[:1]]
        for a, b in itertools.pairwise(vectors):
            angle = np.arccos(np.clip(np.dot(a, b), -1, 1))
            n = max(1, int(np.ceil(np.degrees(angle) / step)))
            if n == 1 or angle < 1e-12:
                pieces.append(b[np.newaxis])
                continue
            t = np.linspace(0, 1, n + 1)[1:, np.newaxis]
            # Spherical linear interpolation: along the great circle, evenly
            pieces.append((np.sin((1 - t) * angle) * a + np.sin(t * angle) * b) / np.sin(angle))
        dense.append(np.concatenate(pieces))
    return dense


def _within(polylines: list[np.ndarray], codes: list[str], centre: np.ndarray | None,
            radius: float | None) -> tuple[list[np.ndarray], list[str]]:
    """
    The runs of segments that may reach within `radius` degrees of `centre` (a unit vector), each
    with both its ends, wherever they are. A segment from a to b, of length L, comes no nearer to
    the centre than (d(a) + d(b) - L) / 2 -- the triangle inequality, from both ends -- so that much
    is a safe test: nothing that crosses the area is lost, even with both ends outside it.
    """
    if centre is None:
        return polylines, codes
    limit = np.radians(radius)
    kept, kept_codes = [], []
    for vectors, code in zip(polylines, codes):
        d = np.arccos(np.clip(vectors @ centre, -1, 1))
        length = np.arccos(np.clip(np.einsum('ij,ij->i', vectors[:-1], vectors[1:]), -1, 1))
        near = (d[:-1] + d[1:] - length) / 2 <= limit
        # Runs of consecutive near segments; segment i joins vertices i and i + 1
        edges = np.flatnonzero(np.diff(np.concatenate(([0], near.astype(np.int8), [0]))))
        for start, end in zip(edges[::2], edges[1::2]):
            kept.append(vectors[start:end + 1])
            kept_codes.append(code)
    return kept, kept_codes


def _polylines(polylines: list[np.ndarray], codes: list[str]) -> Polylines:
    if not polylines:
        return Polylines(SkyCoord([] * u.deg, [] * u.deg, frame=J2000), np.array([], dtype=int), np.array([], dtype=str))
    ra, dec = _angles(np.concatenate(polylines))
    starts = np.cumsum([0, *(len(p) for p in polylines[:-1])])
    return Polylines(SkyCoord(ra * u.deg, dec * u.deg, frame=J2000), starts, np.array(codes))


def _centre(centre: SkyCoord | None, radius: Angle | u.Quantity | None) -> tuple[np.ndarray | None, float | None]:
    if centre is None:
        if radius is not None:
            raise ValueError("A radius needs a centre")
        return None, None
    if radius is None:
        raise ValueError("A centre needs a radius")
    here = centre.transform_to(J2000)
    vector = _unit_vectors(np.atleast_1d(here.ra.deg), np.atleast_1d(here.dec.deg))[0]
    return vector, Angle(radius).deg


def _delporte(text: str, proper: dict[str, str]) -> tuple[list[np.ndarray], list[str]]:
    """
    The boundaries from VI/49's B1875 file, Delporte's own corners, to J2000 as Davenhall & Leggett
    did it: each edge, which in 1875 was a meridian or a parallel, interpolated every degree along
    it, and then precessed. Their J2000 file has the result, but VizieR has it sorted by right
    ascension, every constellation's points shuffled among the rest, so it cannot be drawn.

    The B1875 file has each constellation's corners together, in order along its outline, the last
    to be joined to the first. Its records at the South Pole are an aid to plotting and no boundary:
    Octans 'traverses the line of 0hr right ascension to the Pole and returns at 24hr', so they are
    dropped, and the outline closes along the 0h meridian as the boundary does. An edge along a
    parallel goes the short way round in right ascension, which all of Delporte's do: the longest,
    Cepheus' at +88 degrees from 23h to 8h, is 135 degrees, across 0h.
    """
    corners: dict[str, list[tuple[float, float]]] = {}
    for row in text.splitlines():
        if not row.strip():
            continue
        ra, dec, code = float(row[0:8]) * 15, float(row[9:18]), row[19:23].strip()
        if dec <= -90:
            continue
        corners.setdefault(code, []).append((ra, dec))

    outlines, codes, ra_all, dec_all = [], [], [], []
    for code, points in corners.items():
        ra, dec = [], []
        for (ra0, dec0), (ra1, dec1) in zip(points, [*points[1:], points[0]]):
            span = (ra1 - ra0 + 180) % 360 - 180          # the short way round
            steps = max(1, int(np.ceil(max(abs(span), abs(dec1 - dec0)))))
            t = np.arange(steps) / steps
            ra.append(ra0 + span * t)
            dec.append(dec0 + (dec1 - dec0) * t)
        ra, dec = np.concatenate([*ra, [points[0][0]]]), np.concatenate([*dec, [points[0][1]]])
        outlines.append(len(ra))
        ra_all.append(ra % 360)
        dec_all.append(dec)
        # Serpens is two outlines, SER1 and SER2, its head and its tail
        codes.append(proper[code.rstrip('12')])

    precessed = SkyCoord(np.concatenate(ra_all) * u.deg, np.concatenate(dec_all) * u.deg,
                         frame=FK5(equinox=Time('B1875'))).transform_to(J2000)
    vectors = _unit_vectors(precessed.ra.deg, precessed.dec.deg)
    return np.split(vectors, np.cumsum(outlines)[:-1]), codes


@functools.cache
def _bundled() -> dict:
    """
    The three files, read once per process: they never change, and Catalogue.bundled() is built
    afresh for every picture that wants stars.
    """
    data = resources.files(__package__).joinpath('data')

    figures = json.loads(data.joinpath('constellations.lines.json').read_text(encoding='utf-8'))
    lines, line_codes = [], []
    for feature in figures['features']:
        for line in feature['geometry']['coordinates']:
            points = np.asarray(line, dtype=float)
            # GeoJSON keeps RA as a longitude, -180 to 180
            lines.append(_unit_vectors(points[:, 0] % 360, points[:, 1]))
            line_codes.append(feature['id'])

    names = json.loads(data.joinpath('constellations.json').read_text(encoding='utf-8'))
    proper = {feature['id'].upper(): feature['id'] for feature in names['features']}
    label_points = np.array([feature['geometry']['coordinates'] for feature in names['features']], dtype=float)
    labels = Labels(
        codes=np.array([feature['id'] for feature in names['features']]),
        names=np.array([feature['properties']['name'] for feature in names['features']]),
        coords=SkyCoord(label_points[:, 0] % 360 * u.deg, label_points[:, 1] * u.deg, frame=J2000),
    )

    boundaries, boundary_codes = _delporte(data.joinpath('constellation-boundaries-B1875.dat').read_text(encoding='ascii'), proper)

    return {'lines': (lines, line_codes), 'boundaries': (boundaries, boundary_codes), 'labels': labels}


def constellation_lines(centre: SkyCoord | None = None, radius: Angle | u.Quantity | None = None,
                        *, step: Angle | u.Quantity = 1 * u.deg) -> Polylines:
    """
    The stick figures, cut into great-circle pieces of at most `step`; with a `centre` (in any
    frame astropy can take to FK5) and a `radius`, only the runs that may reach that area of the
    sky, each kept whole to its ends.
    """
    lines, codes = _bundled()['lines']
    vector, limit = _centre(centre, radius)
    lines, codes = _within(lines, codes, vector, limit)
    return _polylines(_densify(lines, Angle(step).deg), codes)


def constellation_boundaries(centre: SkyCoord | None = None, radius: Angle | u.Quantity | None = None,
                             *, step: Angle | u.Quantity = 1 * u.deg) -> Polylines:
    """
    The IAU boundaries, one closed outline per constellation (two for Serpens), so every edge comes
    twice, once for each side; otherwise as constellation_lines. They come with a point every degree
    of their edges already, so `step` only matters below that.
    """
    boundaries, codes = _bundled()['boundaries']
    vector, limit = _centre(centre, radius)
    boundaries, codes = _within(boundaries, codes, vector, limit)
    return _polylines(_densify(boundaries, Angle(step).deg), codes)


def constellation_labels(centre: SkyCoord | None = None, radius: Angle | u.Quantity | None = None) -> Labels:
    """ Where to write the names: d3-celestial's positions; with an area, only those inside it """
    labels = _bundled()['labels']
    vector, limit = _centre(centre, radius)
    if vector is None:
        return labels
    ra, dec = labels.coords.ra.deg, labels.coords.dec.deg
    inside = np.degrees(np.arccos(np.clip(_unit_vectors(ra, dec) @ vector, -1, 1))) <= limit
    return Labels(labels.codes[inside], labels.names[inside], labels.coords[inside])
