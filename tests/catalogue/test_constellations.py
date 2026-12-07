"""
The constellations bundled with the catalogue: stick figures, IAU boundaries and label positions,
and what an area of the sky -- a field of view -- gets of them.
"""
from pathlib import Path

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import FK5, SkyCoord
from astropy.time import Time

from demeteor.catalogue import Catalogue, Polylines
from demeteor.catalogue.constellations import J2000

HERE = Path(__file__).parent
ORION = SkyCoord(83.8 * u.deg, -5.4 * u.deg, frame=J2000)


def separations(polylines: Polylines, centre: SkyCoord) -> list[np.ndarray]:
    return polylines.split(polylines.coords.separation(centre).deg)


class TestTheWholeSky:
    def test_all_88_figures_outlines_and_names(self):
        lines, boundaries, labels = (Catalogue.constellation_lines(), Catalogue.constellation_boundaries(),
                                     Catalogue.constellation_labels())
        assert len(set(lines.codes)) == 88
        assert len(set(boundaries.codes)) == 88
        assert len(boundaries) == 89, "Serpens in two, its head and its tail"
        assert list(boundaries.codes).count('Ser') == 2
        assert set(labels.codes) == set(lines.codes) == set(boundaries.codes)

    def test_in_range_and_in_j2000(self):
        for polylines in (Catalogue.constellation_lines(), Catalogue.constellation_boundaries()):
            assert polylines.coords.frame.name == 'fk5' and polylines.coords.frame.equinox == Time('J2000')
            assert np.all((polylines.coords.ra.deg >= 0) & (polylines.coords.ra.deg < 360))
            assert np.all(np.abs(polylines.coords.dec.deg) <= 90)

    def test_no_piece_longer_than_the_step(self):
        for step in (1, 0.25):
            for polylines in (Catalogue.constellation_lines(step=step * u.deg),
                              Catalogue.constellation_boundaries(step=step * u.deg)):
                for line in polylines.vertices():
                    assert np.max(line[:-1].separation(line[1:]).deg) <= step + 1e-9

    def test_every_outline_is_closed(self):
        for outline in Catalogue.constellation_boundaries().vertices():
            assert outline[0].separation(outline[-1]).arcsecond < 1e-6

    def test_the_figures_join_up_real_stars(self):
        """ Nearly every corner of a stick figure is a catalogue star: these are d3-celestial's, from the IAU's charts """
        catalogue = Catalogue.bundled()
        stars = catalogue.stars_skycoord
        corners = Catalogue.constellation_lines(step=180 * u.deg).coords
        _, distance, _ = corners.match_to_catalog_sky(stars)
        assert np.mean(distance.deg < 0.1) > 0.95

    def test_the_boundaries_are_vizier_s_j2000_ones(self):
        """
        Interpolated and precessed here from the B1875 corners, as VI/49 did it: every point of its
        own J2000 file (one in ten, kept as test data) lies on these
        """
        rows = (HERE / 'data' / 'vizier-VI-49-J2000-every-tenth.dat').read_text().splitlines()
        theirs = SkyCoord([float(r[0:11]) for r in rows] * u.deg, [float(r[12:23]) for r in rows] * u.deg, frame=J2000)
        # Sampled every 0.01 degrees, so a point on the line is within 18 arcseconds of a vertex
        ours = Catalogue.constellation_boundaries(step=0.01 * u.deg).coords
        _, distance, _ = theirs.match_to_catalog_sky(ours)
        assert np.max(distance.arcsec) < 20

    def test_the_south_pole_is_no_boundary(self):
        """ VI/49's B1875 file runs Octans to the pole and back as a plotting aid; that is not drawn """
        octans = [line for line, code in zip(Catalogue.constellation_boundaries().vertices(),
                                             Catalogue.constellation_boundaries().codes) if code == 'Oct']
        assert len(octans) == 1
        assert octans[0].dec.deg.min() > -86


class TestAnArea:
    def test_only_what_may_reach_it(self):
        """
        Everything with a corner inside is there, and nothing far off: the test is generous -- it
        cannot miss a segment crossing the area -- so a run may start a little beyond the radius
        """
        lines = Catalogue.constellation_lines(ORION, 20 * u.deg)
        everything = Catalogue.constellation_lines()
        inside = {code for code, d in zip(everything.codes, separations(everything, ORION)) if d.min() < 20}
        assert inside <= set(lines.codes) == {'Ori', 'Tau', 'Lep', 'Eri', 'CMa', 'Mon'}
        for distances in separations(lines, ORION):
            assert distances.min() < 30, "every run comes near"

    def test_a_line_runs_on_past_the_edge(self):
        """ Kept whole to its ends: the field of view clips it when drawn, not here """
        lines = Catalogue.constellation_lines(ORION, 10 * u.deg)
        assert max(distances.max() for distances in separations(lines, ORION)) > 12

    def test_a_segment_crossing_the_area_with_both_ends_outside(self):
        """ Its ends far, its middle in: the triangle inequality keeps it """
        whole = Catalogue.constellation_lines(step=180 * u.deg)
        corners = whole.vertices()
        longest = max(((line[i], line[i + 1]) for line in corners for i in range(len(line) - 1)),
                      key=lambda pair: pair[0].separation(pair[1]).deg)
        a, b = longest
        middle = a.directional_offset_by(a.position_angle(b), a.separation(b) / 2)
        radius = a.separation(b) / 10
        kept = Catalogue.constellation_lines(middle, radius)
        assert len(kept) >= 1
        assert min(d.min() for d in separations(kept, middle)) < radius.deg + 1

    def test_an_area_in_any_frame(self):
        """ A field of view is usually an AltAz direction; it is taken to FK5 """
        from astropy.coordinates import AltAz, EarthLocation
        where = EarthLocation(17.27 * u.deg, 48.37 * u.deg, 531 * u.m)
        when = Time('2025-01-15T21:00:00')
        orion_up = ORION.transform_to(AltAz(location=where, obstime=when))
        assert set(Catalogue.constellation_lines(orion_up, 20 * u.deg).codes) == \
            set(Catalogue.constellation_lines(ORION, 20 * u.deg).codes)

    def test_labels_inside_it_only(self):
        # d3-celestial writes Orion's name above the figure, at +13 degrees
        labels = Catalogue.constellation_labels(ORION, 20 * u.deg)
        assert 'Orion' in labels.names
        assert len(labels.names) < 5

    def test_a_centre_and_a_radius_go_together(self):
        with pytest.raises(ValueError):
            Catalogue.constellation_lines(ORION)
        with pytest.raises(ValueError):
            Catalogue.constellation_lines(radius=10 * u.deg)

    def test_nothing_near_is_nothing(self):
        """ No figure, if any area is that empty, comes back as an empty set of polylines rather than failing """
        lines = Catalogue.constellation_lines(SkyCoord(0 * u.deg, -90 * u.deg, frame=FK5(equinox=Time('J2000'))), 0.01 * u.deg)
        assert len(lines.coords) == sum(len(v) for v in lines.vertices())
