import pytest
import datetime

from astropy.coordinates import EarthLocation, AltAz, SkyCoord
from astropy import units as u
from astropy.time import Time

from demeteor.catalogue import Catalogue


#: One moment, named once. These tests used to leave the time out and get "now", which made
#: every assertion about a planet an assertion about today -- test_jupiter_is_really_bright would
#: have started failing on its own as Jupiter moved, with nothing having changed.
@pytest.fixture
def when():
    return Time(datetime.datetime(2024, 9, 25, 21, 56, 37, tzinfo=datetime.UTC))


@pytest.fixture
def hyg30(ago, when):
    hyg = Catalogue.bundled()
    hyg.build_planets(ago, when)
    return hyg

@pytest.fixture
def ago():
    return EarthLocation(17.27 * u.deg, 48.37 * u.deg, 531 * u.m)

@pytest.fixture
def altaz(hyg30, ago, when):
    return hyg30.altaz(ago, when, masked=False)


class TestCatalogue:
    def test_load(self, hyg30):
        assert isinstance(hyg30, Catalogue)

    def test_can_count(self, hyg30):
        assert hyg30.count == 5077

    def test_with_planets(self, hyg30, ago, when):
        assert len(hyg30.altaz(ago, when, masked=False)) == 5077

    def test_polaris(self, hyg30, ago, when):
        altaz = hyg30.altaz(ago, when, masked=False)
        # Check that the altitude of Polaris is within 1 degree of the observer's latitude
        assert altaz[54].alt.degree == pytest.approx(ago.lat.degree, abs=1)
        # Check that the azimuth of Polaris is within 1 degree of north (on northern hemisphere)
        assert abs((altaz[54].az.degree + 180) % 360 - 180) == pytest.approx(0, abs=1)

    def test_sirius(self, hyg30, ago, when):
        altaz = hyg30.altaz(ago, when, masked=False)
        assert altaz[7].alt.degree == pytest.approx(-25.6, abs=0.2)
        assert altaz[7].az.degree == pytest.approx(86.6, abs=0.2)

    def test_planets(self, hyg30, ago, when):
        hyg30.build_planets(ago, when)
        assert len(hyg30.planets_skycoord) == 7

    def test_jupiter_is_really_bright(self, hyg30, ago, when):
        assert hyg30.vmag(ago, when, masked=False)[3] == pytest.approx(-2, abs=0.5)

    def test_vmag(self, hyg30, ago, when):
        vmag = hyg30.vmag(ago, when, masked=False)
        assert vmag.shape == (5077,)
        assert vmag[7] == pytest.approx(-1.45, abs=0.05)

    def test_altaz_is_a_skycoord(self, altaz):
        assert isinstance(altaz, SkyCoord)


class TestPlanetBrightness:
    """
    Against the published magnitudes, on dates when the phase angle and the elongation -- which
    was passed in its place -- are furthest apart: oppositions (180 degrees against nought) and a
    greatest elongation (47 against 89). Saturn's formula ignores the phase, and is the control.
    """
    @pytest.mark.parametrize('name, when, published', [
        ('Mars', '2025-01-16T00:00', -1.4),
        ('Jupiter', '2024-12-07T00:00', -2.8),
        ('Venus', '2025-01-10T18:00', -4.6),
        ('Saturn', '2025-09-21T00:00', 0.6),
    ])
    def test_as_published(self, ago, name, when, published):
        catalogue = Catalogue.bundled()
        catalogue.build_planets(ago, Time(when))
        vmag = catalogue.planets[catalogue.planets.name == name].vmag.iloc[0]
        assert vmag == pytest.approx(published, abs=0.25)

    def test_the_phase_angle_at_opposition_is_nought(self):
        """ The triangle Sun-Earth-planet laid flat: the Sun 1 au away, the planet 1.5 au out and 0.5 from here """
        assert Catalogue.phase_angle(1.5 * u.au, 0.5 * u.au, 1 * u.au).degree == pytest.approx(0, abs=1e-6)
        # A right angle at the planet: the Sun-planet and Earth-planet sides 1 au each, sqrt 2 apart
        assert Catalogue.phase_angle(1 * u.au, 1 * u.au, 2 ** 0.5 * u.au).degree == pytest.approx(90)


class TestRefraction:
    """ For the air at the station's height: a mountain's sky is refracted less than the sea's """
    def lift(self, height):
        """ How far refraction lifts the low stars, degrees, at a place this high """
        where = EarthLocation(-155.48 * u.deg, 19.82 * u.deg, height)
        when = Time('2026-10-03T13:40:41')
        catalogue = Catalogue.bundled()
        seen = catalogue.altaz(where, when, planets=False, masked=False)
        vacuum = seen.transform_to(AltAz(location=where, obstime=when, pressure=0 * u.hPa))
        low = (vacuum.alt.degree > 5) & (vacuum.alt.degree < 10)
        return (seen.alt.degree - vacuum.alt.degree)[low]

    def test_less_on_a_mountain_by_the_pressure(self):
        ratio = (self.lift(4150 * u.m) / self.lift(0 * u.m)).mean()
        assert ratio == pytest.approx(0.6, abs=0.03), "about 600 hPa at 4150 m against 1013 at the sea"

    def test_still_there_at_sea_level(self):
        assert self.lift(0 * u.m).min() > 0.08, "five to ten arcminutes at 5 to 10 degrees"
