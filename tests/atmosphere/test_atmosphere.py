#!/usr/bin/env python
import unittest, math, datetime
import random
import pytest
import numpy as np

from astropy import units as u
from astropy.coordinates import Angle

from demeteor.physics.atmosphere import AirMass, AirDensity, asmodeus_density, us1976_density


class TestAtmosphere:
    def test_airmass90(self):
        assert AirMass.kasten_young(Angle(90 * u.deg)).value == pytest.approx(1.0, rel=1e-3)

    def test_airmass0(self):
        assert AirMass.kasten_young(Angle(0 * u.deg)).value == pytest.approx(38, abs=0.5)

    def test_airmass45(self):
        assert AirMass.kasten_young(Angle(45 * u.deg)).value == pytest.approx(np.sqrt(2), abs=0.01)

    def test_density_high(self):
        toohigh = AirDensity.isa(600 * u.km)
        assert toohigh.unit == u.Pa
        assert toohigh.value == pytest.approx(0)

    def test_density_10km(self):
        at10km = AirDensity.isa(10 * u.km)
        assert at10km.unit == u.Pa
        assert at10km.value == pytest.approx(28436, rel=0.05)

    def test_attenuate(self):
        appmag = AirMass.attenuate(1 * u.mag, 5)
        assert appmag.unit == u.mag
        assert appmag.value == pytest.approx(0.27542287, rel=1e-5)


#    def testAttenuate_1_1(self):
#        self.assertEqual(atmosphere.attenuate(1, 1), math.exp(constants.ATTENUATION_ONE_AIR_MASS))
#
#    def testAttenuate_4_7(self):
#        self.assertEqual(atmosphere.attenuate(4, 7), 4 * math.exp(constants.ATTENUATION_ONE_AIR_MASS * 7))
#
#    def testAttenuate_5_3(self):
#        self.assertEqual(atmosphere.attenuate(5, 3), 5 * math.exp(constants.ATTENUATION_ONE_AIR_MASS * 3))
#
#
#class CaseRadiometry(unittest.TestCase):
#    def testFluxDensityZero(self):
#        self.assertEqual(radiometry.flux_density(0, 1), 0)
#
#    def testFluxDensityFar(self):
#        self.assertEqual(radiometry.flux_density(1, math.inf), 0)
#
#    def testFluxDensityNormal(self):
#        self.assertEqual(radiometry.flux_density(4 * math.pi, 1), 1)
#
#    def testApparentMagnitudeSun(self):
#        self.assertAlmostEqual(radiometry.apparent_magnitude(1361), constants.APPARENT_MAGNITUDE_SUN, delta = 0.01)


#class CaseMeteor(unittest.TestCase):
#    def setUp(self):
#        self.observer = observer.Observer(
#            'default',
#            self.dataset,
#            None,
#            latitude    = 47,
#            longitude   = 18,
#            elevation   = 531,
#        )
#        self.position = coord.Vector3D.fromGeodetic(48, 17, 120000)
#        self.meteor = meteor.Meteor(
#            mass        = 1,
#            density     = 800,
#            position    = self.position,
#            velocity    = -self.position / self.position.norm() * 50000,
#            timestamp   = datetime.datetime.now(),
#        )
#        self.meteor.flyRK4(10, 10)
#        self.sighting = sighting.PointSighting(sighting.Sighting(self.observer, self.meteor))
#
#    def testSimpleMeteor(self):
#        pass


# class CaseVector3D(unittest.TestCase):
#     def setUp(self):
#         self.a = coord.Vector3D(57, 38, 49)
#         self.b = coord.Vector3D(14, 33, 50)
#
#         self.meteor_local = -coord.Vector3D.from_spherical(42, 130, 50000)
#         self.meteor_down = -coord.Vector3D.from_spherical(90, 0, 50000)
#         self.meteor_to_north = -coord.Vector3D.from_spherical(0, 0, 20000)
#         self.meteor_arbitrary = -coord.Vector3D.from_spherical(15.2645, 231.8453, 36256)
#
#         self.modra = coord.Vector3D.from_geodetic(48.352, 17.313, 531)
#         self.null_island = coord.Vector3D.from_geodetic(0, 0, 0)
#         self.north_pole = coord.Vector3D.from_geodetic(90, 0, 0)
#         self.south_pole = coord.Vector3D.from_geodetic(-90, 0, 0)
#
#         self.modra_meteor_ECEF = (-self.meteor_local).altaz_to_dxdydz_at(self.modra)
#
#
#     def testAdd(self):
#         self.assertEqual(self.a + self.b, coord.Vector3D(71, 71, 99))
#
#     def testSub(self):
#         self.assertEqual(self.a - self.b, coord.Vector3D(43, 5, -1))
#
#     def testNorm(self):
#         self.assertEqual(self.a.norm(), math.sqrt(57*57 + 38*38 + 49*49))
#
#     def testGeodetic(self):
#         coord = self.modra.to_geodetic()
#         self.assertAlmostEqual(coord.lat, 48.352, delta = 1e-12)
#         self.assertAlmostEqual(coord.lon, 17.313, delta = 1e-12)
#         self.assertAlmostEqual(coord.alt, 531, delta = 1e-12)
#
#     def test_null_island_arbitrary(self):
#         meteor_local = self.meteor_local.altaz_to_dxdydz_at(self.null_island)
#         self.assertAlmostEqual(meteor_local.x, -np.sin(np.radians(42)) * 50000, delta = 1e-10)
#         self.assertAlmostEqual(meteor_local.y, -np.cos(np.radians(42)) * np.sin(np.radians(130)) * 50000, delta = 1e-10)
#         self.assertAlmostEqual(meteor_local.z, -np.cos(np.radians(42)) * np.cos(np.radians(130)) * 50000, delta = 1e-10)
#
#     def test_modra_down(self):
#         meteor_local = self.meteor_down.altaz_to_dxdydz_at(self.modra)
#         self.assertAlmostEqual(meteor_local.x, -np.cos(np.radians(48.352)) * np.cos(np.radians(17.313)) * 50000, delta = 1e-10)
#         self.assertAlmostEqual(meteor_local.y, -np.cos(np.radians(48.352)) * np.sin(np.radians(17.313)) * 50000, delta = 1e-10)
#         self.assertAlmostEqual(meteor_local.z, -np.sin(np.radians(48.352)) * 50000, delta = 1e-10)
#
#     def test_poles(self):
#         north = self.meteor_down.altaz_to_dxdydz_at(self.north_pole)
#         south = self.meteor_down.altaz_to_dxdydz_at(self.south_pole)
#         summed = north + south
#
#         self.assertAlmostEqual(summed.x, 0, delta=1e-10)
#         self.assertAlmostEqual(summed.y, 0, delta=1e-10)
#         self.assertAlmostEqual(summed.z, 0, delta=1e-10)
#
#
#     def test_WGS84_pyproj(self):
#         import pyproj
#         ecef = pyproj.Proj(proj='geocent', ellps='WGS84', datum='WGS84')
#         lla = pyproj.Proj(proj='latlong', ellps='WGS84', datum='WGS84')
#         for a in range(0, 10):
#             lat = np.random.uniform(-90, 90)
#             lon = np.random.uniform(-180, 180)
#             alt = np.random.uniform(-1e6, 1e6)
#             x, y, z = pyproj.transform(lla, ecef, lon, lat, alt)
#             v = coord.Vector3D.from_WGS84(lat, lon, alt)
#
#             self.assertAlmostEqual(x, v.x, delta=1e-6)
#             self.assertAlmostEqual(y, v.y, delta=1e-6)
#             self.assertAlmostEqual(z, v.z, delta=1e-6)
#
#
# class CaseVector3DFormatting(unittest.TestCase):
#     def setUp(self):
#         self.vector = coord.Vector3D.from_geodetic(0, 0, 0)
#
#     def test_default(self):
#         self.assertEqual(
#             f"{self.vector}",
#             "(6371000.000000, 0.000000, 0.000000)"
#         )
#
#     def test_cartesian_default(self):
#         self.assertEqual(
#             f"{self.vector:c}",
#             "(6371000, 0, 0)"
#         )
#
#     def test_cartesian_digits(self):
#         self.assertEqual(
#             f"{self.vector:c12.6f}",
#             "(6371000.000000,     0.000000,     0.000000)"
#         )
#
#     def test_spherical_default(self):
#         self.assertEqual(
#             f"{self.vector:s}",
#             "0.000000° 0.000000° 6371000.000000"
#         )
#
#     def test_spherical_digits(self):
#         self.assertEqual(
#             f"{self.vector:sf}",
#             "0.000000° 0.000000° 6371000.000000"
#         )
#
#     def test_spherical_digits2(self):
#         self.assertEqual(
#             f"{self.vector:s.3f}",
#             "0.000° 0.000° 6371000.000"
#         )
#
#     def test_spherical_digits3(self):
#         self.assertEqual(
#             f"{self.vector:s.3f,12.3f}",
#             "0.000° 0.000°  6371000.000"
#         )
#
#     def test_spherical_sci(self):
#         self.assertEqual(
#             f"{self.vector:s10.6f,10.3e}",
#             "  0.000000°   0.000000°  6.371e+06"
#         )
#
#     def test_geodetic_default(self):
#         self.assertEqual(
#             f"{self.vector:g}",
#             "0.000000° N 0.000000° E 0.000000"
#         )
#
#
# class CaseEarthLocation(unittest.TestCase):
#     def setUp(self):
#         self.el = coord.EarthLocation.from_geodetic(48.313525, 17.315423, 531)
#         self.pure1 = coord.Vector3D(10, 20, 30)
#         self.pure2 = coord.Vector3D(10, 20, 30)
#
#     def test_add_pure(self):
#         a = self.pure1 + self.pure2
#         self.assertEqual(a.x, 20)
#         self.assertEqual(a.y, 40)
#         self.assertEqual(a.z, 60)
#
#   #  def test_add_EarthLocation(self):
#   #      with self.assertRaises(TypeError):
#   #          a = self.el + self.pure1
#
#


class TestUS1976:
    """
    Against "Tables of the U.S. Standard Atmosphere, 1976" (pdas.com/bigtables.html, Table 1), which
    reproduces Part 4 of the standard. Below 85 km the density is computed from the standard's
    definition, so these are a check of that computation against the published numbers; above, it
    is the table itself, so they check the interpolation lands on its rows.
    """
    PUBLISHED = [
        (0, 1.2250), (20, 8.8910e-2), (50, 1.0269e-3), (55, 5.6810e-4), (60, 3.0968e-4),
        (65, 1.6321e-4), (70, 8.2829e-5), (75, 3.9921e-5), (80, 1.8458e-5),
    ]

    @pytest.mark.parametrize('km, density', PUBLISHED)
    def test_the_computed_part_is_the_published_one(self, km, density):
        assert us1976_density(km * 1000.0) == pytest.approx(density, rel=1e-4)

    @pytest.mark.parametrize('km, density', [(85, 8.2195e-6), (100, 5.6044e-7), (120, 2.2199e-8),
                                             (200, 2.5407e-10), (1000, 3.5611e-15)])
    def test_the_table_rows(self, km, density):
        assert us1976_density(km * 1000.0) == pytest.approx(density, rel=1e-9)

    def test_the_handover_at_85_km_is_continuous(self):
        below, above = us1976_density(84999.999), us1976_density(85000.0)
        assert below == pytest.approx(above, rel=5e-4)

    def test_it_falls_with_height_everywhere(self):
        heights = np.linspace(-1000.0, 1200e3, 50000)
        assert np.all(np.diff(us1976_density(heights)) < 0)

    def test_between_rows_it_is_log_linear(self):
        middle = us1976_density(102500.0)
        assert middle == pytest.approx(np.sqrt(5.6044e-7 * 2.3325e-7), rel=1e-9)

    def test_a_scalar_in_is_a_float_out_and_an_array_an_array(self):
        assert isinstance(us1976_density(100e3), float)
        assert us1976_density(np.array([90e3, 100e3])).shape == (2,)

    def test_with_units(self):
        density = AirDensity.us1976(100 * u.km)
        assert density.unit == u.kg / u.m**3
        assert density.value == pytest.approx(5.6044e-7)

    def test_the_pressure_named_isa_is_left_as_it_was(self):
        assert AirDensity.isa(10 * u.km).unit == u.Pa


class TestAsmodeusMSIS:
    """
    The profile ASMODEUS flew its meteoroids through, ported: these are asmodeus's own
    air_density_MSIS at those heights, run on its source.
    """
    @pytest.mark.parametrize('height, density', [
        (-10.0, 1.2175), (0.0, 1.218), (250.0, 1.18556822), (80123.0, 1.98762718e-05),
        (99999.9, 4.18807440e-07), (123456.0, 1.20591839e-08), (400001.0, 7.68978856e-13),
        (499700.0, 9.55786678e-14), (500000.0, 0.0), (600000.0, 0.0),
    ])
    def test_it_is_asmodeus(self, height, density):
        assert asmodeus_density(height) == pytest.approx(density, rel=1e-8)

    def test_it_is_not_the_standard(self):
        # A quarter less air at 100 km: which of the two a fit assumes changes its drag
        assert asmodeus_density(100e3) / us1976_density(100e3) == pytest.approx(0.747, abs=0.01)

