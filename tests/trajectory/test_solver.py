"""
demeteor.trajectory.solve: lines of sight in, a line, a speed and the clocks' offsets out.

Hand-built cases check the geometry exactly; the fixtures in data/, made by vamos, check what comes
out of noisy, realistic data against the truth they were made from.
"""
import copy
import datetime
import math
import pathlib
import time

import numpy as np
import pytest
import yaml
from astropy import units as u
from astropy.coordinates import ITRS, AltAz, CartesianRepresentation, EarthLocation
from astropy.time import Time
from scipy.optimize import brentq as sp_brentq

from demeteor.trajectory import JobError, SolveError, resample, solve
from demeteor.trajectory.geodesy import ecef, enu, geodetic, line_of_sight
from demeteor.trajectory.solver import _radiant

DATA = pathlib.Path(__file__).parent / 'data'
EPOCH = datetime.datetime(2025, 10, 1, 20, 20, 20, tzinfo=datetime.UTC)

AGO = (48.372763, 17.273933, 580.0)
ARBO = (48.323447, 18.368468, 244.0)
KNM = (49.307336, 18.765383, 459.61)


def load(name):
    return yaml.safe_load((DATA / f'{name}-job.yaml').read_text()), yaml.safe_load((DATA / f'{name}-truth.yaml').read_text())


def vector(mapping):
    return np.array([mapping[axis] for axis in 'xyz'])


def angle(a, b):
    return math.degrees(math.acos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1)))


def exact_job(sites=(AGO, ARBO, KNM), offsets=(0.0, 0.4, -0.25), fps=(20.0, 25.0, 30.0), sigma=0.02,
              rates=(0.0, 0.0, 0.0)):
    """
    A straight meteor at 30 km/s seen without noise: each site's lines of sight point exactly at it,
    on the site's own frame grid, with its clock off by its offset and gaining its rate per second.
    """
    start = ecef(48.6, 17.9, 105e3)
    velocity = 30e3 * np.array([-0.2, 0.9, -0.38]) / np.linalg.norm([-0.2, 0.9, -0.38])
    observers = []
    for index, (site, offset, rate, gain) in enumerate(zip(sites, offsets, fps, rates, strict=True)):
        origin = ecef(*site)
        rows = enu(site[0], site[1])
        points = []
        for second in np.arange(0.013 * index, 0.8, 1 / rate):
            local = rows @ (start + velocity * second - origin)
            altitude = math.degrees(math.atan2(local[2], math.hypot(local[0], local[1])))
            azimuth = math.degrees(math.atan2(local[0], local[1])) % 360
            reported = EPOCH + datetime.timedelta(seconds=second - offset + gain * second)
            points.append({'time': reported.isoformat(), 'altitude': altitude, 'azimuth': azimuth, 'sigma': sigma})
        observers.append({'id': f'S{index}', 'location': dict(zip(('latitude', 'longitude', 'height'), site, strict=True)),
                          'points': points})
    # S0's clock is the true one, so hold it: by default the reference is whoever has the most points
    return {'format': 'amos-trajectory-job/1', 'observers': observers, 'options': {'reference': 'S0'}}, start, velocity


class TestGeodesy:
    def test_geodetic_is_the_inverse_of_ecef(self):
        latitude, longitude, height = geodetic(ecef(np.array([48.4, -30.2, 89.9]), np.array([17.3, -70.7, 0.0]),
                                                    np.array([130e3, 80e3, 0.0])))
        np.testing.assert_allclose(latitude, [48.4, -30.2, 89.9], atol=1e-9)
        np.testing.assert_allclose(height, [130e3, 80e3, 0.0], atol=1e-4)

    def test_ecef_is_astropys(self):
        location = EarthLocation.from_geodetic(17.273933 * u.deg, 48.372763 * u.deg, 580 * u.m)
        np.testing.assert_allclose(ecef(*AGO), [location.x.to_value(u.m), location.y.to_value(u.m),
                                                location.z.to_value(u.m)], atol=1e-6)

    def test_a_line_of_sight_is_where_astropy_sees_the_point(self):
        # Through astropy's frames, not this module's: topocentric ITRS to AltAz
        location = EarthLocation.from_geodetic(AGO[1] * u.deg, AGO[0] * u.deg, AGO[2] * u.m)
        offset = np.array([30e3, -20e3, 90e3])
        seen = ITRS(CartesianRepresentation(offset * u.m), obstime=Time(EPOCH), location=location).transform_to(
            AltAz(obstime=Time(EPOCH), location=location))
        sight = line_of_sight(AGO[0], AGO[1], seen.alt.to_value(u.deg), seen.az.to_value(u.deg))
        assert angle(sight, offset) < 1e-7


class TestExact:
    def test_the_line_speed_and_offsets_come_back(self):
        job, start, velocity = exact_job()
        result = solve(job)
        assert angle(vector(result['model']['line']['direction']), velocity) < 1e-7
        assert result['speed']['value'] == pytest.approx(30e3, rel=1e-7)
        offsets = {observer['id']: observer['clock']['offset'] for observer in result['observers']}
        assert offsets == pytest.approx({'S0': 0.0, 'S1': 0.4, 'S2': -0.25}, abs=1e-7)
        assert result['residuals']['rms_angle'] < 1e-8

    def test_the_points_are_on_the_meteor(self):
        job, start, velocity = exact_job()
        result = solve(job)
        for observer in result['observers']:
            for point in observer['points']:
                second = (datetime.datetime.fromisoformat(point['corrected_time']) - EPOCH).total_seconds()
                np.testing.assert_allclose(vector(point), start + velocity * second, atol=1e-3)

    def test_the_radiant_is_where_it_came_from(self):
        job, start, velocity = exact_job()
        assert angle(vector(solve(job)['radiant']['itrs']), -velocity) < 1e-7

    def test_the_order_of_points_and_observers_does_not_matter(self):
        job, *_ = exact_job()
        shuffled = copy.deepcopy(job)
        shuffled['observers'].reverse()
        for observer in shuffled['observers']:
            observer['points'].reverse()
        a, b = solve(job), solve(shuffled)
        assert a['speed']['value'] == pytest.approx(b['speed']['value'], rel=1e-9)
        assert angle(vector(a['radiant']['itrs']), vector(b['radiant']['itrs'])) < 1e-8

    def test_a_fixed_clock_fits_no_offsets(self):
        job, *_ = exact_job(offsets=(0.0, 0.0, 0.0))
        job['options'] = {'clock': 'fixed'}
        result = solve(job)
        assert all((observer['clock']['model'], observer['clock']['offset'], observer['clock']['sigma']) == ('fixed', 0.0, 0.0)
                   for observer in result['observers'])
        assert result['speed']['value'] == pytest.approx(30e3, rel=1e-7)

    def test_resampling_follows_the_model(self):
        job, start, velocity = exact_job()
        result = solve(job)
        # Seconds after the result's epoch, the earliest reported time, on the reference's clock
        lead = (EPOCH - datetime.datetime.fromisoformat(result['epoch'])).total_seconds()
        np.testing.assert_allclose(resample(result, [lead, lead + 0.5]), [start, start + 0.5 * velocity], atol=1e-2)

    def test_the_result_is_plain_yaml(self):
        result = solve(exact_job()[0])
        assert yaml.safe_load(yaml.safe_dump(result)) == result

    def test_absolute_magnitude_is_at_100_km(self):
        job, *_ = exact_job()
        for point in job['observers'][0]['points']:
            point['magnitude'] = 2.0
        observer = solve(job)['observers'][0]
        point = observer['points'][0]
        assert point['absolute_magnitude'] == pytest.approx(2.0 - 5 * math.log10(point['range'] / 100e3))

    def test_the_radiant_rotation_is_a_rotation(self):
        # No aberration sneaking in through astropy: a direction is a direction at any distance
        direction = np.array([0.3, -0.9, 0.3]) / np.linalg.norm([0.3, -0.9, 0.3])
        radiant = _radiant(direction, np.zeros((3, 3)), EPOCH)
        itrs = ITRS(CartesianRepresentation(-direction * 1e12 * u.m), obstime=Time(EPOCH))
        from astropy.coordinates import GCRS
        far = itrs.transform_to(GCRS(obstime=Time(EPOCH))).spherical
        assert radiant['right_ascension'] == pytest.approx(far.lon.to_value(u.deg), abs=1e-6)
        assert radiant['declination'] == pytest.approx(far.lat.to_value(u.deg), abs=1e-6)


class TestClocks:
    """ A clock that runs linearly but at its own rate, and timestamps with an error of their own. """

    def test_a_drifting_clock_is_recovered_by_the_drift_model(self):
        job, start, velocity = exact_job(rates=(0.0, 2e-3, -1e-3))
        job['options']['clock'] = 'drift'
        result = solve(job)
        assert result['speed']['value'] == pytest.approx(30e3, rel=1e-8)
        clocks = {observer['id']: observer['clock'] for observer in result['observers']}
        # The clock gains `rate` a second, so it is corrected by losing as much
        assert clocks['S1']['rate'] == pytest.approx(-2e-3 / (1 + 2e-3), abs=1e-7)
        assert clocks['S2']['rate'] == pytest.approx(1e-3 / (1 - 1e-3), abs=1e-7)
        assert {key: clocks['S0'][key] for key in ('model', 'offset', 'sigma', 'rate', 'rate_sigma')} == {
            'model': 'drift', 'offset': 0.0, 'sigma': 0.0, 'rate': 0.0, 'rate_sigma': 0.0}
        for observer in result['observers']:
            for point in observer['points']:
                second = (datetime.datetime.fromisoformat(point['corrected_time']) - EPOCH).total_seconds()
                np.testing.assert_allclose(vector(point), start + velocity * second, atol=1e-3)

    def test_the_offset_model_cannot_follow_it(self):
        job, *_ = exact_job(rates=(0.0, 2e-3, -1e-3))
        result = solve(job)
        assert result['residuals']['rms_along'] > 1.0
        assert result['speed']['value'] != pytest.approx(30e3, rel=1e-6)

    def test_true_clocks_get_no_rate(self):
        # To the microsecond the times are written to: half of one over a 0.8 s sighting is 1e-6
        job, *_ = exact_job()
        job['options']['clock'] = 'drift'
        result = solve(job)
        assert {observer['id']: observer['clock']['rate'] for observer in result['observers']} == pytest.approx(
            {'S0': 0.0, 'S1': 0.0, 'S2': 0.0}, abs=1e-6)

    def test_a_timestamp_sigma_weighs_points_down(self):
        # Frames whose time is uncertain fix the speed less well: its sigma grows with theirs
        job, *_ = exact_job()
        for observer in job['observers']:
            for point in observer['points']:
                point['sigma'] = 0.02
        steady = solve(job)['speed']['sigma']
        for observer in job['observers']:
            observer['time_sigma'] = 0.005
        assert solve(job)['speed']['sigma'] > 3 * steady

    def test_jitter_is_estimated_where_it_is_not_given(self):
        # A hundred frames a second, so that each estimate has some eighty points behind it: with
        # twenty, the scatter of one estimate alone is a sixth of it
        job, *_ = exact_job(fps=(100.0, 100.0, 100.0))
        rng = np.random.default_rng(1)
        for observer in job['observers']:
            observer['sigma'] = 0.001
            for point in observer['points']:
                stamp = datetime.datetime.fromisoformat(point['time'])
                point['time'] = (stamp + datetime.timedelta(seconds=float(rng.normal(0, 0.004)))).isoformat()
                point['sigma'] = 0.001
        result = solve(job)
        for observer in result['observers']:
            assert observer['clock']['jitter_estimated']
            assert observer['clock']['jitter'] == pytest.approx(0.004, rel=0.25)

    def test_exact_stamps_are_estimated_as_none(self):
        result = solve(exact_job()[0])
        assert all(observer['clock']['jitter'] < 1e-6 for observer in result['observers'])

    def test_jitter_none_takes_the_stamps_as_exact(self):
        job, *_ = exact_job()
        job['options']['jitter'] = 'none'
        result = solve(job)
        assert all(observer['clock']['jitter'] == 0.0 and not observer['clock']['jitter_estimated']
                   for observer in result['observers'])

    def test_a_given_jitter_is_used_as_given(self):
        job, *_ = exact_job()
        job['observers'][1]['time_sigma'] = 0.003
        result = solve(job)
        clock = next(o['clock'] for o in result['observers'] if o['id'] == 'S1')
        assert (clock['jitter'], clock['jitter_estimated']) == (0.003, False)

    def test_a_negative_timestamp_sigma_is_refused(self):
        job, *_ = exact_job()
        job['observers'][0]['time_sigma'] = -0.001
        with pytest.raises(JobError, match='time_sigma'):
            solve(job)


class TestRefraction:
    def test_taking_refraction_out_is_astropys_putting_it_in_backwards(self):
        # A point 100 km away at several altitudes, seen through astropy with the catalogue's air
        # and without: the correction must turn the one into the other
        from demeteor.trajectory.documents import Refraction
        location = EarthLocation.from_geodetic(AGO[1] * u.deg, AGO[0] * u.deg, AGO[2] * u.m)
        refraction = Refraction(pressure=1000.0)
        for altitude in (80.0, 45.0, 20.0, 10.0, 5.0):
            alt, az = np.radians(altitude), np.radians(123.0)
            local = 100e3 * np.array([np.cos(alt) * np.sin(az), np.cos(alt) * np.cos(az), np.sin(alt)])
            offset = local @ enu(AGO[0], AGO[1])
            frame = ITRS(CartesianRepresentation(offset * u.m), obstime=Time(EPOCH), location=location)
            apparent = frame.transform_to(AltAz(obstime=Time(EPOCH), location=location, pressure=100000 * u.Pa,
                                                obswl=550 * u.nm)).alt.to_value(u.deg)
            geometric = frame.transform_to(AltAz(obstime=Time(EPOCH), location=location)).alt.to_value(u.deg)
            assert apparent > geometric
            assert refraction.geometric(apparent) == pytest.approx(geometric, abs=0.5 / 3600)

    def test_a_job_with_apparent_altitudes_solves_back_to_the_line(self):
        from demeteor.trajectory.documents import Refraction
        job, start, velocity = exact_job()
        refraction = Refraction(pressure=1000.0)
        for observer in job['observers']:
            for point in observer['points']:
                # Apparent from geometric, by inverting the correction numerically
                geometric = point['altitude']
                apparent = sp_brentq(lambda a, g=geometric: refraction.geometric(a) - g, geometric - 1, geometric + 1)
                point['altitude'] = apparent
        plain = solve(job)
        job['options']['refraction'] = {'pressure': 1000.0}
        corrected = solve(job)
        assert angle(vector(corrected['model']['line']['direction']), velocity) < 1e-6
        assert angle(vector(plain['model']['line']['direction']), velocity) > 1e-3

    def test_unknown_refraction_keys(self):
        job, *_ = exact_job()
        job['options']['refraction'] = {'pressure': 1000.0, 'altitude': 3}
        with pytest.raises(JobError, match='Unknown refraction keys'):
            solve(job)


class TestFixtures:
    """ Noisy data, from vamos. Pulls within a few sigma; a sharper test of the sigmas is vamos's. """

    def test_a_straight_meteor(self):
        job, truth = load('linear')
        result = solve(job)
        assert abs(result['speed']['value'] - truth['speed']) < 4 * result['speed']['sigma']
        off = angle(vector(result['radiant']['itrs']), vector(truth['radiant']))
        assert off < 4 * result['radiant']['sigma_on_sky']
        truths = {observer['id']: observer['clock_offset'] for observer in truth['observers']}
        reference = truths[result['reference']]
        for observer in result['observers']:
            expected = truths[observer['id']] - reference
            assert abs(observer['clock']['offset'] - expected) < max(5 * observer['clock']['sigma'], 1e-3)
        residuals = result['residuals']
        assert 0.6 < residuals['chi2_geometry'] / residuals['dof_geometry'] < 1.5
        assert result['residuals']['rms_angle'] == pytest.approx(0.02, rel=0.3)

    def test_the_heights_are_where_it_flew(self):
        job, truth = load('linear')
        result = solve(job)
        heights = [point['height'] for observer in truth['observers'] for point in observer['points']]
        assert min(heights) - 500 < result['end']['height'] < result['begin']['height'] < max(heights) + 500

    def test_a_decelerating_meteor_gets_a_speed_between_its_first_and_last(self):
        job, truth = load('ablation')
        result = solve(job)
        # The geometry needs no speed, so the radiant is still good; the constant speed is an average
        assert angle(vector(result['radiant']['itrs']), vector(truth['radiant'])) < 0.2
        assert 0.8 * truth['speed'] < result['speed']['value'] < 1.0 * truth['speed']

    def test_the_ablation_model_finds_the_entry_speed(self):
        job, truth = load('ablation')
        job['options'] = {'model': 'ablation', 'reference': job['observers'][0]['id']}
        result = solve(job)
        points = [point for observer in truth['observers'] for point in observer['points']]
        entry = min(points, key=lambda point: point['time'])['speed']
        assert abs(result['speed']['value'] - entry) < 4 * result['speed']['sigma']
        assert result['model']['name'] == 'ablation'
        assert result['model']['parameters']['k'] == pytest.approx(0.121, rel=0.2)
        assert all('speed' in point for observer in result['observers'] for point in observer['points'])

    def test_a_meteor_that_does_not_slow_is_still_solved_by_the_ablation_model(self):
        # A straight meteor at 105 km, on one frame grid for all, with clocks that start at zero: K and
        # sigma say nothing and are held, and the clocks must still be fitted, which a relative
        # finite-difference step at zero did not do
        job, *_ = exact_job(offsets=(0.0, 0.0, 0.0), fps=(25.0, 25.0, 25.0))
        job['options'] |= {'model': 'ablation'}
        result = solve(job)
        assert result['speed']['value'] == pytest.approx(30e3, abs=2.0)
        assert any('No measurable' in warning for warning in result['warnings'])
        assert all(abs(observer['clock']['offset']) < 1e-4 for observer in result['observers'])

    def test_the_constant_speed_on_the_same_meteor_is_slower(self):
        job, truth = load('ablation')
        linear = solve(job)['speed']['value']
        job['options'] = {'model': 'ablation'}
        assert solve(job)['speed']['value'] > linear + 300

    def test_without_sigma_it_is_estimated(self):
        job, truth = load('linear')
        for observer in job['observers']:
            for point in observer['points']:
                del point['sigma']
        result = solve(job)
        assert result['residuals']['sigma_estimated']
        assert math.degrees(result['residuals']['sigma_scale']) == pytest.approx(0.02, rel=0.3)
        assert any('No sigma' in warning for warning in result['warnings'])
        assert abs(result['speed']['value'] - truth['speed']) < 4 * result['speed']['sigma']

    def test_it_is_fast_enough_to_solve_while_a_page_waits(self):
        job, _ = load('ablation')
        points = sum(len(observer['points']) for observer in job['observers'])
        started = time.perf_counter()
        solve(job)
        elapsed = time.perf_counter() - started
        assert points > 150
        assert elapsed < 2.0, f"{points} points took {elapsed:.2f} s"


class TestRefusals:
    def test_not_a_job(self):
        with pytest.raises(JobError, match='Not a amos-trajectory-job/1'):
            solve({'format': 'amos-reduction/1'})

    def test_one_observer(self):
        job, *_ = exact_job()
        job['observers'] = job['observers'][:1]
        with pytest.raises(JobError, match='1 observers'):
            solve(job)

    def test_one_point(self):
        job, *_ = exact_job()
        job['observers'][1]['points'] = job['observers'][1]['points'][:1]
        with pytest.raises(JobError, match='1 points'):
            solve(job)

    def test_a_time_without_a_zone(self):
        job, *_ = exact_job()
        job['observers'][0]['points'][0]['time'] = '2025-10-01T20:20:20'
        with pytest.raises(JobError, match='no time zone'):
            solve(job)

    def test_a_reading_that_is_not_a_number(self):
        job, *_ = exact_job()
        job['observers'][0]['points'][3]['altitude'] = float('nan')
        with pytest.raises(JobError, match='not finite'):
            solve(job)

    def test_sigma_for_some_and_not_others(self):
        job, *_ = exact_job()
        del job['observers'][0]['points'][0]['sigma']
        with pytest.raises(JobError, match='for all of them or for none'):
            solve(job)

    def test_an_unknown_atmosphere(self):
        job, *_ = exact_job()
        job['options']['atmosphere'] = 'mars'
        with pytest.raises(JobError, match='Unknown atmosphere'):
            solve(job)

    def test_an_unknown_reference(self):
        job, *_ = exact_job()
        job['options'] = {'reference': 'XYZ'}
        with pytest.raises(JobError, match='reference'):
            solve(job)

    def test_observers_that_see_it_in_one_plane(self):
        # Both stations in the plane through the geocentre and the meteor's line: each sees the
        # meteor in that same plane, and two identical planes cross nowhere in particular
        start, end = ecef(48.0, 17.0, 100e3), ecef(48.5, 19.0, 90e3)
        observers = []
        for index, fraction in enumerate((0.3, 0.7)):
            inside = fraction * start + (1 - fraction) * end
            site = geodetic(inside / np.linalg.norm(inside) * 6366e3)
            origin, rows = ecef(*site), enu(site[0], site[1])
            points = []
            for step in np.linspace(0, 1, 10):
                local = rows @ (start + step * (end - start) - origin)
                points.append({'time': (EPOCH + datetime.timedelta(seconds=float(step))).isoformat(),
                               'altitude': math.degrees(math.atan2(local[2], math.hypot(local[0], local[1]))),
                               'azimuth': math.degrees(math.atan2(local[0], local[1])) % 360})
            observers.append({'id': str(index), 'points': points,
                              'location': {'latitude': float(site[0]), 'longitude': float(site[1]), 'height': float(site[2])}})
        with pytest.raises(SolveError, match='same plane'):
            solve({'format': 'amos-trajectory-job/1', 'observers': observers})
