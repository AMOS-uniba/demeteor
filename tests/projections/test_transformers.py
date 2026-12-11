import numpy as np

import pytest

from demeteor.projections.transformers import LinearTransformer, ExponentialTransformer, BiexponentialTransformer, \
    SaneBiexponentialTransformer, SaneExponentialTransformer


def pytest_generate_tests(metafunc):
    if hasattr(metafunc.cls, 'params'):
        funcarglist = metafunc.cls.params.get(metafunc.function.__name__, None)

        if funcarglist:
            argnames = sorted(funcarglist[0])
            metafunc.parametrize(
                argnames, [[funcargs[name] for name in argnames] for funcargs in funcarglist]
            )


class BaseTestTransformer:
    transformer = None

    params = dict(
        test_inversion=[
            dict(r=r)
            for r in np.linspace(0, np.pi / 2, 100)
        ],
    )

    def test_inversion(self, r):
        assert self.transformer.invert(self.transformer(r)) == pytest.approx(r, abs=1e-9)


@pytest.fixture
def lin():
    return LinearTransformer(1.25)


@pytest.fixture
def vsd():
    return ExponentialTransformer(0.95, 0.28, 0.05)


@pytest.fixture
def vsdpq():
    return BiexponentialTransformer(1.2, 0.3, -0.05, 0.2, 0.01)


class TestLinearTransformer(BaseTestTransformer):
    transformer = LinearTransformer(1.25)

    def test_inverse(self, lin):
        assert lin.invert(lin(4.05)) == pytest.approx(4.05, rel=1e-12)


class TestExponentialTransformer(BaseTestTransformer):
    transformer = ExponentialTransformer(0.95, 0.28, 0.05)

    def test_inverse_1(self, vsd):
        assert vsd.invert(vsd(0.775)) == pytest.approx(0.775, rel=1e-12)

    def test_inverse_2(self, vsd):
        assert vsd.invert(vsd(0.27)) == pytest.approx(0.27, rel=1e-12)

    def test_inverse_3(self, vsd):
        assert vsd.invert(vsd(0.999)) == pytest.approx(0.999, rel=1e-12)


class TestBiexpTransformer(BaseTestTransformer):
    transformer = BiexponentialTransformer(1.2, 0.3, -0.05, 0.2, 0.01)

    def test_inverse_1(self, vsdpq):
        assert vsdpq.invert(vsdpq(0.775)) == pytest.approx(0.775, rel=1e-12)

    def test_inverse_2(self, vsdpq):
        assert vsdpq.invert(vsdpq(0.27)) == pytest.approx(0.27, rel=1e-12)

    def test_inverse_3(self, vsdpq):
        assert vsdpq.invert(vsdpq(0.999)) == pytest.approx(0.999, rel=1e-12)

    def test_manual(self, vsdpq):
        assert vsdpq(0.895) == pytest.approx(1.0624794369015114, rel=1e-12)

    def test_manual_inverse(self, vsdpq):
        assert vsdpq.invert(1.0624794369) == pytest.approx(0.895, rel=1e-9)


class TestSaneExponentialTransformer(BaseTestTransformer):
    transformer = SaneExponentialTransformer(0.15, 1, 3.24)


class TestSaneBiexponentialTransformer1(BaseTestTransformer):
    transformer = SaneBiexponentialTransformer(1.1, 0.2, 8.15, 0.3, 2.65)


class TestSaneBiexponentialTransformer2(BaseTestTransformer):
    transformer = SaneBiexponentialTransformer(0.125, 0.12, 1.25, 0.008, 1.35)


class TestBeyondAFold:
    """
    A radial function that rises and turns back -- a negative S -- reaches no radius past its top.
    Inverting such a zenith distance gave whatever Newton was left holding after fifty iterations,
    a negative radius here, with a warning; and raised when every element was beyond it.
    """
    FOLDED = BiexponentialTransformer(V=1.0, S=-0.05, D=1.5)    # tops out at u = 1.11, r = 1.73

    def test_what_cannot_be_reached_is_nan(self):
        r = self.FOLDED.invert(np.array([0.2, 0.5, 1.0, 1.3]))
        assert np.isnan(r[3])
        np.testing.assert_allclose(self.FOLDED(r[:3]), [0.2, 0.5, 1.0], atol=1e-9)

    def test_and_the_rest_are_answered(self):
        """ The rising branch's radius, the one nearest the axis """
        assert self.FOLDED.invert(np.array([1.0]))[0] < 1.73

    def test_all_of_it_beyond_is_nan_and_not_an_error(self):
        assert np.isnan(self.FOLDED.invert(np.array([2.0, 3.0]))).all()

    def test_no_warning_either(self, recwarn):
        self.FOLDED.invert(np.array([0.5, 1.3]))
        assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]

    @pytest.mark.parametrize('u', [0.5, np.array([0.5]), np.array([[0.2, 0.5], [1.0, 1.3]])])
    def test_any_shape_in_is_that_shape_out(self, u):
        assert np.shape(self.FOLDED.invert(u)) == np.shape(u)
