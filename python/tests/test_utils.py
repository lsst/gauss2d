import lsst.gauss2d as g2d
from lsst.gauss2d.utils import covar_to_ellipse

import numpy as np
import pytest


def test_covar_to_ellipse():
    rng = np.random.default_rng(1)
    n = 1000
    sigma_x, sigma_y = rng.uniform(0.5, 5, size=(2, n))
    rho = rng.uniform(-0.99, 0.99, size=n)
    r_major, axrat, angle = covar_to_ellipse(sigma_x**2, sigma_y**2, sigma_x*sigma_y*rho)
    for idx in range(n):
        ellipse = g2d.EllipseMajor(g2d.Ellipse(sigma_x[idx], sigma_y[idx], rho[idx]))
        assert r_major[idx] == pytest.approx(ellipse.r_major, rel=1e-10)
        assert axrat[idx] == pytest.approx(ellipse.axrat, rel=1e-10)
        assert np.cos(2*(angle[idx] - ellipse.angle)) == pytest.approx(1, abs=1e-10)


@pytest.mark.parametrize("width", [0, 1e-16, 1e-15, 1e-12, 1e-8])
def test_covar_to_ellipse_round(width):
    # The moments differ from those of a circle by about this fraction
    rng = np.random.default_rng(2)
    n = 10000
    size_sq = rng.uniform(1, 10, size=n)
    x, y, xy = size_sq*(np.array([[1], [1], [0]]) + rng.normal(size=(3, n))*width)
    r_major, axrat, angle = covar_to_ellipse(x, y, xy)
    assert np.all(np.isfinite(angle))
    np.testing.assert_allclose(r_major, np.sqrt(size_sq), rtol=5*width + 1e-15)
    np.testing.assert_allclose(axrat, 1, rtol=10*width + 1e-15)


def test_covar_to_ellipse_thin():
    # The determinant of the last covariance is less than 0 by rounding
    x = np.array([1., 1e-20, 4., 1.0])
    y = np.array([1e-20, 1., 1., 1.0])
    xy = np.array([0., 0., 2., np.nextafter(1., 2.)])
    r_major, axrat, angle = covar_to_ellipse(x, y, xy)
    np.testing.assert_allclose(r_major, np.sqrt([1, 1, 5, 2]), rtol=1e-14)
    np.testing.assert_allclose(axrat, [1e-10, 1e-10, 0, 0], rtol=1e-14, atol=1e-20)
    np.testing.assert_allclose(angle, [0, np.pi/2, np.arctan2(4, 3)/2, np.pi/4], rtol=1e-14)
