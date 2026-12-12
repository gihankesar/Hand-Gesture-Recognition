import unittest
import numpy as np
from gesture.local_geometry import extract_local


class LocalGeometryTests(unittest.TestCase):
    def setUp(self):
        self.p = np.random.default_rng(42).normal(size=(21, 3))
        self.p[0] = [0, 0, 0]
        self.p[5] = [-1, 2, 0]
        self.p[9] = [0, 3, 0]
        self.p[17] = [1, 2, 0]
        self.base = extract_local(self.p)
        self.assertIsNotNone(self.base)

    def test_origin_and_basis(self):
        np.testing.assert_allclose(self.base.coordinates[0], 0)
        np.testing.assert_allclose(self.base.basis.T @ self.base.basis, np.eye(3), atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(self.base.basis), 1)
        self.assertAlmostEqual(np.linalg.norm(self.base.coordinates[17] - self.base.coordinates[5]), 1)

    def test_translation(self):
        np.testing.assert_allclose(extract_local(self.p + [30, -8, 12]).coordinates, self.base.coordinates, atol=1e-12)

    def test_scale(self):
        for scale in (0.1, 2, 100):
            np.testing.assert_allclose(extract_local(self.p * scale).coordinates, self.base.coordinates, atol=1e-12)

    def test_rotation(self):
        for axis in range(3):
            for angle in (0.3, 1.57, 2.9):
                r = np.eye(3)
                i, j = (axis + 1) % 3, (axis + 2) % 3
                c, s = np.cos(angle), np.sin(angle)
                r[i, i] = r[j, j] = c
                r[i, j], r[j, i] = -s, s
                result = extract_local(self.p @ r.T)
                np.testing.assert_allclose(result.coordinates, self.base.coordinates, atol=1e-12)

    def test_orientation(self):
        self.assertAlmostEqual(self.base.palm_orientation, 0)
        r = np.array([[1,0,0],[0,0,-1],[0,1,0]])
        self.assertAlmostEqual(extract_local(self.p @ r.T).palm_orientation, 90)

    def test_mirror_behavior(self):
        mirrored = extract_local(self.p * [-1, 1, 1])
        np.testing.assert_allclose(mirrored.coordinates, self.base.coordinates * [1, 1, -1], atol=1e-12)

    def test_invalid(self):
        for p in (None, np.zeros((21, 2)), np.zeros((21, 3)), np.full((21, 3), np.nan)):
            self.assertIsNone(extract_local(p))
        p = self.p.copy()
        p[9] = [3, 0, 0]
        self.assertIsNone(extract_local(p))

    def test_reconstruction(self):
        reconstructed = self.base.coordinates @ self.base.basis.T * self.base.scale + self.base.origin
        np.testing.assert_allclose(reconstructed, self.p, atol=1e-12)


if __name__ == '__main__':
    unittest.main()
