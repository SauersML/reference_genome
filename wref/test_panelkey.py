import unittest, numpy as np
from panelkey import prefix, slice_keys


class T(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.R = rng.integers(1, 2 ** 63, size=(50, 2), dtype=np.uint64)
        self.B = np.uint64(0x9E3779B97F4A7C15)

    def key(self, nodes, orient, s, e):
        H, pinv = prefix(np.array(nodes), np.array(orient), self.R, self.B)
        return int(slice_keys(H, pinv, np.array([s]), np.array([e]))[0])

    def test_swapped_order_differs(self):
        # L -> a -> b -> R versus L -> b -> a -> R: same node multiset, different order
        k1 = self.key([1, 10, 11, 2], [0, 0, 0, 0], 1, 3)
        k2 = self.key([1, 11, 10, 2], [0, 0, 0, 0], 1, 3)
        self.assertNotEqual(k1, k2)

    def test_offset_invariant(self):
        k1 = self.key([1, 10, 11, 2], [0, 0, 0, 0], 1, 3)
        k2 = self.key([5, 6, 7, 1, 10, 11, 2], [0] * 7, 4, 6)
        self.assertEqual(k1, k2)

    def test_orientation_differs(self):
        self.assertNotEqual(self.key([1, 10, 2], [0, 0, 0], 1, 2), self.key([1, 10, 2], [0, 1, 0], 1, 2))

    def test_empty_slices_equal(self):
        self.assertEqual(self.key([1, 2], [0, 0], 1, 1), self.key([3, 4, 5], [0, 0, 0], 2, 2))
