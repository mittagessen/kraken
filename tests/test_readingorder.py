# -*- coding: utf-8 -*-
import unittest
from typing import Sequence, Tuple

import numpy as np
import pytest
import shapely.geometry as geom

from kraken.containers import BaselineLine, BBoxLine, Region
from kraken.lib.segmentation import is_in_region, polygonal_reading_order, reading_order, topsort


def bbox_from_polygon(polygon: Sequence[Tuple[int, int]]) -> BBoxLine:
    """Convert polygon coordinates to a BBoxLine."""
    linestr = geom.LineString(polygon)
    b = linestr.bounds  # (minx, miny, maxx, maxy)
    return BBoxLine(id='_test', bbox=(int(b[0]), int(b[1]), int(b[2]), int(b[3])))


class TestReadingOrder(unittest.TestCase):

    """
    Test the reading order algorithms.
    """
    def test_is_in_region(self):
        """
        A line should be in its rectangular bounding box.
        """
        line = geom.LineString([(0, 0), (1, 1)])
        polygon = geom.Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
        self.assertTrue(is_in_region(line, polygon))

    def test_is_in_region2(self):
        """
        A real baseline should be in its polygonization.
        """
        line = geom.LineString([(268, 656), (888, 656)])
        polygon = geom.Polygon([(268, 656), (265, 613), (885, 611), (888, 656), (885, 675), (265, 672)])
        self.assertTrue(is_in_region(line, polygon))

    def test_is_in_region3(self):
        """
        A line that does not cross the box should not be in the region.
        """
        line = geom.LineString([(2, 2), (1, 1)])
        polygon = geom.Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
        self.assertFalse(is_in_region(line, polygon))

    def test_order_simple_over_under(self):
        """
        Two lines (as their polygonal boundaries) are already in order.
        In this example, the boundaries are rectangles that align vertically,
        have horizontal base lines and do not overlap or touch::

            AAAA

            BBBB

        The reading order should be the same for left-to-right and right-to-left.
        """
        polygon0 = [[10, 10], [10, 20], [100, 20], [100, 10], [10, 10]]
        polygon1 = [[10, 30], [10, 40], [100, 40], [100, 30], [10, 30]]
        order_lr = reading_order([bbox_from_polygon(line) for line in [polygon0, polygon1]])
        order_rl = reading_order([bbox_from_polygon(line) for line in [polygon0, polygon1]], 'rl')
        # line0 should come before line1
        self.assertEqual(order_lr, [0, 1], "Reading order is not as expected: {}".format(order_lr))
        self.assertEqual(order_rl, [0, 1], "Reading order is not as expected: {}".format(order_rl))

    def test_order_simple_over_under_touching(self):
        """
        Two lines (as their polygonal boundaries) are already in order.
        In this example, the boundaries are rectangles that align vertically,
        have horizontal base lines and touch::

            AAAA
            BBBB

        The reading order should be the same for left-to-right and right-to-left.
        """
        polygon0 = [[10, 10], [10, 30], [100, 30], [100, 10], [10, 10]]
        polygon1 = [[10, 30], [10, 40], [100, 40], [100, 30], [10, 30]]
        order_lr = reading_order([bbox_from_polygon(line) for line in [polygon0, polygon1]])
        order_rl = reading_order([bbox_from_polygon(line) for line in [polygon0, polygon1]], 'rl')
        # line0 should come before line1
        self.assertEqual(order_lr, [0, 1], "Reading order is not as expected: {}".format(order_lr))
        self.assertEqual(order_rl, [0, 1], "Reading order is not as expected: {}".format(order_rl))

    def test_order_simple_left_right(self):
        """
        Two lines (as their polygonal boundaries) are already in order.
        In this example, the boundaries are rectangles that align horizontally,
        have horizontal base lines and do not overlap or touch::

            AAAA  BBBB

        """
        polygon0 = [[10, 10], [10, 20], [100, 20], [100, 10], [10, 10]]
        polygon1 = [[150, 10], [150, 20], [250, 20], [250, 10], [150, 10]]
        order = reading_order([bbox_from_polygon(line) for line in [polygon0, polygon1]])
        # line0 should come before line1
        self.assertEqual(order, [0, 1], "Reading order is not as expected: {}".format(order))

    def test_order_simple_left_right_touching(self):
        """
        Two lines (as their polygonal boundaries) are already in order.
        In this example, the boundaries are rectangles that align horizontally,
        have horizontal base lines and touch::

            AAAABBBB

        """
        polygon0 = [[10, 10], [10, 20], [100, 20], [100, 10], [10, 10]]
        polygon1 = [[100, 10], [100, 20], [250, 20], [250, 10], [100, 10]]
        order = reading_order([bbox_from_polygon(line) for line in [polygon0, polygon1]])
        # line0 should come before line1
        self.assertEqual(order, [0, 1], "Reading order is not as expected: {}".format(order))

    def test_order_simple_right_left(self):
        """
        Two lines (as their polygonal boundaries) are in reverse RTL-order.
        In this example, the boundaries are rectangles that align horizontally,
        have horizontal base lines and do not overlap or touch::

            BBBB  AAAA

        """
        polygon0 = [[10, 10], [10, 20], [100, 20], [100, 10], [10, 10]]
        polygon1 = [[150, 10], [150, 20], [250, 20], [250, 10], [150, 10]]
        order = reading_order([bbox_from_polygon(line) for line in [polygon0, polygon1]], 'rl')
        # line1 should come before line0
        self.assertEqual(order, [1, 0], "Reading order is not as expected: {}".format(order))

    def test_order_simple_right_left_touching(self):
        """
        Two lines (as their polygonal boundaries) are in reverse RTL-order.
        In this example, the boundaries are rectangles that align horizontally,
        have horizontal base lines and touch::

            BBBBAAAA

        """
        polygon0 = [[10, 10], [10, 20], [100, 20], [100, 10], [10, 10]]
        polygon1 = [[100, 10], [100, 20], [250, 20], [250, 10], [100, 10]]
        order = reading_order([bbox_from_polygon(line) for line in [polygon0, polygon1]], 'rl')
        # line1 should come before line0
        self.assertEqual(order, [1, 0], "Reading order is not as expected: {}".format(order))

    def test_order_two_columns_rtl(self):
        """
        Multi-line right column precedes multi-line left column in RTL mode.
        """
        lines = [
            BBoxLine(id='l1', bbox=(10, 10, 100, 20)),
            BBoxLine(id='l2', bbox=(10, 30, 100, 40)),
            BBoxLine(id='r1', bbox=(150, 10, 250, 20)),
            BBoxLine(id='r2', bbox=(150, 30, 250, 40)),
        ]
        self.assertEqual(reading_order(lines, 'rl'), [2, 3, 0, 1])

    def _order_columns(self, left, right, text_direction):
        """
        Orders two regions (x0, y0, x1, y1) containing two lines each.
        """
        lines, regions = [], []
        for name, (x0, y0, x1, y1) in (('l', left), ('r', right)):
            regions.append(Region(id=name, boundary=[(x0, y0), (x1, y0), (x1, y1), (x0, y1)]))
            for idx, y in enumerate((y0 + 50, y0 + 150)):
                lines.append(BaselineLine(id=f'{name}{idx}', baseline=[(x0 + 20, y), (x1 - 20, y + 3)], boundary=None))
        return polygonal_reading_order(lines, text_direction, regions)

    def test_order_overlapping_columns(self):
        """
        Slightly overlapping columns follow the text direction, whichever starts higher.
        """
        for offset in (-27, 0, 27):
            left, right = (200, 300 + offset, 1015, 2000), (1000, 300, 1800, 2000)
            with self.subTest(offset=offset):
                self.assertEqual(self._order_columns(left, right, 'rl'), [2, 3, 0, 1])
                self.assertEqual(self._order_columns(left, right, 'lr'), [0, 1, 2, 3])

    def test_order_overlapping_stacked_regions(self):
        """
        Slightly overlapping regions below each other are still ordered top to bottom.
        """
        left, right = (200, 900, 1015, 2000), (1000, 300, 1800, 800)
        for text_direction in ('lr', 'rl'):
            with self.subTest(text_direction=text_direction):
                self.assertEqual(self._order_columns(left, right, text_direction), [2, 3, 0, 1])

    def test_order_real_reverse(self):
        """
        Real example: lines are in reverse order.
        The reading order should be the same for left-to-right and right-to-left.
        """
        polygon0 = [[474, 2712], [466, 2669], [1741, 2655], [1749, 2696], [1746, 2709], [474, 2725]]
        polygon1 = [[493, 2409], [488, 2374], [1733, 2361], [1741, 2395], [1738, 2409], [493, 2422]]
        order_lr = reading_order([bbox_from_polygon(line) for line in [polygon0, polygon1]])
        order_rl = reading_order([bbox_from_polygon(line) for line in [polygon0, polygon1]], 'rl')
        # line1 should come before line0
        self.assertEqual(order_lr, [1, 0], "Reading order is not as expected: {}".format(order_lr))
        self.assertEqual(order_rl, [1, 0], "Reading order is not as expected: {}".format(order_rl))

    def test_order_real_in_order(self):
        """
        Real (modified) example: lines are in order.
        The reading order should be the same for left-to-right and right-to-left.
        """
        polygon0 = [[493, 2409], [488, 2374], [1733, 2361], [1741, 2395], [1738, 2409], [493, 2422]]
        polygon1 = [[474, 2712], [466, 2669], [1741, 2655], [1749, 2696], [1746, 2709], [474, 2725]]
        order_lr = reading_order([bbox_from_polygon(line) for line in [polygon0, polygon1]])
        order_rl = reading_order([bbox_from_polygon(line) for line in [polygon0, polygon1]], 'rl')
        # line0 should come before line1
        self.assertEqual(order_lr, [0, 1], "Reading order is not as expected: {}".format(order_lr))
        self.assertEqual(order_rl, [0, 1], "Reading order is not as expected: {}".format(order_rl))

    def test_topsort_ordered(self):
        """
        Return list for three lines that are already in order.
        """
        partial_sort = np.array([[1, 1, 1], [0, 1, 1], [0, 0, 1]])
        expected = [0, 1, 2]
        self.assertTrue(np.array_equal(topsort(partial_sort), expected))

    def test_topsort_ordered_no_self(self):
        """
        Return list for three lines that are already in order.
        """
        partial_sort = np.array([[0, 1, 1], [0, 0, 1], [0, 0, 0]])
        expected = [0, 1, 2]
        self.assertTrue(np.array_equal(topsort(partial_sort), expected))

    def test_topsort_unordered(self):
        """
        Return list for three lines that are partially in order.
        """
        partial_sort = np.array([[1, 1, 1], [0, 1, 0], [0, 1, 1]])
        expected = [0, 2, 1]
        self.assertTrue(np.array_equal(topsort(partial_sort), expected))

    def test_topsort_unordered_no_self(self):
        """
        Return list for three lines that are partially in order.
        """
        partial_sort = np.array([[0, 1, 1], [0, 0, 0], [0, 1, 0]])
        expected = [0, 2, 1]
        self.assertTrue(np.array_equal(topsort(partial_sort), expected))
