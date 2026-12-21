"""任意角度模式：合成轨迹、方向、线段范围、去重和投票。"""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from counting_geometry import LineCrossingState, signed_side
from traffic_pipeline import CountingConfig, VehicleCounter


def counter_for(*lines):
    return VehicleCounter(CountingConfig(line_mode="custom", custom_lines=lines))


def see(counter, tid, point, frame, name="car", conf=.8, width=100, height=100):
    return counter.observe(tid, name, conf, *point, width, height, frame, 25)


class GeometryTests(unittest.TestCase):
    def test_horizontal_direction(self):
        self.assertLess(signed_side((10, 50), (80, 50), (45, 30)), 0)
        self.assertGreater(signed_side((10, 50), (80, 50), (45, 70)), 0)

    def test_diagonal_two_directions(self):
        counter = counter_for(((.2, .2), (.8, .8)))
        for tid, points in [(1, [(45, 25), (45, 65)]), (2, [(55, 75), (55, 35)])]:
            for i, point in enumerate(points, 1):
                see(counter, tid, point, i)
        self.assertEqual(counter.event_dataframe().direction.tolist(), ["正向", "反向"])

    def test_vertical_and_reverse_endpoints(self):
        for line, direction in [
            (((.5, .1), (.5, .9)), "正向"),
            (((.5, .9), (.5, .1)), "反向"),
        ]:
            counter = counter_for(line)
            see(counter, 1, (70, 40), 1)
            see(counter, 1, (30, 40), 2)
            self.assertEqual(counter.event_dataframe().direction.tolist(), [direction])

    def test_extension_does_not_count(self):
        counter = counter_for(((.2, .2), (.6, .6)))
        see(counter, 1, (80, 70), 1)
        see(counter, 1, (80, 90), 2)
        self.assertTrue(counter.event_dataframe().empty)

    def test_actual_intersection_not_current_x(self):
        counter = counter_for(((.3, .5), (.7, .5)))
        see(counter, 1, (10, 30), 1)
        see(counter, 1, (90, 70), 2)
        self.assertEqual(len(counter.events), 1)  # 交点 (50, 50) 在线段内

    def test_endpoint_counts(self):
        state = LineCrossingState()
        self.assertIsNone(state.observe((10, 50), (80, 50), (10, 30)))
        self.assertEqual(state.observe((10, 50), (80, 50), (10, 70))[1], "正向")

    def test_touch_then_return_and_then_cross(self):
        counter = counter_for(((.2, .5), (.8, .5)))
        for i, y in enumerate([30, 50, 50, 30], 1):
            see(counter, 1, (40, y), i)
        self.assertFalse(counter.events)
        for i, y in enumerate([50, 50, 70], 5):
            see(counter, 1, (40, y), i)
        self.assertEqual(len(counter.events), 1)
        self.assertEqual(counter.events[0]["frame"], 7)

    def test_initial_point_on_line_does_not_count(self):
        counter = counter_for(((.2, .5), (.8, .5)))
        see(counter, 1, (40, 50), 1)
        see(counter, 1, (40, 70), 2)
        self.assertFalse(counter.events)

    def test_touch_extension_only(self):
        counter = counter_for(((.2, .5), (.8, .5)))
        for i, y in enumerate([30, 50, 70], 1):
            see(counter, 1, (95, y), i)
        self.assertFalse(counter.events)

    def test_along_line_then_cross(self):
        counter = counter_for(((.2, .5), (.8, .5)))
        for i, p in enumerate([(10, 30), (10, 50), (90, 50), (90, 70)], 1):
            see(counter, 1, p, i)
        self.assertEqual(len(counter.events), 1)

    def test_dedup_across_lines_and_vote_after_crossing(self):
        counter = counter_for(((.2, .6), (.8, .6)), ((.2, .4), (.8, .4)))
        see(counter, 9, (45, 20), 1, "truck", .9)
        see(counter, 9, (45, 80), 2, "bus", .5)
        see(counter, 9, (45, 20), 3, "truck", .9)
        df = counter.event_dataframe()
        self.assertEqual(len(df), 1)
        self.assertEqual(df.iloc[0]["road_segment"], "计数线2")
        self.assertEqual(df.iloc[0]["crossing_class"], "bus")
        self.assertEqual(df.iloc[0]["class_name"], "truck")
        self.assertEqual(df.iloc[0]["observation_count"], 3)

    def test_invalid_lines(self):
        for lines in [(), (((.3, .4), (.3, .4)),), (((-.1, .4), (.3, .4)),)]:
            with self.assertRaises(ValueError):
                counter_for(*lines)

    def test_pixel_endpoints_and_collapsed(self):
        config = CountingConfig(line_mode="custom", custom_lines=(((.2, .3), (1, 1)),))
        self.assertEqual(config.pixel_lines(200, 100), [("计数线1", (40, 30), (199, 99))])
        config = CountingConfig(line_mode="custom", custom_lines=(((.201, .301), (.202, .302)),))
        with self.assertRaises(ValueError):
            config.pixel_lines(100, 100)


if __name__ == "__main__":
    unittest.main()
