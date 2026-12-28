"""ROI 边界、裁剪与坐标转换测试，不需要模型。"""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from roi_geometry import make_pixel_roi, offset_boxes
from traffic_pipeline import CountingConfig


class ROIGeometryTests(unittest.TestCase):
    def test_disabled_is_full_frame(self):
        self.assertIsNone(CountingConfig().pixel_roi(1280, 720))

    def test_percent_to_pixels_urban(self):
        config = CountingConfig(
            roi_enabled=True, roi_x_range=(.15, .75), roi_y_range=(.30, .96),
            line_mode="custom", custom_lines=(
                ((.36,.43),(.39,.56)), ((.40,.60),(.45,.84)),
            ),
        )
        config.validate()
        roi = config.pixel_roi(1280, 720)
        self.assertEqual(roi.xyxy, [192, 216, 960, 691])
        self.assertEqual((roi.width, roi.height), (768, 475))
        for _, a, b in config.pixel_lines(1280, 720):
            self.assertTrue(roi.contains(a))
            self.assertTrue(roi.contains(b))

    def test_invalid_ranges(self):
        for bounds in ((.5,.5), (.6,.1), (-.1,.5), (.5,1.1), (0,float("nan")), (.1,)):
            with self.subTest(bounds=bounds):
                with self.assertRaises(ValueError):
                    CountingConfig(roi_enabled=True, roi_x_range=bounds).validate()

    def test_small_and_missing_lines_rejected(self):
        with self.assertRaisesRegex(ValueError, "32"):
            make_pixel_roi(100, 100, (.01,.10), (0,1), [])
        with self.assertRaisesRegex(ValueError, "完整计数线"):
            CountingConfig(roi_enabled=True, roi_x_range=(.1,.8)).pixel_roi(1280,720)
        with self.assertRaisesRegex(ValueError, "完整计数线"):
            CountingConfig(roi_enabled=True, line_mode="custom",
                           custom_lines=(((.2,.1),(.7,.8)),)).pixel_roi(1280,720)

    def test_exclusive_edge_and_crop_copy(self):
        roi = make_pixel_roi(100, 80, (.1,.8), (.1,.9), [])
        self.assertTrue(roi.contains((79,71)))
        self.assertFalse(roi.contains((80,71)))
        self.assertFalse(roi.contains((79,72)))
        frame = np.zeros((80,100,3), dtype=np.uint8)
        frame[8,10] = [4,5,6]
        crop = roi.crop(frame)
        self.assertEqual(crop.shape, (64,70,3))
        self.assertEqual(crop[0,0].tolist(), [4,5,6])
        crop[0,0] = 0
        self.assertEqual(frame[8,10].tolist(), [4,5,6])

    def test_offsets_preserve_ids_and_fractional_coordinates(self):
        boxes = [(7,"car",.8,(1.5,2.25,11.75,12.5)),
                 (None,"truck",.2,(0.,0.,5.,5.))]
        self.assertEqual(offset_boxes(boxes,(20,10)), [
            (7,"car",.8,(21.5,12.25,31.75,22.5)),
            (None,"truck",.2,(20.,10.,25.,15.)),
        ])
        self.assertEqual(offset_boxes(boxes), boxes)
        self.assertEqual(boxes[0][3], (1.5,2.25,11.75,12.5))
        self.assertEqual(offset_boxes([], (20,10)), [])


if __name__ == "__main__":
    unittest.main()
