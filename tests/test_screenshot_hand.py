"""OCR, layout, and upload regressions for calculator screenshots."""
from collections import Counter
from pathlib import Path
import unittest
from unittest.mock import Mock

from PIL import Image

from onnx_detector import DetectionResult
from screenshot_hand import parse_layout
from web_app import analyze


def box(x, y, text, confidence=.99):
    return ([[x, y], [x+20, y], [x+20, y+10], [x, y+10]], text, confidence)


class ScreenshotTests(unittest.TestCase):
    def test_upload_reconciles_cropped_rack_and_wrapped_breakdown(self):
        # Recreated layout: the rack omits one 2m and a diagram cell clips its 6m.
        path = Path(__file__).parent / 'fixtures' / 'cropped-hand-diagram.png'
        with Image.open(path) as im:
            detector = Mock(names={})
            detector.detect.return_value = DetectionResult(im.copy(), {}, [])
        hand = analyze(detector, path.read_bytes(), .4)['printed_hand']
        self.assertFalse(hand['review'])
        self.assertEqual(Counter(hand['tiles']), Counter(
            '1m 2m 2m 2m 3m 4m 4m 5m 5m 6m 6m 3p 4p 5p 5s 6s 7s'.split()))

    def test_fourteen_dots_repeated_at_two_scales(self):
        from screenshot_hand import read_screenshot
        with Image.open(Path(__file__).parent / 'fixtures' / 'fourteen-dots-diagram.png') as image:
            reading = read_screenshot(image)
        self.assertEqual(reading['tiles'], '1p 1p 2p 2p 2p 3p 4p 5p 4p 5p 6p 9p 9p 9p'.split())
        self.assertFalse(reading['review'])

    def test_four_meld_printed_diagram_with_an_honor_pair(self):
        groups = ['1m2m3m', '2s3s4s', '3p4p5p', '1z1z1z', '2z2z']
        headings = ['sequence'] * 3 + ['pung', 'eye']
        boxes = [box(i*90, 20, label) for i, label in enumerate(headings)]
        boxes += [box(i*90, 34, group) for i, group in enumerate(groups)]
        self.assertFalse(parse_layout(boxes)['review'])

    def test_interleaved_duplicates_keep_rack_order(self):
        rack = '2m 1m 3m 2m 1m 3m 1p 2p 3p 1s 2s 3s 7z 7z'
        groups = ['1m2m3m', '1m2m3m', '1p2p3p', '1s2s3s', '7z7z']
        boxes = [box(0, 5, rack)]
        for i, group in enumerate(groups):
            boxes += [box(i*90, 40, 'eye' if i == 4 else 'sequence'), box(i*90, 54, group)]
        self.assertEqual(parse_layout(boxes)['tiles'], rack.split())

    def test_headline_alone_cannot_establish_a_win(self):
        self.assertIsNone(parse_layout([box(10, 5, 'This is a winning hand!')]))

    def test_single_printed_row_preserves_multiplicity_and_case(self):
        hand = parse_layout([box(10, 10, '1m 1m 3p'), box(60, 10, '4s 4S', .6)])
        self.assertEqual(hand['tiles'], ['1m', '1m', '3p', '4s', '4S'])
        self.assertTrue(hand['review'])

    def test_conflicting_or_partial_diagrams_require_review(self):
        headings = ['sequence'] * 5 + ['eye']
        cells = ['1m2m3m', '2s3s4s', '3p4p5p', '6p7p8p', '7s8s9s', '2m2m']
        diagram = [box(90*i, 40, h) for i, h in enumerate(headings)]
        diagram += [box(90*i, 54, codes) for i, codes in enumerate(cells)]
        self.assertFalse(parse_layout(diagram)['review'])
        self.assertTrue(parse_layout([box(0, 5, '9m')] + diagram)['review'])
        self.assertTrue(parse_layout(diagram[:-1])['review'])

    def test_rack_mark_counts_do_not_depend_on_winning_shape(self):
        from PIL import ImageDraw
        from screenshot_hand import rack_mark_readings
        image = Image.new('RGB', (17*100, 150), 'ivory')
        draw = ImageDraw.Draw(image)
        detections = [{'tile': '1m', 'xyxy': (100*i, 0, 100*(i+1), 150)} for i in range(17)]
        detections[0]['tile'] = '6p'
        detections[1]['tile'] = '3s'
        for x, y in [(10, 15), (38, 15), (66, 15), (10, 65), (38, 65), (66, 65), (38, 100)]:
            draw.ellipse((x, y, x+21, y+21), fill='navy')
        for x, y in [(110, 16), (160, 16), (135, 50), (110, 85), (160, 85)]:
            draw.rounded_rectangle((x, y, x+12, y+45), 4, fill='green')
        self.assertEqual(rack_mark_readings(image, detections), {0: '7p', 1: '5s'})
