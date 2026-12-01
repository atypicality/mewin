"""Run the AR-Mahjong detector without importing PyTorch or OpenCV."""
import ast
from dataclasses import dataclass


# The pinned AR-Mahjong checkpoint has 42 classes. Some copies retain
# Ultralytics' numeric metadata, so keep the published class order as a
# compatibility fallback for that exact checkpoint shape.
AR_MAHJONG_NAMES = (
    '1B', '1C', '1D', '1F', '1S', '2B', '2C', '2D', '2F', '2S',
    '3B', '3C', '3D', '3F', '3S', '4B', '4C', '4D', '4F', '4S',
    '5B', '5C', '5D', '6B', '6C', '6D', '7B', '7C', '7D', '8B',
    '8C', '8D', '9B', '9C', '9D', 'EW', 'GD', 'NW', 'RD', 'SW',
    'WD', 'WW'
)


@dataclass
class DetectionResult:
    image: object
    names: dict
    detections: list

    def annotated(self):
        from PIL import ImageDraw, ImageFont
        image = self.image.copy()
        draw = ImageDraw.Draw(image)
        font = ImageFont.load_default(size=16)
        for item in self.detections:
            box = item['xyxy']
            score = f"{item['confidence']:.1%}"
            label = f"{item.get('name', self.names[item['class_id']])} {score}"
            draw.rectangle(box, outline='blue', width=3)
            x, y = box[:2]
            y = max(0, y - 22)
            draw.rectangle(draw.textbbox((x, y), label, font=font), fill='blue')
            draw.text((x, y), label, fill='white', font=font)
        return image

    def save(self, filename):
        self.annotated().save(filename)

    def show(self):
        self.annotated().show()


def nms(boxes, scores, threshold=0.7):
    """Keep the highest-scoring boxes and suppress overlapping duplicates."""
    import numpy as np
    order = np.argsort(-scores)
    keep = []
    areas = np.prod(np.maximum(0, boxes[:, 2:] - boxes[:, :2]), axis=1)
    while len(order):
        current = order[0]
        keep.append(int(current))
        rest = order[1:]
        intersection = np.prod(np.maximum(
            0, np.minimum(boxes[current, 2:], boxes[rest, 2:])
            - np.maximum(boxes[current, :2], boxes[rest, :2])), axis=1)
        union = areas[current] + areas[rest] - intersection
        overlap = intersection / np.maximum(union, 1e-9)
        order = rest[overlap <= threshold]
    return keep


def _overlap(a, b):
    """Match detections in original image coordinates, including a partially boxed face."""
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = w * h
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return intersection / max(area_a + area_b - intersection, 1e-9)


def fuse_views(views, threshold):
    """Give each scale one vote per location and keep the winning label's strongest box."""
    from collections import Counter
    groups = []
    for view_id, detections in enumerate(views):
        for item in sorted(detections, key=lambda d: -d['confidence']):
            matches = [(_overlap(item['xyxy'], group[0][1]['xyxy']), i)
                       for i, group in enumerate(groups) if group[-1][0] != view_id]
            overlap, i = max(matches, default=(0, 0))
            if overlap >= .32:
                groups[i].append((view_id, item))
            else:
                groups.append([(view_id, item)])
    selected = []
    for group in groups:
        votes = Counter()
        for _, item in group:
            votes[item['class_id']] += item['confidence']
        winner = max(votes, key=votes.get)
        best = max((d for _, d in group if d['class_id'] == winner), key=lambda d: d['confidence'])
        # Extra scales sometimes box a single motif on a large tile. Require
        # corroboration for new boxes unless the detector is especially confident.
        if best['confidence'] >= threshold and (len(group) > 1 or group[0][0] == 0 or best['confidence'] >= .85):
            selected.append(best)
    if not selected:
        return []
    import numpy as np
    keep = nms(np.array([d['xyxy'] for d in selected]), np.array([d['confidence'] for d in selected]), .45)
    return [selected[i] for i in keep]


class OnnxDetector:
    task = 'detect'

    def __init__(self, weights):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(weights), sess_options=options,
                                            providers=['CPUExecutionProvider'])
        self.input = self.session.get_inputs()[0]
        if self.input.shape != [1, 3, 640, 640]:
            raise ValueError('This ONNX detector requires a fixed 1×3×640×640 RGB input.')
        labels = ast.literal_eval(self.session.get_modelmeta().custom_metadata_map['names'])
        if (len(labels) == len(AR_MAHJONG_NAMES)
                and all(str(index) == label for index, label in labels.items())):
            labels = dict(enumerate(AR_MAHJONG_NAMES))
        self.names = {int(index): label for index, label in labels.items()}

    def detect(self, source, class_ids, conf, imgsz, device):
        from PIL import Image, ImageOps
        if imgsz != 640:
            raise ValueError('The AR-Mahjong ONNX model requires --imgsz 640.')
        if device != 'cpu':
            raise ValueError('The direct ONNX detector uses CPU; use --device cpu.')
        with Image.open(source) as opened:
            original = ImageOps.exif_transpose(opened).convert('RGB')
        if set(class_ids) == set(self.names):
            # Full-frame views retain detail in racks. More padding helps a
            # single close-up look like the tile sizes seen during training.
            views = [self._view(original, class_ids, max(conf * .65, .01), padding)
                     for padding in (.4, .8, .15, 0)]
            detections = fuse_views(views, conf)
            if 3 <= len(detections) <= 64:
                detections = [self._refine_face(original, d, class_ids, conf) for d in detections]
        else:
            detections = self._view(original, class_ids, conf, .4)
        return DetectionResult(original, self.names, detections)

    def _refine_face(self, image, detection, class_ids, threshold):
        """Reread small tile faces at close range while preserving the original locations."""
        from math import floor, ceil
        x1, y1, x2, y2 = detection['xyxy']
        w, h = x2-x1, y2-y1
        if max(w, h) > .35 * max(image.size) or min(w, h) < 8:
            return detection
        left, top = max(0, floor(x1-.12*w)), max(0, floor(y1-.12*h))
        right, bottom = min(image.width, ceil(x2+.12*w)), min(image.height, ceil(y2+.12*h))
        crop = image.crop((left, top, right, bottom))
        target = [x1-left, y1-top, x2-left, y2-top]
        votes = []
        for padding in (.4, .8):
            closeups = self._view(crop, class_ids, threshold, padding)
            aligned = [d for d in closeups if _overlap(target, d['xyxy']) >= .5]
            if not aligned:
                return detection
            votes.append(max(aligned, key=lambda d: d['confidence']))
        best = max(votes, key=lambda d: d['confidence'])
        if votes[0]['class_id'] == votes[1]['class_id'] and min(d['confidence'] for d in votes) >= .65:
            return {**detection, 'class_id': best['class_id'], 'confidence': best['confidence']}
        return detection

    def _view(self, original, class_ids, conf, padding):
        import numpy as np
        from PIL import Image, ImageOps
        width, height = original.size
        border = round(max(width, height) * padding)
        padded = ImageOps.expand(original, border=border, fill='white')
        scale = min(640 / padded.width, 640 / padded.height)
        resized = padded.resize((max(1, round(padded.width * scale)), max(1, round(padded.height * scale))),
                                Image.Resampling.BILINEAR)
        left = round((640 - resized.width) / 2 - 0.1)
        top = round((640 - resized.height) / 2 - 0.1)
        canvas = Image.new('RGB', (640, 640), (114, 114, 114))
        canvas.paste(resized, (left, top))
        tensor = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
        output = self.session.run(None, {self.input.name: np.ascontiguousarray(tensor)})[0]
        if output.ndim != 3 or output.shape[1] != 4 + len(self.names):
            raise ValueError('Unexpected ONNX output; expected YOLOv8 box and class scores.')
        predictions = output[0].T
        classes = predictions[:, 4:].argmax(axis=1)
        scores = predictions[:, 4:].max(axis=1)
        mask = (scores >= conf) & np.isin(classes, class_ids)
        predictions, classes, scores = predictions[mask], classes[mask], scores[mask]
        boxes = np.concatenate((predictions[:, :2] - predictions[:, 2:4] / 2,
                                predictions[:, :2] + predictions[:, 2:4] / 2), axis=1)
        keep = nms(boxes, scores)
        detections = []
        for index in keep:
            box = (boxes[index] - [left, top, left, top]) / scale - border
            box[[0, 2]] = np.clip(box[[0, 2]], 0, width)
            box[[1, 3]] = np.clip(box[[1, 3]], 0, height)
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            detections.append({'class_id': int(classes[index]),
                               'confidence': round(float(scores[index]), 4),
                               'xyxy': [round(float(value), 2) for value in box]})
        return detections
