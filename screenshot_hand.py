"""Read printed Mahjong hand labels without counting a second drawing of the same tiles."""
from collections import Counter
from functools import lru_cache
import re
from statistics import median

from PIL import Image

CODE = re.compile(r'(?:[1-9][mps]|[1-7]z|[1-4][FS])')
HEADINGS = {
    'sequence': 'run', 'chow': 'run', 'triplet': 'pung', 'pung': 'pung',
    'pong': 'pung', 'pon': 'pung', 'eye': 'pair', 'eyes': 'pair', 'pair': 'pair',
    'kong': 'kong', 'quad': 'kong',
}
MIN_SCORE = 0.7


def _row_labels(words):
    """Group text boxes by their vertical centers, then read each line left to right."""
    rows = []
    for word in sorted(words, key=lambda w: w[1]):
        if not rows or word[1] - median(w[1] for w in rows[-1]) > word[2] * .65:
            rows.append([])
        rows[-1].append(word)
    return [sorted(row, key=lambda w: w[0]) for row in rows]


def _codes(row):
    return [t for _, _, _, text, _ in row for t in CODE.findall(text)]


def _fits_groups(inventory, groups):
    """Check that all printed cells can partition exactly the observed suited tiles."""
    if not groups:
        return not +inventory
    kind, seen = groups[0]
    if not seen:
        return False
    if kind == 'run':
        if seen[0][1] not in 'mps':
            return False
        choices = [[f'{n+i}{seen[0][1]}' for i in range(3)] for n in range(1, 8)]
    else:
        choices = [[seen[0]] * {'pung': 3, 'pair': 2, 'kong': 4}[kind]]
    for choice in choices:
        counts = Counter(choice)
        if Counter(seen) - counts or counts - inventory:
            continue
        if _fits_groups(inventory - counts, groups[1:]):
            return True
    return False


def parse_layout(boxes):
    """Return a single inventory, a reviewable draft, or None for an unlabeled photo."""
    words = []
    headings = []
    for box, raw, confidence in boxes:
        x = min(p[0] for p in box)
        top, bottom = min(p[1] for p in box), max(p[1] for p in box)
        # Tiny printed labels sometimes acquire a dot between the rank and suit.
        raw = re.sub(r'(?<=[1-9])[. ](?=[mps])', '', raw.strip())
        # RapidOCR 1.2.x commonly reads the small leading 1 as i and a
        # lowercase s as 3 in the supplied printed hand diagrams.
        raw = re.sub(r'^[iIl](?=[mps])', '1', raw)
        raw = re.sub(r'^([1-9])3$', r'\1s', raw)
        label = raw.lower().rstrip(':')
        word = (x, (top + bottom) / 2, max(1, bottom - top), raw, confidence)
        if label in HEADINGS and confidence >= MIN_SCORE:
            headings.append((*word[:3], HEADINGS[label], confidence))
        elif re.fullmatch(f'(?:{CODE.pattern}\\s*)+', raw.strip()):
            words.append(word)

    if not headings:
        rows = _row_labels(words)
        if len(rows) != 1 or len(_codes(rows[0])) < 5:
            return None
        return {'layout': 'row', 'tiles': _codes(rows[0]), 'review': any(w[4] < MIN_SCORE for w in rows[0]),
                'source': 'Printed tile labels'}

    if len(headings) < 2 or not words:
        return None
    first_header = min(w[1] for w in headings)
    rack_rows = _row_labels([w for w in words if w[1] < first_header])
    rack = [t for row in rack_rows for t in _codes(row)]
    groups = []
    cell_words = []
    for row in _row_labels(headings):
        for i, (x, y, height, kind, _) in enumerate(row):
            # Cells extend rightward up to the next heading. Read the first line
            # below each heading, leaving later rows and tile artwork separate.
            right = row[i+1][0] if i+1 < len(row) else float('inf')
            labels = [w for w in words if x-height*.4 <= w[0] < right-height*.4
                      and y < w[1] <= y + 2.1*height]
            lines = _row_labels(labels)
            line = lines[0] if lines else []
            groups.append((kind, _codes(line)))
            cell_words.extend(line)

    # Both views show the same inventory. Take maximum multiplicity per code.
    # Even the tile at a cropped edge must be legible somewhere in the image.
    breakdown = [tile for _, group in groups for tile in group]
    joined = Counter(rack) | Counter(breakdown)
    # Preserve repeated labels in their actual rack positions. A cropped rack
    # has no visible position for missing copies, so append them in diagram order.
    ordered = rack.copy()
    missing = joined - Counter(rack)
    for tile in breakdown:
        if missing[tile]:
            ordered.append(tile)
            missing[tile] -= 1
    inventory = Counter({t: n for t, n in joined.items() if t[1] in ('mpsz' if len(groups) == 5 else 'mps')})
    complete = (len(groups) in (5, 6) and sum(kind == 'pair' for kind, _ in groups) == 1
                and all(n <= 4 for n in inventory.values()) and _fits_groups(inventory, groups))
    # RapidOCR 1.2.x scores printed diagram text lower than the previous
    # package, so use a diagram-specific floor while retaining the stricter
    # threshold for a standalone printed row.
    uncertain = any(w[4] < 0.5 for row in rack_rows for w in row) or any(
        w[4] < 0.5 for w in cell_words)
    return {'layout': 'diagram', 'tiles': ordered, 'review': uncertain or not complete,
            'source': 'Printed hand and set diagram'}


def _dot_diagram(image):
    """Read a flat-color circle-suit diagram with a rack and enlarged copies below."""
    import cv2
    import numpy as np

    # Photos have many tones. Only attempt this path on flat illustrations.
    palette = image.resize((96, 96), Image.Resampling.NEAREST).getcolors(96 * 96)
    common = sorted(palette, reverse=True)
    if common[0][0] < 96 * 96 * .15:
        return None
    rgb = np.asarray(image)
    for frequency, color in common[:5]:
        if frequency < 96 * 96 * .06:
            break
        mask = cv2.inRange(rgb, tuple(max(0, c-8) for c in color), tuple(min(255, c+8) for c in color))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        faces = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if w >= 16 and .5 < w/h < .95 and cv2.contourArea(contour) > .85*w*h:
                faces.append((x, y, w, h))
        if len(faces) != 28:
            continue
        faces.sort(key=lambda b: b[1])
        rack, enlarged = faces[:14], faces[14:]
        if (max(y for _, y, _, _ in rack) - rack[0][1] > rack[0][3]*.35
                or min(b[2] for b in enlarged) < 1.35*max(b[2] for b in rack)
                or min(b[1] for b in enlarged) < max(y+h for _, y, _, h in rack)):
            continue

        def face_details(box):
            x, y, w, h = box
            crop = rgb[y:y+h, x:x+w]
            # Remove the rank in the corner and borders before counting pips.
            center = crop[round(.15*h):round(.96*h), round(.035*w):round(.965*w)]
            center = cv2.resize(center, (96, 112), interpolation=cv2.INTER_AREA)
            ink = (np.max(np.abs(center.astype('int16') - color), axis=2) > 70).astype('uint8')
            contours, _ = cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            circles = 0
            for c in contours:
                area = cv2.contourArea(c)
                if area < 45:
                    continue
                _, _, cw, ch = cv2.boundingRect(c)
                perimeter = cv2.arcLength(c, True)
                if not (.72 < cw/ch < 1.4 and 4*np.pi*area/perimeter**2 > .64):
                    return center, None
                circles += 1
            return center, f'{circles}p' if 1 <= circles <= 9 else None

        templates = [face_details(face) for face in enlarged]
        if any(tile is None for _, tile in templates):
            continue
        tiles = []
        for face in sorted(rack):
            small, _ = face_details(face)
            matches = [(float(cv2.matchTemplate(small, large, cv2.TM_CCOEFF_NORMED)[0, 0]), tile)
                       for large, tile in templates]
            best, tile = max(matches)
            if best < .78 or any(score > best-.05 and other != tile for score, other in matches):
                break
            tiles.append(tile)
        if len(tiles) == 14 and Counter(tiles) == Counter(t for _, t in templates):
            return {'layout': 'diagram', 'tiles': tiles, 'review': False,
                    'source': 'Circle-suit rack and matching enlarged tiles'}
    return None


@lru_cache(maxsize=1)
def _reader():
    from rapidocr_onnxruntime import RapidOCR
    return RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)


def _read_ocr(image):
    """Return OCR boxes in the numeric confidence format used by parse_layout."""
    import numpy as np
    boxes, _ = _reader()(np.asarray(image), use_cls=False)
    return [(box, text, float(confidence)) for box, text, confidence in boxes or []]


def read_screenshot(image):
    """Read notation locally. Ordinary photos continue through the object detector."""
    if min(image.size) < 60 or all(lo == hi for lo, hi in image.getextrema()):
        return None
    diagram = _dot_diagram(image)
    if diagram:
        return diagram
    # Small printed labels benefit from more enlargement with RapidOCR 1.2.x.
    scale = min(2.5, 1800 / max(image.size))
    resized = image.resize(tuple(max(1, round(n * scale)) for n in image.size), Image.Resampling.BICUBIC)
    # RapidOCR 1.2.x accepts an ndarray and returns confidence as text.
    boxes = _read_ocr(resized)
    result = parse_layout(boxes or [])
    if result and result['layout'] == 'diagram' and result['review']:
        # Small antialiased characters can merge at one scale. Accept a second
        # reading only when its full diagram verifies and covers the first read.
        retry = image.resize(resized.size, Image.Resampling.LANCZOS)
        boxes = _read_ocr(retry)
        other = parse_layout(boxes or [])
        if (other and other['layout'] == 'diagram' and not other['review']
                and not (Counter(result['tiles']) - Counter(other['tiles']))):
            return other
    return result


def rack_mark_readings(image, detections):
    """Cross-check ranks on upright, pale-faced racks using repeated colored marks."""
    import cv2
    import numpy as np

    if len(detections) < 14:
        return {}
    boxes = np.array([item['xyxy'] for item in detections])
    heights = boxes[:, 3] - boxes[:, 1]
    if np.ptp((boxes[:, 3] + boxes[:, 1]) / 2) > .45 * np.median(heights):
        return {}
    corrected = {}
    for index, item in enumerate(detections):
        tile = item['tile']
        if tile[1:] not in ('p', 's'):
            continue
        crop = image.crop(tuple(round(n) for n in item['xyxy']))
        w, h = crop.size
        if w < 28 or not .45 < w/h < 1.05:
            continue
        hsv = cv2.cvtColor(np.array(crop), cv2.COLOR_RGB2HSV)
        if np.mean((hsv[:, :, 1] < 65) & (hsv[:, :, 2] > 150)) < .52:
            continue
        readings = []
        for saturation in (70, 105):
            mask = ((hsv[:, :, 1] > saturation) & (hsv[:, :, 2] > 35)).astype('uint8')
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            marks = [c for c in contours if cv2.contourArea(c) > .005*w*h]
            if not 2 <= len(marks) <= 9:
                break
            areas = [cv2.contourArea(c) for c in marks]
            if min(areas) < .58*max(areas):
                break
            dots = bamboo = True
            for c, area in zip(marks, areas):
                x, y, cw, ch = cv2.boundingRect(c)
                if min(x, y, w-x-cw, h-y-ch) < 2:
                    dots = bamboo = False
                    break
                dots &= .79 < cw/ch < 1.25 and 4*np.pi*area/cv2.arcLength(c, True)**2 > .70
                bamboo &= .15 < cw/ch < .52 and ch > .15*h
            if not (dots or bamboo):
                break
            readings.append(str(len(marks)) + ('p' if dots else 's'))
        if len(readings) == 2 and readings[0] == readings[1] and readings[0] != tile:
            corrected[index] = readings[0]
    return corrected
