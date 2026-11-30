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
    joined = Counter(rack) | Counter(t for _, group in groups for t in group)
    inventory = Counter({t: n for t, n in joined.items() if t[1] in 'mps'})
    complete = (len(groups) == 6 and sum(kind == 'pair' for kind, _ in groups) == 1
                and all(n <= 4 for n in inventory.values()) and _fits_groups(inventory, groups))
    uncertain = any(w[4] < MIN_SCORE for row in rack_rows for w in row) or any(
        w[4] < MIN_SCORE for w in cell_words)
    return {'layout': 'diagram', 'tiles': list(joined.elements()), 'review': uncertain or not complete,
            'source': 'Printed hand and set diagram'}


@lru_cache(maxsize=1)
def _reader():
    from rapidocr_onnxruntime import RapidOCR
    return RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)


def read_screenshot(image):
    """Read notation locally. Ordinary photos continue through the object detector."""
    if min(image.size) < 60 or all(lo == hi for lo, hi in image.getextrema()):
        return None
    scale = min(2, 1500 / max(image.size))
    resized = image.resize(tuple(max(1, round(n * scale)) for n in image.size), Image.Resampling.BICUBIC)
    boxes, _ = _reader()(resized, use_cls=False)
    result = parse_layout(boxes or [])
    if result and result['layout'] == 'diagram' and result['review']:
        # Small antialiased characters can merge at one scale. Accept a second
        # reading only when its full diagram verifies and covers the first read.
        retry = image.resize(resized.size, Image.Resampling.LANCZOS)
        boxes, _ = _reader()(retry, use_cls=False)
        other = parse_layout(boxes or [])
        if (other and other['layout'] == 'diagram' and not other['review']
                and not (Counter(result['tiles']) - Counter(other['tiles']))):
            return other
    return result
