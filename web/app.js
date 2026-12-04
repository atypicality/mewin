const $ = id => document.getElementById(id);
let selectedFile, originalUrl, jsonUrl, result, busy = false;
const names = ['Red 5', '1', '2', '3', '4', '5', '6', '7', '8', '9'];
const tileLabel = tile => {
  const code = tile.tile;
  if (/^[0-9][mps]$/.test(code)) {
    const suit = { m: code[0] === '1' ? 'character' : 'characters', p: code[0] === '1' ? 'dot' : 'dots', s: 'bamboo' }[code[1]];
    return `${names[Number(code[0])]} ${suit}`;
  }
  return tile.name || code;
};
const hasModelConfidence = tile => typeof tile.confidence === 'number' && Number.isFinite(tile.confidence)
  && tile.confidence >= 0 && tile.confidence <= 1;
const confidenceLabel = tile => hasModelConfidence(tile) ? `${(tile.confidence * 100).toFixed(1)}% model confidence`
  : 'Model confidence unavailable';
const setStatus = (text, error = false) => { $('status').textContent = text; $('status').classList.toggle('error', error); };
function showImage(annotated) {
  $('preview-image').src = annotated ? result.annotated_image : originalUrl;
  $('preview-image').alt = annotated ? 'Mahjong image with detected tiles marked' : 'Uploaded Mahjong image';
  $('original-tab').setAttribute('aria-pressed', String(!annotated));
  $('annotated-tab').setAttribute('aria-pressed', String(annotated));
}
async function selectFile(file) {
  if (busy || !file) return;
  const knownType = ['image/jpeg', 'image/png', 'image/webp', 'image/heif', 'image/heic', 'image/heif-sequence', 'image/heic-sequence'].includes(file.type);
  if ((!knownType && !/\.(jpe?g|png|webp|heif|heic)$/i.test(file.name)) || file.size > 50 * 1024 * 1024) {
    setStatus('Choose a JPG, PNG, WebP, HEIF, or HEIC image up to 50 MB.', true); return;
  }
  activeSubmission = null;
  resetChat();
  $('hand-rules').value = 'auto';
  handJin = '';
  resetJinPhoto();
  $('fourteen-joker').value = '';
  $('fourteen-three').checked = false;
  $('hand-groups').value = '';
  $('hand-repeats').value = '0';
  $('hand-inventory').checked = false;
  busy = true; selectedFile = null; result = null; originalUrl = null;
  $('file').disabled = true; $('analyze').disabled = true;
  $('hand-panel').hidden = true;
  $('results').hidden = true; $('annotated-tab').disabled = true;
  $('preview-image').hidden = true; $('empty').hidden = false;
  $('empty').querySelector('h3').textContent = 'Preparing photo…';
  $('empty').querySelector('p').textContent = 'Converting and resizing on this computer.';
  $('filename').textContent = `${file.name} · ${(file.size / 1024 / 1024).toFixed(2)} MB`;
  if (jsonUrl) URL.revokeObjectURL(jsonUrl);
  setStatus('Preparing your photo…');
  try {
    const response = await fetch('/api/prepare', { method: 'POST', body: file });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'Could not prepare this photo.');
    originalUrl = data.original_image; selectedFile = file;
    $('upload-controls').open = false;
    $('empty').hidden = true; $('preview-image').hidden = false;
    showImage(false);
  } catch (error) {
    $('empty').querySelector('h3').textContent = 'Could not open photo';
    $('empty').querySelector('p').textContent = 'Choose another file to try again.';
    setStatus(error.message || 'Could not connect to the app.', true);
  } finally { busy = false; $('file').disabled = false; }
  if (selectedFile) await analyzePhoto();
}
$('file').addEventListener('change', event => selectFile(event.target.files[0]));
for (const type of ['dragenter', 'dragover']) $('dropzone').addEventListener(type, event => { event.preventDefault(); $('dropzone').classList.add('dragging'); });
for (const type of ['dragleave', 'drop']) $('dropzone').addEventListener(type, event => { event.preventDefault(); $('dropzone').classList.remove('dragging'); });
$('dropzone').addEventListener('drop', event => selectFile(event.dataTransfer.files[0]));
window.addEventListener('paste', event => {
  const clipboard = event.clipboardData;
  if (busy || !clipboard) return;
  const file = Array.from(clipboard.files || []).find(file => file.type.startsWith('image/'))
    || Array.from(clipboard.items || []).find(item => item.kind === 'file' && item.type.startsWith('image/'))?.getAsFile();
  if (!file) return;
  event.preventDefault();
  return selectFile(file);
});
window.addEventListener('dragover', event => event.preventDefault());
window.addEventListener('drop', event => event.preventDefault());
$('model').addEventListener('change', () => {
  cancelPendingJinPhoto();
  const clip = $('model').value === 'clip';
  $('detector-controls').hidden = clip;
  $('model-help').textContent = clip
    ? 'Ranks 42 tile labels for the whole photo. Use one tile per image. No detector or reference corrections.'
    : 'Finds tile locations and predicts each tile.';
  $('hand-panel').hidden = true;
  $('results').hidden = true; $('annotated-tab').disabled = true;
  result = null;
  if (originalUrl) showImage(false);
  setStatus(selectedFile ? 'Model changed. Identify again to compare.' : 'Choose an image to get started.');
});
$('confidence').addEventListener('input', () => {
  $('confidence-value').textContent = `${$('confidence').value}%`;
  if (result) setStatus('Threshold changed. Detect again to update the results.');
});
$('original-tab').onclick = () => { if (originalUrl) showImage(false); };
$('annotated-tab').onclick = () => { if (result) showImage(true); };
// Follow the centers of neighboring tiles so a tilted rack stays one row.
function photoOrder(detections) {
  const boxes = detections.map(item => {
    const [left, top, right, bottom] = item.xyxy;
    return {item, x: (left + right) / 2, y: (top + bottom) / 2, height: bottom - top};
  }).sort((a, b) => a.x - b.x || a.y - b.y);
  const rows = [];
  for (const box of boxes) {
    let nearest;
    let distance = Infinity;
    for (const row of rows) {
      const last = row[row.length - 1];
      const gap = Math.abs(box.y - last.y);
      if (gap <= .5 * Math.min(last.height, box.height) && gap < distance) {
        nearest = row;
        distance = gap;
      }
    }
    if (nearest) nearest.push(box);
    else rows.push([box]);
  }
  return rows.sort((a, b) => a[0].y - b[0].y).flatMap(row => row.map(box => box.item));
}

async function analyzePhoto() {
  if (!selectedFile || busy) return;
  cancelPendingJinPhoto();
  busy = true;
  for (const id of ['file', 'confidence', 'analyze', 'model']) $(id).disabled = true;
  $('analyze').textContent = 'Detecting…'; setStatus($('model').value === 'clip' ? 'Running CLIP… The first run also loads the model.' : 'Looking for tiles in your image…');
  $('hand-panel').hidden = true;
  $('results').hidden = true; $('annotated-tab').disabled = true; showImage(false);
  try {
    const response = await fetch(`/api/detect?model=${$('model').value}&confidence=${Number($('confidence').value) / 100}`, { method: 'POST', headers: { 'Content-Type': selectedFile.type }, body: selectedFile });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'Detection failed. Please try again.');
    if (data.detections) data.detections = photoOrder(data.detections);
    result = data;
    originalUrl = data.original_image;
    const isClip = data.analysis_type === 'classification';
    const predictions = isClip ? data.predictions.slice(0, 5) : data.detections;
    const total = predictions.length;
    $('result-model').textContent = data.model + (isClip ? ' · TOP 5 LABELS' : ' · DETECTIONS');
    $('score-note').textContent = isClip ? 'CLIP scores are relative softmax scores across 42 candidate labels, not calibrated accuracy or detector confidence. It always ranks labels, even if no tile is present.' : 'Scores indicate model confidence, not the probability that a prediction is correct.';
    const groups = new Map();
    for (const tile of predictions) groups.set(tileLabel(tile), (groups.get(tileLabel(tile)) || 0) + 1);
    $('result-title').textContent = isClip || total === 1 ? tileLabel(predictions[0]) : total ? `${total} possible tiles` : 'No tiles identified';
    $('result-description').textContent = isClip ? 'Top whole-image match. The entries below are alternative labels, not separate detected tiles.' : total === 1
      ? `1 tile detected · ${predictions[0].tile} · Check the crop below to confirm the match.`
      : total ? Array.from(groups, ([name, count]) => `${count} × ${name}`).join(' · ')
      : 'The model did not find a tile above the selected threshold. Try a clearer photo with the tile faces visible.';
    if (data.printed_hand) {
      $('result-title').textContent = total === 1 ? '1 tile box' : `${total} tile boxes`;
      $('result-description').textContent = 'These boxes are from the object detector. The hand evaluation uses the rack or diagram shown above.';
    }
    const sourceImage = new Image(); sourceImage.src = originalUrl;
    await sourceImage.decode();
    $('timing').textContent = `${data.original_width} × ${data.original_height} original → ${data.width} × ${data.height} processed · ${(data.elapsed_ms / 1000).toFixed(2)} s`;
    $('tiles').replaceChildren();
    for (const [index, tile] of predictions.entries()) {
      const card = document.createElement('div'); card.className = 'tile-card';
      if (!isClip) {
        card.append(tileCrop(sourceImage, tile.xyxy, index));
      } else {
        const rank = document.createElement('span'); rank.className = 'rank'; rank.textContent = index + 1; card.append(rank);
      }
      const details = document.createElement('div'); details.className = 'tile-detail';
      const title = document.createElement('strong'); title.textContent = tileLabel(tile);
      const code = document.createElement('p'); code.textContent = isClip ? tile.tile : `Tile ${index + 1} · ${tile.tile}`;
      const score = document.createElement('div'); score.className = 'score';
      const scoreLabel = document.createElement('span'); scoreLabel.textContent = isClip ? `${(tile.score * 100).toFixed(1)}% relative CLIP score` : confidenceLabel(tile);
      score.append(scoreLabel);
      if (hasModelConfidence(tile)) {
        const meter = document.createElement('meter'); meter.min = 0; meter.max = 1;
        meter.value = tile.confidence; meter.setAttribute('aria-label', 'Model confidence');
        score.append(meter);
      }
      details.append(code, title, score); card.append(details); $('tiles').append(card);
    }
    if (!predictions.length) {
      const message = document.createElement('p'); message.className = 'no-results';
      message.textContent = 'No tiles found at this threshold. Try a clearer, well-lit photo. An empty result does not identify the tile.';
      $('tiles').append(message);
    }
    $('download-image').hidden = isClip;
    if (!isClip) $('download-image').href = data.annotated_image;
    if (jsonUrl) URL.revokeObjectURL(jsonUrl);
    const { annotated_image, original_image, ...report } = data;
    jsonUrl = URL.createObjectURL(new Blob([JSON.stringify({ image: selectedFile.name, ...report }, null, 2)], { type: 'application/json' }));
    $('download-json').href = jsonUrl;
    activeSubmission = null;
    loadHand(data, sourceImage);
    try {
      const preview = document.createElement('canvas');
      const scale = Math.min(1, 960 / Math.max(data.width, data.height));
      preview.width = Math.max(1, Math.round(data.width * scale));
      preview.height = Math.max(1, Math.round(data.height * scale));
      preview.getContext('2d').drawImage(sourceImage, 0, 0, preview.width, preview.height);
      startSubmission(selectedFile.name, preview.toDataURL('image/jpeg', .72), data.annotated_image);
    } catch {
      $('history-status').textContent = 'Could not save this image preview to history.';
    }
    $('results').hidden = false; $('annotated-tab').disabled = isClip;
    showImage(!isClip); setStatus('Photo analyzed.');
  } catch (error) { result = null; setStatus(error.message || 'Could not connect. Check that the app is running.', true); }
  finally {
    busy = false;
    for (const id of ['file', 'confidence', 'analyze', 'model']) $(id).disabled = false;
    $('analyze').textContent = 'Analyze again';
  }
}
$('analyze').onclick = analyzePhoto;

let handTiles = [];
const bonusNames = {
  z: ['East wind', 'South wind', 'West wind', 'North wind', 'White dragon', 'Green dragon', 'Red dragon'],
  F: ['Plum flower', 'Orchid flower', 'Chrysanthemum flower', 'Bamboo flower'],
  S: ['Spring', 'Summer', 'Autumn', 'Winter']
};
function addTileOptions(select, codes) {
  for (const code of codes) {
    const option = document.createElement('option');
    option.value = code;
    const name = code === 'J' ? 'Printed joker' : bonusNames[code[1]]?.[Number(code[0]) - 1] || tileLabel({tile: code});
    option.textContent = `${name} (${code})`;
    select.append(option);
  }
}
let handJin = '';
addTileOptions($('fourteen-joker'), Fuzhou.playableFourteen);

// A revealed indicator is game context, not another physical tile in the hand.
// Ignore a late result after a new upload, history navigation or manual correction.
let jinPhotoRequest = 0;
function resetJinPhoto(message = '') {
  jinPhotoRequest++;
  $('jin-photo').value = '';
  $('jin-photo-status').textContent = message;
}
function cancelPendingJinPhoto() {
  if ($('jin-photo').value || $('jin-photo-status').textContent.startsWith('Detecting')) resetJinPhoto();
}
async function detectJinPhoto(file) {
  if (!file) return;
  if (busy || $('hand-panel').hidden || $('fuzhou-controls').hidden) {
    resetJinPhoto('Select a Fuzhou hand and finish the current analysis first.');
    return;
  }
  const request = ++jinPhotoRequest;
  const status = $('jin-photo-status');
  // A replacement photo must not leave the previous Jin active by accident.
  handJin = '';
  renderHand();
  if ($('fuzhou-controls').hidden) { resetJinPhoto(); return; }
  status.textContent = 'Detecting the Jin indicator with YOLO…';
  try {
    const supported = /^image\/(jpeg|png|webp|heif|heic|heif-sequence|heic-sequence)$/.test(file.type)
      || /\.(jpe?g|png|webp|heif|heic)$/i.test(file.name);
    if (!supported || file.size > 50 * 1024 * 1024)
      throw new Error('Choose a JPG, PNG, WebP, HEIF or HEIC image up to 50 MB.');
    // Use a permissive detection threshold to catch uncertain or extra tiles.
    // Automatic selection still requires the existing 70% review threshold.
    const response = await fetch('/api/detect?model=yolo&confidence=0.25', {
      method: 'POST', headers: {'Content-Type': file.type || 'application/octet-stream'}, body: file
    });
    const data = await response.json();
    if (request !== jinPhotoRequest) return;
    if ($('hand-panel').hidden || $('fuzhou-controls').hidden) {
      resetJinPhoto();
      return;
    }
    if (!response.ok) throw new Error(data.error || 'Could not detect Jin.');
    const detections = data.detections;
    if (!Array.isArray(detections) || detections.length !== 1)
      throw new Error('Exactly one tile must be detected. Crop the photo to the revealed Jin and try again.');
    const detection = detections[0];
    if (!detection || typeof detection.tile !== 'string') throw new Error('No readable Jin tile. Try another photo.');
    const code = /^0[mps]$/.test(detection.tile) ? '5' + detection.tile[1] : detection.tile;
    if (!Fuzhou.suits.includes(code))
      throw new Error('This ruleset accepts only suited Jin tiles. Check the indicator and retake the photo.');
    const name = tileLabel({tile: code});
    if (!hasModelConfidence(detection) || detection.confidence < Fuzhou.rules.confidence
        || (detection.mark_reading && detection.mark_reading !== code)) {
      status.textContent = `Uncertain Jin: ${name} (${code}). ${confidenceLabel(detection)}. Retake the indicator photo.`;
      return;
    }
    handJin = code;
    renderHand();
    status.textContent = `Detected Jin: ${name} (${code}) · ${confidenceLabel(detection)}.`;
  } catch (error) {
    if (request === jinPhotoRequest)
      status.textContent = error.message || 'Could not detect Jin. Try another indicator photo.';
  } finally {
    if (request === jinPhotoRequest) $('jin-photo').value = '';
  }
}
$('jin-photo').addEventListener('change', event => detectJinPhoto(event.target.files[0]));

/** Map the displayed detector results or whole-image CLIP ranking to physical tiles. */
function readRecognition(data) {
  const clip = data.analysis_type === 'classification';
  return (clip ? data.predictions.slice(0, 1) : data.detections).map(item => {
    const tile = /^0[mps]$/.test(item.tile) ? '5' + item.tile[1] : item.tile;
    if (!clip && item.mark_reading) return {tile: item.mark_reading, counted: true};
    const confidence = clip ? item.score : item.confidence;
    return {tile, review: !Fuzhou.tiles.includes(tile) || !Number.isFinite(confidence)
      || confidence < Fuzhou.rules.confidence || confidence > 1};
  });
}

function tileCrop(sourceImage, box, index) {
  const crop = document.createElement('canvas'); crop.className = 'tile-crop'; crop.width = 160; crop.height = 160;
  crop.setAttribute('role', 'img'); crop.setAttribute('aria-label', `Photo crop for prediction ${index + 1}`);
  const [x1, y1, x2, y2] = box;
  const scale = Math.min(144 / (x2 - x1), 144 / (y2 - y1));
  const width = (x2 - x1) * scale, height = (y2 - y1) * scale;
  crop.getContext('2d').drawImage(sourceImage, x1, y1, x2 - x1, y2 - y1, (160 - width) / 2, (160 - height) / 2, width, height);
  return crop;
}

function loadHand(data, sourceImage) {
  const diagram = data.printed_hand;
  const predictions = diagram ? diagram.tiles.map(tile => ({tile})) : readRecognition(data);
  const diagramNeedsReview = Boolean(diagram?.review);
  const uncertain = predictions.filter(p => p.review && Fuzhou.tiles.includes(p.tile)).length;
  $('hand-reading').textContent = diagram
    ? `${diagram.source} · ${diagram.tiles.join(' ')}${diagramNeedsReview ? ' · Check the reading against the diagram.' : ''}`
    : uncertain ? `Model flagged ${uncertain} low-confidence or unverified prediction${uncertain === 1 ? '' : 's'}. You can correct these below.` : '';
  $('hand-editor').open = diagramNeedsReview;
  handTiles = predictions.map(p => Fuzhou.tiles.includes(p.tile) ? p.tile : null);
  $('hand-codes').value = handTiles.map(tile => tile || '?').join(' ');
  $('hand-inventory').checked = false;
  renderTileEditors(predictions, diagram ? null : data.detections, sourceImage);
  renderHand();
  $('hand-panel').hidden = false;
}

let handCrops = [];
function renderTileEditors(predictions = [], detections, sourceImage) {
  handCrops = [];
  $('hand-review').replaceChildren();
  $('tile-editor').hidden = handTiles.length === 0;
  for (const [i, tile] of handTiles.entries()) {
    const prediction = predictions[i];
    const label = document.createElement('label');
    label.textContent = prediction?.counted ? `Tile ${i + 1} · counted marks` : prediction?.review ? `Tile ${i + 1} · check ${prediction.tile}` : `Tile ${i + 1}`;
    if (detections?.[i]) {
      handCrops[i] = tileCrop(sourceImage, detections[i].xyxy, i);
      label.append(handCrops[i]);
    }
    const select = document.createElement('select');
    const prompt = document.createElement('option');
    prompt.value = ''; prompt.textContent = 'Choose the tile shown';
    select.append(prompt);
    addTileOptions(select, [...Fuzhou.tiles, 'J']);
    select.value = tile || '';
    select.onchange = () => {
      handTiles[i] = select.value;
      card.setAttribute('data-review', String(!select.value));
      if (prediction) { prediction.tile = select.value; prediction.review = !select.value; prediction.counted = false; }
      if (label.firstChild?.nodeType === 3) label.firstChild.textContent = `Tile ${i + 1}${select.value ? '' : ' · check tile'}`;
      $('hand-codes').value = handTiles.map(tile => tile || '?').join(' ');
      $('hand-reading').textContent = 'Hand updated.';
      renderHand();
    };
    label.append(select);
    const card = document.createElement('div');
    card.className = 'hand-tile';
    card.setAttribute('data-review', String(Boolean(prediction?.review || !tile)));
    const remove = document.createElement('button');
    remove.type = 'button';
    remove.textContent = 'Remove';
    remove.setAttribute('aria-label', `Remove tile ${i + 1}`);
    remove.onclick = () => {
      const scrollLeft = $('hand-review').scrollLeft;
      handTiles.splice(i, 1);
      $('hand-codes').value = handTiles.map(code => code || '?').join(' ');
      $('hand-reading').textContent = `Removed tile ${i + 1}.`;
      renderTileEditors(predictions.filter((_, n) => n !== i), detections?.filter((_, n) => n !== i), sourceImage);
      renderHand();
      $('hand-review').scrollLeft = scrollLeft;
      const nextCard = $('hand-review').children[Math.min(i, handTiles.length - 1)];
      (nextCard?.querySelector('select') || $('hand-rules')).focus({preventScroll: true});
    };
    const bonusTag = document.createElement('small');
    bonusTag.className = 'bonus-tag';
    card.append(label, remove, bonusTag);
    $('hand-review').append(card);
  }
}

$('apply-hand').onclick = () => {
  const codes = $('hand-codes').value.trim().split(/[\s,]+/).filter(Boolean);
  const invalid = codes.find(code => code !== 'J' && !Fuzhou.tiles.includes(code));
  if (invalid) {
    $('hand-reading').textContent = `Check tile code “${invalid}”. Use 1–9m/p/s, 1–7z, 1–4F/S, or J.`;
    return;
  }
  if (activeSubmission) startSubmission(activeSubmission.name, activeSubmission.image, activeSubmission.markedImage, false);
  handTiles = codes;
  renderTileEditors();
  $('hand-reading').textContent = `Confirmed tiles · ${codes.join(' ')}`;
  renderHand();
};

function renderWinningGroups(groups) {
  const row = $('winning-groups');
  row.replaceChildren();
  $('winning-hand').hidden = !groups?.length;
  if (!groups?.length) return;
  const remaining = handTiles.slice();
  for (const group of groups) {
    const block = document.createElement('div');
    block.className = 'winning-group';
    const label = document.createElement('strong');
    label.textContent = group.kind;
    block.append(label);
    for (const [position, natural] of group.tiles.entries()) {
      const code = natural || handJin;
      const index = remaining.indexOf(code);
      remaining[index] = null;
      const tile = document.createElement('span');
      const crop = handCrops[index];
      if (crop) {
        const copy = document.createElement('canvas');
        copy.width = crop.width;
        copy.height = crop.height;
        copy.getContext('2d').drawImage(crop, 0, 0);
        tile.append(copy);
      } else {
        const glyph = document.createElement('b');
        const suitStart = {m: 0x1f007, s: 0x1f010, p: 0x1f019};
        glyph.textContent = String.fromCodePoint(suitStart[code[1]] + Number(code[0]) - 1);
        glyph.setAttribute('aria-hidden', 'true');
        tile.append(glyph);
      }
      const caption = document.createElement('small');
      const name = tileLabel({tile: code});
      caption.textContent = name;
      if (!natural) {
        const target = group.represented?.[position];
        const role = target ? `represents ${tileLabel({tile: target})}`
          : group.kind === 'Pair' ? 'forms a Jin pair' : 'forms an all-Jin pong';
        caption.textContent = `${name} (Jin) · ${role}`;
      }
      tile.append(caption);
      block.append(tile);
    }
    row.append(block);
  }
}

function renderHand() {
  const groups = $('hand-groups').value.split(/\n/).map(s => s.trim()).filter(Boolean);
  const suited = handTiles.filter(tile => Fuzhou.suits.includes(tile)).length;
  const honors = handTiles.filter(tile => tile?.endsWith('z')).length;
  const flowers = handTiles.filter(tile => /[FS]$/.test(tile)).length;
  const printedJokers = handTiles.filter(tile => tile === 'J').length;
  const unresolved = handTiles.length - suited - honors - flowers - printedJokers;
  // Unknown identities still occupy a physical slot. A bonus or the fourth
  // member of a declared kong does not occupy a 14-tile playing slot.
  const kongs = groups.filter(group => /^\*?([1-9][mps]|[1-7]z)(?:\s+\1){3}$/.test(group)).length;
  const mode = $('hand-rules').value || 'auto';
  const includeHonors = mode === '14-honors';
  const joker = $('fourteen-joker').value;
  const excluded = handTiles.filter(tile => Fuzhou.money.includes(tile)
    && !(tile.endsWith('z') && (includeHonors || tile === joker)));

  const special = flowers + honors >= Fuzhou.rules.flowerTarget
    || (handJin && handTiles.filter(t => t === handJin).length === 3);
  const fourteen = mode === '14' || includeHonors || (mode === 'auto' && !special && handTiles.length - excluded.length - kongs <= 14);
  const rulesName = fourteen ? '14-tile Mahjong' : 'Fuzhou · 17 playing tiles';
  $('active-rules').textContent = rulesName;
  $('auto-rules-option').textContent = mode === 'auto' ? `Automatic · ${rulesName}` : 'Automatic';
  $('fourteen-controls').hidden = !fourteen;
  $('fuzhou-controls').hidden = fourteen;
  if (fourteen) cancelPendingJinPhoto();
  $('dealer-controls').hidden = fourteen;
  let answer;
  if (fourteen) {
    answer = Fuzhou.evaluateFourteen(handTiles, groups, {
      joker, includeHonors, threeInstant: $('fourteen-three').checked
    });
    if (unresolved) answer = {status: 'Review tiles', message: 'Confirm the flagged tiles below to check the 14-tile hand.'};
    if (answer.status === 'Incomplete') {
      answer = {status: 'Insufficient Tiles', message: answer.count < 14
        ? `Show all of your tiles, including the last tile. This reading needs ${14 - answer.count} more playing tile${answer.count === 13 ? '' : 's'}.`
        : 'Check for extra tiles or enter any declared kongs.'};
    }
  } else {
    answer = Fuzhou.evaluate(handTiles, {
      jin: handJin, groups,
      repeats: Number($('hand-repeats').value), allShown: $('hand-inventory').checked
    });
  }
  renderWinningGroups(answer.groups);
  $('hand-status').textContent = [answer.status, answer.type].filter(Boolean).join(' · ');
  $('hand-status').setAttribute('data-verdict', answer.status);
  const bonuses = fourteen ? excluded : handTiles.filter(tile => Fuzhou.money.includes(tile));
  const bonusTiles = new Set(bonuses);
  Array.from($('hand-review').children).forEach((card, index) => {
    const tag = card.querySelector('.bonus-tag');
    tag.hidden = !bonusTiles.has(handTiles[index]);
    tag.textContent = fourteen ? 'Excluded' : 'Money tile';
  });
  const bonusCounts = new Map();
  for (const code of bonuses) bonusCounts.set(code, (bonusCounts.get(code) || 0) + 1);
  const breakdown = Array.from(bonusCounts, ([code, n]) => `${n} × ${bonusNames[code[1]][Number(code[0]) - 1]}`);
  const parts = [`${handTiles.length} tiles in the reading`, `${suited} suited`];
  if (fourteen && includeHonors) parts.push(`${honors} honor${honors === 1 ? '' : 's'}`);
  let bonusLabel = `${bonuses.length} ${fourteen ? 'excluded' : 'money'}`;
  if (breakdown.length) bonusLabel += ` (${breakdown.join(', ')})`;
  parts.push(bonusLabel);
  if (printedJokers) parts.push(`${printedJokers} printed joker${printedJokers === 1 ? '' : 's'}`);
  if (unresolved) parts.push(`${unresolved} awaiting identification`);
  $('hand-counts').textContent = parts.join(' · ');
  $('hand-message').textContent = answer.message || '';
  $('hand-inventory-label').hidden = !['Three Jin', 'Twenty flowers'].includes(answer.type);
  const s = answer.score;
  $('hand-score').textContent = s ? `Base ${s.base} + ${s.moneyPoints} for ${s.money} money tiles + ${s.jin} for Jin + ${s.sets} for matching bonus sets + ${s.kongs} for kongs + ${s.dealer} for dealer repeats. ×${s.multiplier}${answer.type === 'Twenty flowers' ? ' (house rate)' : ''} = ${s.perPlayer} points from each opponent. Total payout ${s.total} points.` : '';
  saveSubmission();
}

const historyPrefix = 'mewin.hand.v1.';
const valueFields = ['hand-rules','fourteen-joker','hand-groups','hand-repeats'];
const checkedFields = ['fourteen-three','hand-inventory'];
let activeSubmission = null;

function startSubmission(name, image, markedImage, save = true) {
  const time = Date.now();
  activeSubmission = {id: historyPrefix + time + '.' + Math.random().toString(36).slice(2), time, name, image, markedImage};
  if (save) saveSubmission();
}

function saveSubmission() {
  if (!activeSubmission) return;
  const settings = {'hand-jin': handJin};
  for (const id of valueFields) settings[id] = $(id).value;
  for (const id of checkedFields) settings[id] = Boolean($(id).checked);
  const entry = {...activeSubmission, tiles: handTiles.slice(), settings, verdict: $('hand-status').textContent};
  try {
    localStorage.setItem(entry.id, JSON.stringify(entry));
    renderHistory();
  } catch {
    $('history-status').textContent = 'Could not save this hand. Storage may be full or unavailable. Remove an older entry to free space.';
  }
}

function openSubmission(entry) {
  if (busy) return;
  resetChat();
  resetJinPhoto();
  selectedFile = null;
  const marked = typeof entry.markedImage === 'string' && entry.markedImage.startsWith('data:image/jpeg;base64,');
  result = marked ? {annotated_image: entry.markedImage} : null;
  if (jsonUrl) URL.revokeObjectURL(jsonUrl);
  jsonUrl = null;
  originalUrl = entry.image;
  $('filename').textContent = entry.name;
  $('file').value = '';
  $('empty').hidden = true;
  $('preview-image').hidden = false;
  $('annotated-tab').disabled = !marked;
  $('analyze').disabled = true;
  $('results').hidden = true;
  showImage(false);
  for (const id of valueFields) $(id).value = entry.settings[id] ?? '';
  for (const id of checkedFields) $(id).checked = Boolean(entry.settings[id]);
  handJin = entry.settings['hand-jin'] || '';
  if (handJin) $('jin-photo-status').textContent = `Saved Jin: ${handJin}`;
  handTiles = entry.tiles.slice();
  $('hand-codes').value = handTiles.map(tile => tile || '?').join(' ');
  $('hand-reading').textContent = 'Saved hand';
  $('hand-editor').open = false;
  renderTileEditors();
  activeSubmission = null;
  renderHand();
  activeSubmission = entry;
  $('hand-panel').hidden = false;
  setStatus('Opened from local history.');
}

function renderHistory() {
  const list = $('history-list');
  list.replaceChildren();
  try {
    const entries = [];
    for (let i = 0; i < localStorage.length; i++) {
      const key = localStorage.key(i);
      if (!key?.startsWith(historyPrefix)) continue;
      let entry;
      try { entry = JSON.parse(localStorage.getItem(key)); } catch { continue; }
      if (entry?.id === key && Array.isArray(entry.tiles) && entry.settings &&
          typeof entry.image === 'string' && entry.image.startsWith('data:image/jpeg;base64,')) entries.push(entry);
    }
    for (const entry of entries.sort((a,b) => b.time - a.time)) {
      const row = document.createElement('div');
      const open = document.createElement('button');
      open.type = 'button';
      const thumb = document.createElement('img');
      thumb.src = entry.image; thumb.alt = ''; thumb.loading = 'lazy';
      const info = document.createElement('span');
      info.textContent = `${entry.name} · ${new Date(entry.time).toLocaleString()} · ${entry.tiles.length} tiles · ${entry.verdict}`;
      open.append(thumb, info);
      open.onclick = () => openSubmission(entry);
      const remove = document.createElement('button');
      remove.type = 'button'; remove.textContent = 'Delete';
      remove.setAttribute('aria-label', `Delete saved hand ${entry.name}`);
      remove.onclick = () => {
        try {
          localStorage.removeItem(entry.id);
          if (activeSubmission?.id === entry.id) activeSubmission = null;
          renderHistory();
        } catch { $('history-status').textContent = 'Could not delete the saved hand.'; }
      };
      row.append(open, remove); list.append(row);
    }
    $('history-status').textContent = entries.length ? `${entries.length} saved on this browser` : 'No saved hands yet.';
  } catch { $('history-status').textContent = 'Local history is unavailable in this browser.'; }
}
renderHistory();
window.addEventListener('storage', event => {
  if (event.key === null || event.key.startsWith(historyPrefix)) {
    if (!event.newValue && (!event.key || event.key === activeSubmission?.id)) activeSubmission = null;
    renderHistory();
  }
});
for (const id of ['hand-rules', 'fourteen-joker', 'fourteen-three', 'hand-inventory'])
  $(id).addEventListener('change', renderHand);
for (const id of ['hand-groups', 'hand-repeats']) $(id).addEventListener('input', renderHand);

let chatHistory = [], chatBusy = false;
function resetChat() {
  chatHistory = [];
  $('chat-messages').replaceChildren();
  $('chat-status').textContent = '';
  $('chat-photo').checked = false;
}
function chatBubble(role, text) {
  const bubble = document.createElement('div');
  bubble.className = `chat-message ${role}`;
  const label = document.createElement('strong'); label.textContent = role === 'user' ? 'You' : 'Gemini';
  const body = document.createElement('p'); body.textContent = text;
  bubble.append(label, body); $('chat-messages').append(bubble);
  bubble.scrollIntoView({ block: 'nearest' });
}
$('new-chat').onclick = () => { if (!chatBusy) resetChat(); };
async function sendChat(analyzePhoto = false) {
  if (chatBusy || busy) return;
  const question = analyzePhoto ? 'Identify the Mahjong tiles in this photo. List uncertain tiles and ask me to confirm or correct the hand before discussing scoring.' : $('chat-question').value.trim();
  if (!question) { $('chat-status').textContent = 'Enter a question first.'; return; }
  const includePhoto = analyzePhoto || $('chat-photo').checked;
  if (includePhoto && !originalUrl) { $('chat-status').textContent = 'Upload a photo first.'; return; }
  if (chatHistory.length >= 20) { $('chat-status').textContent = 'Start a new chat to continue after 10 exchanges.'; return; }
  chatBusy = true; busy = true;
  const controls = ['chat-send', 'ask-photo', 'new-chat', 'chat-question', 'chat-photo', 'file', 'model', 'analyze'];
  const disabled = controls.map(id => $(id).disabled);
  controls.forEach(id => $(id).disabled = true);
  $('chat-status').textContent = 'Gemini is thinking…';
  try {
    const response = await fetch('/api/chat', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message: question, history: chatHistory, ...(includePhoto ? { image: originalUrl } : {}) }),
      signal: AbortSignal.timeout(75000)
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'Gemini could not answer.');
    const displayedQuestion = question + (includePhoto ? '\n[Current photo included]' : '');
    chatBubble('user', displayedQuestion); chatBubble('assistant', data.reply);
    chatHistory.push({ role: 'user', text: displayedQuestion }, { role: 'assistant', text: data.reply });
    if (!analyzePhoto) $('chat-question').value = '';
    $('chat-status').textContent = `Answered by ${data.model}.`;
  } catch (error) {
    $('chat-status').textContent = error.name === 'TimeoutError' ? 'Gemini took too long. Please try again.' : error.message || 'Could not connect to the assistant.';
  } finally {
    chatBusy = false; busy = false;
    controls.forEach((id, index) => $(id).disabled = disabled[index]);
  }
}
$('chat-form').onsubmit = event => { event.preventDefault(); sendChat(); };
$('ask-photo').onclick = () => sendChat(true);
fetch('/api/assistant/status').then(response => response.json()).then(data => {
  $('assistant-config').textContent = data.configured
    ? `Ready · ${data.model}` : 'Setup: paste your Gemini API key into the project’s .env file. Then send a message; no restart needed.';
}).catch(() => { $('assistant-config').textContent = 'Start the Python server to use Gemini.'; });

const formatPercent = value => value == null ? '—' : `${(value * 100).toFixed(1)}%`;
function renderAccuracyChart(svgId, rows, color = '#315f9c') {
  if (!window.d3) return;
  const svg = window.d3.select(`#${svgId}`);
  const width = 560, height = 270;
  const margin = { top: 20, right: 20, bottom: 58, left: 48 };
  const x = window.d3.scaleBand().domain(rows.map(row => row.label)).range([margin.left, width - margin.right]).padding(.28);
  const y = window.d3.scaleLinear().domain([0, 1]).range([height - margin.bottom, margin.top]);
  svg.attr('viewBox', `0 0 ${width} ${height}`).selectAll('*').remove();
  svg.append('g').attr('class', 'chart-grid').attr('transform', `translate(0,${height - margin.bottom})`)
    .call(window.d3.axisBottom(x)).selectAll('text').attr('transform', 'rotate(-28)').style('text-anchor', 'end');
  svg.append('g').attr('class', 'chart-grid').attr('transform', `translate(${margin.left},0)`)
    .call(window.d3.axisLeft(y).ticks(5).tickFormat(window.d3.format('.0%')));
  svg.selectAll('.bar').data(rows).join('rect').attr('class', 'bar').attr('x', row => x(row.label))
    .attr('y', row => y(row.value || 0)).attr('width', x.bandwidth()).attr('height', row => y(0) - y(row.value || 0))
    .attr('fill', color).append('title').text(row => `${row.label}: ${formatPercent(row.value)} (${row.passed}/${row.cases})`);
  svg.selectAll('.bar-label').data(rows).join('text').attr('class', 'bar-label')
    .attr('x', row => x(row.label) + x.bandwidth() / 2).attr('y', row => y(row.value || 0) - 6)
    .attr('text-anchor', 'middle').text(row => formatPercent(row.value));
}
function renderEvaluation(report) {
  const summary = report.summary || {};
  const cards = Object.entries(summary).map(([split, data]) => {
    const card = document.createElement('div'); card.className = 'accuracy-card';
    card.innerHTML = `<span>${split} split</span><strong>${formatPercent(data.exact_hand_accuracy)}</strong><small>${data.passed}/${data.cases} exact matches</small>`;
    return card;
  });
  $('accuracy-summary').replaceChildren(...cards);
  const slices = Object.entries(summary).flatMap(([split, data]) => Object.entries(data.slices || {}).map(([slice, value]) => ({
    label: `${split} · ${slice}`, value: value.exact_hand_accuracy, passed: value.passed, cases: value.cases
  })));
  renderAccuracyChart('accuracy-chart', slices);
  const robustness = Object.entries(summary).flatMap(([split, data]) => [
    { label: `${split} · original`, value: data.robustness?.original?.exact_hand_accuracy, passed: data.robustness?.original?.passed || 0, cases: data.robustness?.original?.cases || 0 },
    { label: `${split} · darkened`, value: data.robustness?.darkened?.exact_hand_accuracy, passed: data.robustness?.darkened?.passed || 0, cases: data.robustness?.darkened?.cases || 0 }
  ]);
  renderAccuracyChart('robustness-chart', robustness, '#6684aa');
  $('evaluation-status').textContent = `Last run ${new Date(report.timestamp_utc).toLocaleString()} · ${report.pipeline}`;
  $('evaluation-download').href = URL.createObjectURL(new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' }));
}
fetch('/api/evaluation').then(response => {
  if (!response.ok) throw new Error('No report');
  return response.json();
}).then(renderEvaluation).catch(() => {
  $('evaluation-status').textContent = 'Run python evaluate.py to generate an accuracy report.';
});
