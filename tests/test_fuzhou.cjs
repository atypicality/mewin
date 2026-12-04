const {test} = require('node:test');
const assert = require('node:assert/strict');
const {evaluate} = require('../web/fuzhou.js');

const tiles = text => text.split(' ');
const hand = tiles('1m 2m 3m 4m 5m 6m 7p 8p 9p 2s 2s 2s 3s 4s 5s 9m 9m');
const options = {jin: '1p', source: 'discard'};
const check = (cards, extra) => evaluate(cards, {...options, ...extra});

test('standard Hu prices both sources, with three paying opponents', () => {
  assert.equal(check(hand).type, 'Discard win');
  assert.equal(check(hand).score.total, 9);
  assert.equal(check(hand, {source:'draw'}).score.total, 18);
  const waiting = check(hand, {source:''});
  assert.equal(waiting.status, 'Win');
  assert.equal(waiting.score, undefined);
});

test('complete count with broken shape and a short hand give different verdicts', () => {
  assert.equal(check([...hand.slice(0,-1), '8s']).status, 'Not Win');
  assert.equal(check([...hand.slice(0,-1), '1z']).status, 'Insufficient Tiles');
  assert.match(check([]).message, /Show all of your tiles/);
});

test('money stays out of melds and a complete bonus set gets two extra points', () => {
  const score = check([...hand, ...tiles('1z 1z 1z 1z 7z 1F 4S')]).score;
  assert.equal(score.money, 7);
  assert.equal(score.sets, 2);
  assert.equal(score.total, 36);
});

test('Jin can represent the low rank of a sequence or form a golden pair', () => {
  const wildRun = hand.map(t => t === '7p' ? '1p' : t);
  assert.equal(check(wildRun).score.total, 12);
  assert.equal(check(wildRun, {source:'opening'}).score.total, 60);
  const sparrow = check(hand.map(t => t === '9m' ? '1p' : t));
  assert.equal(sparrow.type, 'Golden Sparrow');
  assert.equal(sparrow.groups.length, 6);
  assert.deepEqual(sparrow.groups.at(-1), {kind: 'Pair', tiles: [null, null]});
  assert.equal(sparrow.score.total, 60);
});

test('instant wins can be declared with a partial photo and priced once verified', () => {
  const jin = tiles('1p 1p 1p');
  assert.equal(check(jin).type, 'Three Jin');
  assert.equal(check(jin).score, undefined);
  assert.equal(check(jin, {allShown:true}).score.total, 54);
  assert.equal(check([], {threeJin:true}).status, 'Win');
  assert.equal(check([], {twentyFlowers:true}).type, 'Twenty flowers');
  const tray = ['1z','2z','3z','4z','5z'].flatMap(t => Array(4).fill(t));
  assert.equal(check(tray, {allShown:true}).score.total, (3 + 20 + 10) * 3 * 3);
});

test('declared sets remain locked, and a concealed kong uses one meld slot', () => {
  const kong = check([...hand, '2s'], {groups:['*2s 2s 2s 2s'], repeats:1});
  assert.equal(kong.score.total, 21);
  assert.equal(check([...hand,'2s']).status, 'Insufficient Tiles');
  assert.equal(check(hand, {groups:['1p 2p 3p']}).status, 'Insufficient Tiles');
  const locked = tiles('1m 2m 3m 1m 1m 2m 2m 3m 3m 4s 5s 6s 7p 8p 9p 5s 5s');
  assert.equal(check(locked, {groups:['1m 2m 3m']}).status, 'Win');
  assert.equal(check(hand, {groups:['2s 3s 4s']}).status, 'Not Win');
});

test('an impossible inventory and unknown labels require review', () => {
  for (const bad of ['1m 1m 1m 1m 1m','1F 1F','UNKNOWN','1p 1p 1p 1p'])
    assert.equal(check(tiles(bad)).status, 'Insufficient Tiles');
});

test('a photo alone distinguishes certain wins, losses, and Jin-dependent outcomes', () => {
  assert.equal(evaluate(hand).status, 'Win');
  assert.equal(evaluate(tiles('1m 3m 5m 7m 9m 1p 3p 5p 7p 9p 1s 3s 5s 7s 9s 2s 2p')).status, 'Not Win');
  const conditional = evaluate([...hand.slice(0,-1), '7s']);
  assert.equal(conditional.status, 'Possible Win');
  assert.match(conditional.message, /9m, 2s, 7s/);
  assert.equal(evaluate(hand.slice(0,-1)).status, 'Insufficient Tiles');
  const shortWithKong = tiles('1m 1m 1m 1m 2m 2m 2m 1p 2p 3p 4p 5p 6p 7p 8p 9p 9s');
  assert.equal(evaluate(shortWithKong, {groups:['1m 1m 1m 1m']}).status, 'Insufficient Tiles');
});

test('14-tile hands accept the illustrated all-dots hand and honor sets or pairs', () => {
  const {evaluateFourteen} = require('../web/fuzhou.js');
  const dots = tiles('1p 1p 2p 2p 2p 3p 4p 5p 4p 5p 6p 9p 9p 9p');
  assert.equal(evaluateFourteen(dots).type, 'Four sets and a pair');
  const honors = tiles('1z 1z 1z 3m 4m 5m 3s 4s 5s 7p 8p 9p 7z 7z');
  assert.equal(evaluateFourteen([...honors, '2F'], ['1z 1z 1z']).status, 'Win');
  assert.equal(evaluateFourteen([...honors, '1z'], ['*1z 1z 1z 1z']).status, 'Win');
  assert.equal(evaluateFourteen(['2z','3z', ...honors.slice(2)]).status, 'Not Win');
  assert.equal(evaluateFourteen(honors.slice(1)).count, 13);
  assert.equal(evaluateFourteen([...dots.slice(0,-1),null]).status, 'Review tiles');
  assert.equal(evaluateFourteen(hand).count, 17);
});

test('14-tile exceptional shapes require the exact closed inventory', () => {
  const {evaluateFourteen} = require('../web/fuzhou.js');
  const pairs = tiles('1m 1m 3m 3m 5m 5m 7m 7m 9m 9m 3z 3z 4z 4z');
  assert.equal(evaluateFourteen(pairs).type, 'Seven distinct pairs');
  assert.equal(evaluateFourteen([...pairs.slice(0,-2), '3z', '3z']).status, 'Not Win');
  const orphans = tiles('1m 9m 1p 9p 1s 9s 1z 2z 3z 4z 5z 6z 7z 7z');
  assert.equal(evaluateFourteen(orphans).type, 'Thirteen orphans');
  assert.equal(evaluateFourteen([...orphans.slice(1), '2m']).status, 'Not Win');
});

test('14-tile printed and designated jokers fill runs, triplets, and pairs', () => {
  const {evaluateFourteen} = require('../web/fuzhou.js');
  const base = tiles('7m 8m 9m 1p 2p 3p 2s 2s 2s 5z 5z 5z 1z 1z');
  for (const index of [0, 1, 2, 7, 10, 13]) {
    const hand = base.slice();
    hand[index] = 'J';
    assert.equal(evaluateFourteen(hand).status, 'Win');
    hand[index] = '7z';
    assert.equal(evaluateFourteen(hand, [], {joker:'7z'}).status, 'Win');
  }
  const locked = base.slice();
  locked[0] = 'J';
  assert.equal(evaluateFourteen(locked, ['J 8m 9m']).status, 'Review tiles');
  assert.equal(evaluateFourteen(base, ['7m 8m 9m'], {joker:'7m'}).status, 'Win');
  assert.equal(evaluateFourteen([...base.slice(0,9), ...Array(5).fill('J')]).status, 'Review tiles');
});

test('14-tile joker special hands honor distinct pairs and terminal/honor requirements', () => {
  const {evaluateFourteen} = require('../web/fuzhou.js');
  assert.equal(evaluateFourteen(tiles('1m 1m 3m 3m 5m 5m 7m 7m 9m 9m 1z J 2z J')).type,'Seven distinct pairs');
  const orphans = tiles('1m 9m 1p 9p 1s 9s 1z 2z 3z 4z 5z 6z J J');
  assert.equal(evaluateFourteen(orphans).type,'Thirteen orphans');
  orphans[0] = '5s';
  assert.equal(evaluateFourteen(orphans).status,'Not Win');
  assert.equal(evaluateFourteen(['J','J','J']).status,'Incomplete');
  assert.equal(evaluateFourteen(['J','7z','7z'], [], {joker:'7z', threeInstant:true}).type,'Three jokers');
});

test('the pictured dot straight, bamboo run and pair, and character run win naturally', () => {
  const rack = tiles('1p 2p 3p 4p 5p 6p 7p 8p 9p 2s 3s 4s 5s 5s 6m 7m 8m');
  for (const groups of [[], ['6m 7m 8m']]) {
    const answer = evaluate(rack, {groups});
    assert.equal(answer.status, 'Win');
    for (const set of ['1p 2p 3p','4p 5p 6p','7p 8p 9p','2s 3s 4s','6m 7m 8m','5s 5s'])
      assert.ok(answer.groups.some(group => group.tiles.join(' ') === set));
  }
});

test('each Jin is assigned its exact position in the selected winning group', () => {
  const locked = ['4m 5m 6m', '7p 8p 9p', '2s 2s 2s', '3s 4s 5s'];
  for (const [group, pair, kind, targets] of [
    ['1p 2m 3m', '9m 9m', 'Chi', ['1m']],
    ['1m 1p 3m', '9m 9m', 'Chi', ['2m']],
    ['1m 2m 1p', '9m 9m', 'Chi', ['3m']],
    ['1p 1p 9m', '1m 1m', 'Pong', ['9m', '9m']],
    ['1p 8m 8m', '1m 1m', 'Pong', ['8m']],
    ['1m 2m 3m', '1p 9m', 'Pair', ['9m']]
  ]) {
    const result = check(tiles([...locked, group, pair].join(' ')), {groups: locked});
    const wildGroup = result.groups.find(g => g.tiles.includes(null));
    assert.equal(wildGroup.kind, kind);
    assert.deepEqual(wildGroup.represented.filter((_, i) => wildGroup.tiles[i] === null), targets);
  }
});
