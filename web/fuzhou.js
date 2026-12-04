// Four-player, 36-bonus-tile table. See README for the source and house choices.
const Fuzhou = (() => {
  const rules = Object.freeze({
    base: 3, jinPoint: 1, moneyPoint: 1, matchingSetBonus: 2, openKong: 1,
    concealedKong: 2, dealerRepeat: 2, payers: 3, confidence: 0.70, flowerTarget: 20,
    multipliers: Object.freeze({
      'Discard win': 1, 'Self-draw': 2, 'Three Jin': 3, 'Golden Sparrow': 4,
      'Robbing the Gold': 5, 'Twenty flowers': 3 // House default, same award as Three Jin.
    })
  });
  const codes = (suit, n) => Array.from({length: n}, (_, i) => (i + 1) + suit);
  const suits = [...codes('m', 9), ...codes('p', 9), ...codes('s', 9)];
  const money = [...codes('z', 7), ...codes('F', 4), ...codes('S', 4)];
  const tiles = [...suits, ...money];
  // Anchor each group at the lowest remaining natural tile. A Jin can also fill
  // a rank BELOW that anchor (for example Jin–8–9).
  function melds(counts, wild, sets) {
    const i = counts.findIndex(n => n > 0);
    if (i < 0) {
      if (wild % 3) return false;
      for (let n = 0; sets && n < wild; n += 3) sets.push({kind: 'Pong', tiles: [null, null, null]});
      return true;
    }
    function tryGroup(indices) {
      const rest = counts.slice();
      let left = wild;
      const group = [];
      for (const rank of indices) {
        if (sets) group.push(rest[rank] ? suits[rank] : null);
        if (rest[rank]) rest[rank]--;
        else if (--left < 0) return false;
      }
      if (!melds(rest, left, sets)) return false;
      if (sets) sets.unshift({
        kind: indices[0] === indices[1] ? 'Pong' : 'Chi',
        tiles: group,
        represented: indices.map(rank => suits[rank])
      });
      return true;
    }
    if (tryGroup([i, i, i])) return true;
    if (i >= suits.length) return false; // Honors can form triplets or pairs only.
    const offset = i % 9;
    for (let start = Math.max(0, offset - 2); start <= Math.min(offset, 6); start++) {
      const first = i - offset + start;
      if (tryGroup([first, first + 1, first + 2])) return true;
    }
    return false;
  }

  function shape(counts, wild, sets) {
    if (wild >= 2 && melds(counts, wild - 2, sets)) {
      if (sets) sets.push({kind: 'Pair', tiles: [null, null]});
      return 'Golden Sparrow';
    }
    for (let i = 0; i < counts.length; i++) {
      if (!counts[i]) continue;
      const natural = Math.min(2, counts[i]);
      if (2 - natural > wild) continue;
      const rest = counts.slice();
      rest[i] -= natural;
      if (melds(rest, wild - (2 - natural), sets)) {
        if (sets) sets.push({
          kind: 'Pair', tiles: [suits[i], natural === 2 ? suits[i] : null],
          represented: [suits[i], suits[i]]
        });
        return 'ordinary';
      }
    }
    return null;
  }

  function lockGroups(inventory, groups, playable, maxSets, jin) {
    const rest = new Map(inventory);
    const declared = [];
    let kongPoints = 0, kongs = 0;
    if (groups.length > maxSets) return {error: 'Too many declared sets for this hand.'};
    for (const group of groups) {
      const concealed = group.startsWith('*');
      const set = (concealed ? group.slice(1) : group).trim().split(/\s+/).sort();
      const same = set.every(t => t === set[0]);
      const kong = set.length === 4 && same;
      const run = suits.includes(set[0]) && set.length === 3 && set.every((t, i) =>
        t[1] === set[0][1] && Number(t[0]) === Number(set[0][0]) + i);
      if ((!kong && (concealed || set.length !== 3 || !(same || run))) ||
          set.some(t => !playable.includes(t) || t === jin))
        return {error: 'Check the tiles in each declared chow, pung or kong.'};
      for (const t of set) {
        if (!rest.get(t)) return {error: 'A declared set is missing tiles. Show all of your tiles.'};
        rest.set(t, rest.get(t) - 1);
      }
      declared.push({kind: kong ? 'Kong' : same ? 'Pong' : 'Chi', tiles: set});
      if (kong) { kongs++; kongPoints += concealed ? rules.concealedKong : rules.openKong; }
    }
    return {rest, kongs, kongPoints, declared};
  }

  const playableFourteen = [...suits, ...codes('z', 7)];
  /** Check a 14-tile hand. J is a physical joker. An optional suited or honor code
   * designates extra wildcards. Declared sets must be entered as natural tiles.
   * threeInstant enables the table's optional three-joker instant win.
   */
  function evaluateFourteen(hand, groups = [], {joker = '', threeInstant = false, includeHonors = true} = {}) {
    const playable = includeHonors ? playableFourteen : suits.concat(playableFourteen.includes(joker) && joker.endsWith('z') ? [joker] : []);
    if (joker && !playable.includes(joker)) return {status: 'Review tiles', message: 'Select a suited or honor tile as joker.'};
    const inventory = new Map();
    for (const tile of hand) {
      const n = (inventory.get(tile) || 0) + 1;
      if ((!tiles.includes(tile) && tile !== 'J') || n > (playableFourteen.includes(tile) || tile === 'J' ? 4 : 1))
        return {status: 'Review tiles', message: 'Check the tile identities and repeated copies.'};
      inventory.set(tile, n);
    }
    const locked = lockGroups(inventory, groups, playable, 4);
    if (locked.error) return {status: 'Review tiles', message: locked.error};
    const wild = (locked.rest.get('J') || 0) + (locked.rest.get(joker) || 0);
    const count = hand.filter(tile => playable.includes(tile) || tile === 'J').length - locked.kongs;
    if (threeInstant && wild >= 3 && count <= 14) return {status: 'Win', type: 'Three jokers', count};
    if (count !== 14) return {status: 'Incomplete', count};
    const counts = playable.map(t => t === joker ? 0 : locked.rest.get(t) || 0);
    const orphans = playable.filter(t => t.endsWith('z') || /^[19]/.test(t));
    let type;
    if (includeHonors && !groups.length && counts.every((n, i) => !n || orphans.includes(playable[i]))
        && orphans.filter(t => t !== joker && inventory.has(t)).length + wild >= 13)
      type = 'Thirteen orphans';
    else if (!groups.length && counts.every(n => n <= 2) && counts.filter(n => n === 1).length <= wild)
      type = 'Seven distinct pairs';
    else if (shape(counts, wild)) type = 'Four sets and a pair';
    return {status: type ? 'Win' : 'Not Win', type, count};
  }

  /** Evaluate recognized tile codes including tabled sets, bonus tiles and the last tile.
   * options.jin is a suited code. source is draw, discard, or opening (claimed Jin included).
   * groups is an array of space-separated tile codes, prefixed by * for a concealed kong.
   * threeJin/twentyFlowers attest to instant wins even with an incomplete photo.
   * allShown confirms a complete inventory for pricing a manually declared instant win.
   * repeats is the number of dealer continuations. Returns {status, message, type?, score?}.
   */
  function evaluate(hand, {jin, source, groups = [], threeJin = false, twentyFlowers = false,
                            repeats = 0, allShown = false} = {}) {
    const pending = message => ({status: 'Insufficient Tiles', message});
    const showAll = 'Show all of your tiles, including exposed sets, money tiles and the last tile.';
    if (hand.some(t => !tiles.includes(t))) {
      const message = 'Confirm the flagged tile identities. ' + showAll;
      if (twentyFlowers || threeJin)
        return {status: 'Win', type: twentyFlowers ? 'Twenty flowers' : 'Three Jin', message};
      return pending(message);
    }
    const inventory = new Map();
    for (const tile of hand) {
      const n = (inventory.get(tile) || 0) + 1;
      if (n > (/[FS]$/.test(tile) ? 1 : 4)) return pending('Check the repeated copies of ' + tile + '. ' + showAll);
      inventory.set(tile, n);
    }
    if (!Number.isSafeInteger(repeats) || repeats < 0 || repeats > 999)
      return pending('Enter a dealer repeat count from 0 to 999.');
    const bonus = money.reduce((n, t) => n + (inventory.get(t) || 0), 0);
    const jins = inventory.get(jin) || 0;
    const instant = twentyFlowers || bonus >= rules.flowerTarget ? 'Twenty flowers'
      : threeJin || (jins === 3 && source !== 'opening') ? 'Three Jin' : null;
    if (jin && !suits.includes(jin)) return pending('Select a suited Jin tile.');
    const locked = lockGroups(inventory, groups, suits, 5, jin);
    if (locked.error) return pending(locked.error);
    const {rest, kongs, kongPoints} = locked;
    const count = hand.length - bonus - kongs;
    if (count > 17) return pending('Check for extra tiles or enter your declared kongs. ' + showAll);
    const sets = [];
    if (!jin && !instant) {
      if (count === 17 && source !== 'opening' && shape(suits.map(t => rest.get(t) || 0), 0, sets))
        return {status: 'Win', groups: locked.declared.concat(sets), message: 'Five sets and a pair, no Jin needed.'};
      const outcomes = suits.map(tile => ({
        tile, answer: evaluate(hand, {jin: tile, source, groups, repeats})
      }));
      const wins = outcomes.filter(({answer}) => answer.status === 'Win');
      const losses = outcomes.filter(({answer}) => answer.status === 'Not Win');
      const short = count < 17;
      if (wins.length && !losses.length && !short)
        return {status: 'Win', message: 'Complete hand.'};
      if (wins.length) {
        const candidates = wins.map(({tile}) => tile).join(', ');
        return {status: short ? 'Insufficient Tiles' : 'Possible Win',
          message: (short ? showAll + ' ' : '') + 'This reading wins if the indicator is one of ' + candidates
            + '. The photo alone does not establish which tile is Jin.'};
      }
      if (losses.length) return losses[0].answer;
      // Prefer a missing-tiles or declared-set diagnostic from a legal indicator.
      const absent = outcomes.find(({tile}) => !inventory.has(tile));
      return (absent || outcomes[0]).answer;
    }
    if (jins > 3 && source !== 'opening') return pending('Exclude the revealed Jin indicator from the photo.');
    let type = instant;
    const complete = count === 17 && shape(suits.map(t => t === jin ? 0 : rest.get(t) || 0), jins, sets);
    const winningGroups = complete ? locked.declared.concat(sets) : undefined;
    if (!type || source === 'opening') {
      if (!type && count !== 17) {
        const missing = 17 - count;
        return pending(`An ordinary Fuzhou win needs ${missing} more suited tile${missing === 1 ? '' : 's'}. ` + showAll);
      }
      if (source === 'opening' && (!jins || groups.length))
        return pending('For an opening claim, include the revealed Jin and show the hand before declaring any sets.');
      if (complete && source === 'opening') type = 'Robbing the Gold';
      if (!type && !complete) return {status: 'Not Win', message: 'The tiles cannot form five sets and a pair.'};
      if (!type && !['draw', 'discard'].includes(source))
        return {status: 'Win', groups: winningGroups, message: 'Complete hand.'};
      if (!type) type = complete === 'Golden Sparrow' ? complete : source === 'draw' ? 'Self-draw' : 'Discard win';
    }
    if (instant && (!suits.includes(jin) || (!allShown && count < 17) ||
        (threeJin && jins < 3) || (twentyFlowers && bonus < rules.flowerTarget)))
      return {status: 'Win', type, groups: winningGroups, message: 'Instant win. ' + showAll + ' Confirm the full scoring inventory to price this win.'};
    const matchingSets = money.filter(t => t.endsWith('z') && inventory.get(t) === 4).length
      + ['F', 'S'].filter(s => codes(s, 4).every(t => inventory.has(t))).length;
    const score = {base: rules.base, money: bonus, moneyPoints: bonus * rules.moneyPoint,
      jin: jins * rules.jinPoint, sets: matchingSets * rules.matchingSetBonus, kongs: kongPoints,
      dealer: repeats * rules.dealerRepeat, multiplier: rules.multipliers[type]};
    score.perPlayer = (score.base + score.moneyPoints + score.jin + score.sets + score.kongs + score.dealer) * score.multiplier;
    score.total = score.perPlayer * rules.payers;
    return {status: 'Win', type, score, groups: winningGroups, message: ''};
  }
  return {rules, suits, tiles, money, playableFourteen, evaluate, evaluateFourteen};
})();
if (typeof module !== 'undefined' && module.exports) module.exports = Fuzhou;
