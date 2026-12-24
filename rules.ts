
import { Card, Move } from '../types';
import { RANK_VALUES } from '../constants';

export enum HandType {
  Invalid = 'Invalid',
  Single = 'Single',
  Pair = 'Pair',
  Triple = 'Triple',
  TripleWithOne = 'TripleWithOne',
  TripleWithPair = 'TripleWithPair',
  Straight = 'Straight',
  DoubleStraight = 'DoubleStraight',
  TripleStraight = 'TripleStraight',
  Bomb = 'Bomb', // 4+ of same rank
  Rocket = 'Rocket' // 4 Jokers in 4-player 2-deck? Or just two pairs of Jokers.
}

export const getHandType = (cards: Card[]): { type: HandType; power: number } => {
  const sorted = [...cards].sort((a, b) => a.value - b.value);
  const n = cards.length;

  if (n === 0) return { type: HandType.Invalid, power: 0 };

  // Single
  if (n === 1) return { type: HandType.Single, power: sorted[0].value };

  // Pairs and Bombs
  const counts: Record<number, number> = {};
  sorted.forEach(c => counts[c.value] = (counts[c.value] || 0) + 1);
  const countEntries = Object.entries(counts).sort((a, b) => Number(b[0]) - Number(a[0]));

  // Rocket (4 Jokers in 2 decks)
  const jokerCount = sorted.filter(c => c.value >= 16).length;
  if (jokerCount === 4 && n === 4) return { type: HandType.Rocket, power: 999 };

  // Pair
  if (n === 2 && countEntries.length === 1 && countEntries[0][1] === 2) {
    return { type: HandType.Pair, power: sorted[0].value };
  }

  // Triple
  if (n === 3 && countEntries.length === 1 && countEntries[0][1] === 3) {
    return { type: HandType.Triple, power: sorted[0].value };
  }

  // Bomb (4 to 8 of same rank)
  if (countEntries.length === 1 && countEntries[0][1] >= 4) {
    // Power is Rank + (Count * 100) to ensure more cards win
    return { type: HandType.Bomb, power: Number(countEntries[0][0]) + (countEntries[0][1] * 100) };
  }

  // Triple with Single
  if (n === 4) {
    const triple = countEntries.find(e => e[1] === 3);
    if (triple) return { type: HandType.TripleWithOne, power: Number(triple[0]) };
  }

  // Triple with Pair
  if (n === 5) {
    const triple = countEntries.find(e => e[1] === 3);
    const pair = countEntries.find(e => e[1] === 2);
    if (triple && pair) return { type: HandType.TripleWithPair, power: Number(triple[0]) };
  }

  // Straight
  if (n >= 5 && countEntries.length === n) {
    let isStraight = true;
    for (let i = 0; i < n - 1; i++) {
      if (sorted[i + 1].value - sorted[i].value !== 1 || sorted[i+1].value >= 15) {
        isStraight = false;
        break;
      }
    }
    if (isStraight) return { type: HandType.Straight, power: sorted[0].value };
  }

  // DoubleStraight (3+ consecutive pairs, no 2/Jokers)
  if (n >= 6 && n % 2 === 0 && countEntries.length === n / 2 && countEntries.every(e => e[1] === 2)) {
    const vals = countEntries.map(e => Number(e[0])).sort((a, b) => a - b);
    let ok = vals[vals.length - 1] < 15;
    for (let i = 0; ok && i < vals.length - 1; i++) {
      if (vals[i + 1] - vals[i] !== 1) ok = false;
    }
    if (ok) return { type: HandType.DoubleStraight, power: vals[0] };
  }

  // TripleStraight / Airplane (2+ consecutive triples, no 2/Jokers)
  if (n >= 6 && n % 3 === 0 && countEntries.length === n / 3 && countEntries.every(e => e[1] === 3)) {
    const vals = countEntries.map(e => Number(e[0])).sort((a, b) => a - b);
    let ok = vals[vals.length - 1] < 15;
    for (let i = 0; ok && i < vals.length - 1; i++) {
      if (vals[i + 1] - vals[i] !== 1) ok = false;
    }
    if (ok) return { type: HandType.TripleStraight, power: vals[0] };
  }

  return { type: HandType.Invalid, power: 0 };
};

export const canPlay = (selectedCards: Card[], lastMove: Move | null): boolean => {
  const currentHand = getHandType(selectedCards);
  if (currentHand.type === HandType.Invalid) return false;
  if (!lastMove) return true;

  const lastHand = getHandType(lastMove.cards);

  // Rockets beat everything
  if (currentHand.type === HandType.Rocket) return true;
  if (lastHand.type === HandType.Rocket) return false;

  // Bombs beat non-bombs
  if (currentHand.type === HandType.Bomb && lastHand.type !== HandType.Bomb) return true;

  // Same type must have higher power and same length (except bombs)
  if (currentHand.type === lastHand.type) {
    if (currentHand.type === HandType.Bomb) {
      return currentHand.power > lastHand.power;
    }
    return selectedCards.length === lastMove.cards.length && currentHand.power > lastHand.power;
  }

  return false;
};
