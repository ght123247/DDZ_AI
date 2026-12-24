
import { Card, Move, Role, Player } from '../types';
import { getHandType, HandType, canPlay } from './rules';
import { RANK_VALUES } from '../constants';

/**
 * 评估手牌强度（用于叫分和策略决策）
 */
export const evaluateHandStrength = (cards: Card[]): number => {
  let score = 0;
  const counts: Record<number, number> = {};
  cards.forEach(c => {
    counts[c.value] = (counts[c.value] || 0) + 1;
    // 大牌加分
    if (c.value === RANK_VALUES['2']) score += 4;
    if (c.value === RANK_VALUES['SJ']) score += 7;
    if (c.value === RANK_VALUES['BJ']) score += 9;
  });

  // 炸弹大幅加分
  Object.values(counts).forEach(count => {
    if (count >= 4) score += count * 5;
  });

  return score;
};

/**
 * 寻找所有合法的出牌组合
 */
export const findAllValidMoves = (hand: Card[], lastMove: Move | null): Card[][] => {
  const possible: Card[][] = [];
  
  // 如果是首出，尝试各种组合
  if (!lastMove) {
    // 简单起见，这里列出单张、对子、三带、顺子等
    // 实际生产中这里需要更复杂的组合搜索
    const counts: Record<number, Card[]> = {};
    hand.forEach(c => {
      if (!counts[c.value]) counts[c.value] = [];
      counts[c.value].push(c);
    });

    Object.values(counts).forEach(group => {
      possible.push([group[0]]); // 单张
      if (group.length >= 2) possible.push(group.slice(0, 2)); // 对子
      if (group.length >= 3) possible.push(group.slice(0, 3)); // 三张
      if (group.length >= 4) possible.push(group); // 炸弹
    });
    
    return possible;
  }

  // 如果是跟牌，寻找能压死 lastMove 的牌
  const n = lastMove.cards.length;
  const lastType = getHandType(lastMove.cards).type;
  
  // 1. 寻找同类型
  const combinations = getCombinationsOfSize(hand, n);
  combinations.forEach(combo => {
    if (canPlay(combo, lastMove)) {
      possible.push(combo);
    }
  });

  // 2. 寻找炸弹 (如果有炸弹，随时可以压)
  const counts: Record<number, Card[]> = {};
  hand.forEach(c => {
    if (!counts[c.value]) counts[c.value] = [];
    counts[c.value].push(c);
  });
  Object.values(counts).forEach(group => {
    if (group.length >= 4) {
      if (canPlay(group, lastMove)) possible.push(group);
    }
  });

  return possible;
};

// 辅助函数：获取指定张数的所有组合（简化版，仅搜索点数一致的）
const getCombinationsOfSize = (cards: Card[], size: number): Card[][] => {
  const result: Card[][] = [];
  const counts: Record<number, Card[]> = {};
  cards.forEach(c => {
    if (!counts[c.value]) counts[c.value] = [];
    counts[c.value].push(c);
  });

  Object.values(counts).forEach(group => {
    if (group.length >= size) {
      // 简单取前 size 张
      result.push(group.slice(0, size));
    }
  });
  return result;
};

/**
 * AI 选择最佳出牌
 */
export const chooseBestMove = (hand: Card[], lastMove: Move | null, role: Role | null): Card[] | null => {
  const validMoves = findAllValidMoves(hand, lastMove);
  if (validMoves.length === 0) return null;

  // 策略：
  // 1. 如果是首出 (lastMove 为空)，优先出最小的散牌组（如单张或对子）
  if (!lastMove) {
    return validMoves.sort((a, b) => a[0].value - b[0].value)[0];
  }

  // 2. 如果是跟牌
  // 农民策略：如果当前上家也是农民且压了地主，且自己手牌不多，可能选择过牌
  // 这里简化为：尽量用最小的合法牌去压
  const sortedMoves = validMoves.sort((a, b) => {
    const typeA = getHandType(a).type;
    const typeB = getHandType(b).type;
    // 非炸弹优先
    if (typeA !== HandType.Bomb && typeB === HandType.Bomb) return -1;
    if (typeA === HandType.Bomb && typeB !== HandType.Bomb) return 1;
    return a[0].value - b[0].value;
  });

  // 如果只需要用炸弹才能压，且对方不是地主，或者自己手牌还很多，可能选择不出
  const best = sortedMoves[0];
  if (getHandType(best).type === HandType.Bomb && hand.length > 10) {
      return null; // 还没到关键时刻，省着点炸弹
  }

  return best;
};
