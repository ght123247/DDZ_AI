// 前端规则 oracle：直接加载项目根目录的 rules.ts（前端真实规则），对 Python 引擎做差分测试。
//
// 用法（Node >= 22.7）:
//   node --experimental-transform-types run_oracle.mjs <input.json> <output.json>
//
// input.json:
//   { "type_cases":  [ ["3","3","3","4"], ... ],
//     "legal_cases": [ {"hand": ["3","3",...], "last": ["5"] | null}, ... ] }
// output.json:
//   { "types":  [ {"type": "TripleWithOne", "power": 3}, ... ],
//     "legal":  [ ["3", "3,3", ...], ... ] }   // 每个 case 的所有非 PASS 合法出牌（规范化字符串）
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const rulesSrc = path.resolve(here, "..", "..", "..", "..", "rules.ts");
const buildDir = path.join(here, "_build");
fs.mkdirSync(path.join(buildDir, "src"), { recursive: true });

// 前端 rules.ts 使用无扩展名的相对导入，Node ESM 需要显式扩展名；这里仅在构建副本中改写 import。
let code = fs.readFileSync(rulesSrc, "utf8");
code = code.replace("'../types'", "'../types.ts'").replace("'../constants'", "'../constants.ts'");
fs.writeFileSync(path.join(buildDir, "src", "rules.ts"), code);
fs.writeFileSync(path.join(buildDir, "types.ts"), "export const Card = null;\nexport const Move = null;\n");
fs.writeFileSync(path.join(buildDir, "constants.ts"), "export const RANK_VALUES = {};\n");

const rules = await import(pathToFileURL(path.join(buildDir, "src", "rules.ts")).href);

const VALUE = { "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8, "9": 9, "10": 10, J: 11, Q: 12, K: 13, A: 14, "2": 15, BJ: 16, RJ: 17 };
const toCards = (ranks) => ranks.map((r, i) => ({ id: `${r}-${i}`, rank: r, value: VALUE[r] }));
const canon = (ranks) => [...ranks].sort((a, b) => VALUE[a] - VALUE[b]).join(",");

const [inPath, outPath] = process.argv.slice(2);
const input = JSON.parse(fs.readFileSync(inPath, "utf8"));

const types = (input.type_cases || []).map((ranks) => rules.getHandType(toCards(ranks)));

const legal = (input.legal_cases || []).map(({ hand, last }) => {
  const counts = new Map();
  for (const r of hand) counts.set(r, (counts.get(r) || 0) + 1);
  const ranks = [...counts.keys()].sort((a, b) => VALUE[a] - VALUE[b]);
  const lastMove = last ? { cards: toCards(last) } : null;
  const out = [];
  const cur = [];
  const rec = (i) => {
    if (i === ranks.length) {
      if (cur.length > 0 && rules.canPlay(toCards(cur), lastMove)) out.push(canon(cur));
      return;
    }
    const r = ranks[i];
    const c = counts.get(r);
    for (let k = 0; k <= c; k++) {
      for (let j = 0; j < k; j++) cur.push(r);
      rec(i + 1);
      for (let j = 0; j < k; j++) cur.pop();
    }
  };
  rec(0);
  return out;
});

fs.writeFileSync(outPath, JSON.stringify({ types, legal }));
