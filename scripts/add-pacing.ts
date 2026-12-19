// scripts/add-pacing.ts
// Measures how the cloned person paces their messages and writes it into an existing
// persona.json as "pacing", without rebuilding the rest of the persona. Both persona and
// finetune mode read it to send a reply's lines at that person's speed. Prints the result
// unless --write.
//
//   npx tsx --tsconfig scripts/tsconfig.json scripts/add-pacing.ts --persona <persona.json>
//     [--export "fine tuning/data"] [--write]

import type { Pacing } from "@/types/persona";
import { readFileSync, writeFileSync } from "fs";
import path from "path";
import { parseArgs } from "util";
import { readExports } from "./lib/exportFiles";
import { measurePacing } from "./lib/pacing";

const ROOT = path.resolve(import.meta.dirname, "..");

const { values: args } = parseArgs({
  options: {
    persona: { type: "string" },
    export: { type: "string", default: path.join(ROOT, "fine tuning", "data") },
    write: { type: "boolean", default: false },
  },
});
if (!args.persona) {
  console.error("--persona <persona.json> is required");
  process.exit(1);
}
const personaFile = path.resolve(args.persona);
const persona = JSON.parse(readFileSync(personaFile, "utf-8")) as Record<string, unknown>;
const cloneId = typeof persona.cloneUserId === "string" ? persona.cloneUserId : "";
if (!/^\d+$/.test(cloneId)) {
  console.error(`${personaFile} has no cloneUserId`);
  process.exit(1);
}

const pacing = measurePacing(await readExports(path.resolve(args.export)), cloneId);
if (!pacing) {
  console.error("Too few of their messages in the exports to measure pacing");
  process.exit(1);
}
console.log(pacingText(pacing));
if (args.write) {
  writeFileSync(personaFile, `${JSON.stringify({ ...persona, pacing }, null, 2)}\n`);
  console.log(`Wrote ${personaFile}`);
} else console.log("Dry run; pass --write to save");

/**
 * A short summary of measured pacing: the median of each band and of the answer delay.
 * @param p - The pacing.
 * @returns One line per measurement.
 */
function pacingText(p: Pacing): string {
  const median = (d: number[]): string => `${d[4]}s`;
  return [
    ...p.gaps.map(
      (b) =>
        `Gap before a burst line ${b.upTo === null ? "longer" : `up to ${b.upTo} chars`}: median ${median(b.deciles)} (${b.n})`,
    ),
    `Answer delay: median ${median(p.answer.deciles)} (${p.answer.n})`,
  ].join("\n");
}
