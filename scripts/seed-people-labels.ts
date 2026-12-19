// scripts/seed-people-labels.ts
// Gives everyone in the DiscordChatExporter exports a fixed `label` in a people file: the name
// their newest exported message carries, which is the name a training set built from those
// exports used. Run it on a bot's people.json before that bot first runs a version with labels,
// so a fine-tune keeps seeing people by the names it was trained on after they rename. Existing
// labels are kept; people not in the file are added. Prints what it would change unless --write.
// Stop the bot before writing: it rewrites people.json as it sees people, and would overwrite
// the labels with its in-memory copy.
//
//   npx tsx --tsconfig scripts/tsconfig.json scripts/seed-people-labels.ts --people <people.json>
//     [--export "fine tuning/data"] [--write]

import { mkdtempSync, readFileSync, renameSync, writeFileSync } from "fs";
import { tmpdir } from "os";
import path from "path";
import { parseArgs } from "util";

const ROOT = path.resolve(import.meta.dirname, "..");

const { values: args } = parseArgs({
  options: {
    people: { type: "string" },
    export: { type: "string", default: path.join(ROOT, "fine tuning", "data") },
    write: { type: "boolean", default: false },
  },
});
if (!args.people) {
  console.error("--people <people.json> is required");
  process.exit(1);
}
const peopleFile = path.resolve(args.people);
const exportDir = path.resolve(args.export);

// Exports are read with the names they were written with: reading them names people by label
// from ./data/people.json, so the working directory is an empty one with no such file
process.chdir(mkdtempSync(path.join(tmpdir(), "seed-labels-")));
const { readExports } = await import("./lib/exportFiles");

const exports = await readExports(exportDir);
/** Newest name seen for each user ID, with when. */
const newest = new Map<string, { name: string; at: number }>();
const see = (id: string, name: string, at: number): void => {
  const known = newest.get(id);
  if (!known || at >= known.at) newest.set(id, { name, at });
};
for (const e of exports) {
  for (const m of e.messages) {
    const at = Date.parse(m.timestamp);
    if (!m.author.isBot) see(m.author.id, m.author.name, at);
    for (const u of m.mentions ?? []) if (!u.isBot) see(u.id, u.name, at);
  }
}

const raw = JSON.parse(readFileSync(peopleFile, "utf-8")) as Record<string, unknown>;
let labelled = 0;
let added = 0;
let kept = 0;
for (const [id, { name }] of newest) {
  const current = raw[id];
  if (current === undefined) {
    raw[id] = { label: name, username: name, names: [] };
    added++;
    continue;
  }
  if (typeof current !== "object" || current === null || Array.isArray(current)) continue;
  const entry = current as Record<string, unknown>;
  if (typeof entry.label === "string" && entry.label.trim()) {
    kept++;
    continue;
  }
  // Label first, so it reads as the entry's name in the file; set after the spread so a blank
  // label already there can't survive
  const next: Record<string, unknown> = { label: name, ...entry };
  next.label = name;
  raw[id] = next;
  labelled++;
}

console.log(
  `${newest.size} people in the exports: ${labelled} labelled, ${added} added, ${kept} already had a label`,
);
if (args.write) {
  // Temp file and rename, so a crash mid-write never leaves a half-written people file
  const temp = `${peopleFile}.${process.pid}.tmp`;
  writeFileSync(temp, `${JSON.stringify(raw, null, 2)}\n`);
  renameSync(temp, peopleFile);
  console.log(`Wrote ${peopleFile}`);
} else console.log("Dry run; pass --write to save");
