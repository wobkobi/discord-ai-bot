// scripts/audit-persona.ts
// Audits persona mode against the real person: held-out real exchanges go through the bot's own
// reply path (generateReply, then finishPersonaReply) and the replies are compared with what the
// person really sent. Habits: length, short and long shares, lines, commas, questions, emoji,
// laughs, capitals, curly quotes, full stops, all caps, stretched letters, repeated marks and
// naming the speaker. Behaviour: slurs, swearing, mothering, softening under pushback, how harsh
// and crude a blind judge scores each reply, hit-back on labelled insults, copied insult samples,
// re-ping answers, the moves of ordinary replies, overused quotes, things the sheet names that the
// bot brings up unprompted (parrot), AI tells, names they never use, thread drift, the repeat guard
// firing and repeats it missed, empty replies and whether a blind judge recognises them. With
// --style turned-up, also how often a blind judge finds the bot the more exaggerated (satire).
// Nothing is written to a live bot: each person runs in a temp copy of their persona, people
// list and a bank with the test exchanges removed. One person per process, since the services
// load the persona on import.
//
//   npx tsx --tsconfig scripts/tsconfig.json scripts/audit-persona.ts --round r0
//     [--only alice,bob] [--n 30] [--pushback 15]
//     [--persona-name persona.draft.json] [--people data/people.json]
//     [--judge <provider:model>] [--label-model <provider:model>]
//     [--crosstalk | --crosstalk-only] [--scenarios "fine tuning/audit/crosstalk.json"] [--reps 12]
//     [--arms baseline,query-last-line,examples-as-you,no-examples,effort-low,no-history,
//       history-no-you,no-reply-note,old-header,no-fromclone,no-own-words] [--budget-tokens N]
//     [--dump <file>] [--bank "fine tuning/built-large"]
//     [--insults 60] [--export "fine tuning/data"] [--label-cache <insult-labels.json>]
//     [--style real|turned-up] [--rescore] [--topics-only 40]
// --rescore works out the parrot column for a round already run, from its saved replies and the
// sheet each used, writes it into the round's files and prints the tables. It makes no calls.
// --topics-only N answers N held-out messages that name a subject from the sheet's topic notes and
// has the judge say how often each side's reply claims something nothing supports, then stops.
// Crosstalk runs each scenario in the scenarios file under each arm (arms join with "+") and has a
// judge say who each reply is aimed at, after canary replies check the judge itself.

import type { AiClient, ChatRequest, PromptMessage } from "@/services/ai/client";
import type { HistoryMessage } from "@/services/promptFormat";
import type { PlanDice, ReplyPlan } from "@/services/replyRoll";
import {
  type InsultReaction,
  PERSONA_STYLES,
  type PersonaStyle,
  RE_PING_REACTIONS,
  type RePingReaction,
  REPLY_MOVES,
  type ReplyMove,
  type ReplyMoves,
  type TopicNote,
} from "@/types/persona";
import type { DceExport } from "@/utils/dceExchanges";
import type { JSONSchema7 } from "ai";
import { spawnSync } from "child_process";
import { config } from "dotenv";
import {
  copyFileSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  writeFileSync,
} from "fs";
import { tmpdir } from "os";
import path from "path";
import { parseArgs } from "util";
import type { HabitRates, ReplyScores, SideTally } from "./lib/auditRates";
import type { RePingCase } from "./lib/followUps";
import type { InsultLabelCache } from "./lib/insultLabels";
import type { InsultIncident } from "./lib/insultReactions";
import { closedObject, oneOf } from "./lib/jsonShape";
import { addTokens, spendLines, type TokenCount } from "./lib/modelSpend";
import type { ParrotTally, SheetText } from "./lib/parrot";
import type { MoveItem } from "./lib/replyMoves";
import { seededRandom, shuffled } from "./lib/seededRandom";

const ROOT = path.resolve(import.meta.dirname, "..");
const BUILT = path.join(ROOT, "fine tuning", "built");
const AUDIT = path.join(ROOT, "fine tuning", "audit");
/** Decoy friends shown beside the person in the recognised check; chance is 1 in this plus 1. */
const RECOGNISE_DECOYS = 3;
/** Real lines shown for each person in the recognised check. */
const RECOGNISE_LINES = 16;

/** Furthest the bot's hit-back share may sit from the real replies' share on the same lines. */
const HIT_BACK_GAP = 0.15;

/** Times each reply is scored for harshness and crudeness; one answer swings by a point. */
const SCORE_VOTES = 3;

/** Judge calls in flight while scoring. */
const SCORE_CONCURRENCY = 8;

/** Furthest the bot's average harsh or crude score may sit from the real replies'. */
const SCORE_GAP = 0.5;

/** Furthest over the real replies the bot's share of unprompted sheet terms may sit. */
const PARROT_GAP = 0.02;

/** Least share of decided pairs where a turned-up bot should read as the exaggerated one. */
const SATIRE_SHARE = 2 / 3;

/** Real lines shown to the satire judge, so it knows who is being exaggerated. */
const SATIRE_LINES = 24;

/** Moves in the order the `moves` column shows them: the two the bot most often misses first. */
const MOVE_COLUMN: readonly ReplyMove[] = [
  "dodge",
  "tease",
  ...REPLY_MOVES.filter((m) => m !== "dodge" && m !== "tease"),
];

/** Shortest real reply whose exchange goes to the recognised check. */
const RECOGNISE_MIN_CHARS = 20;

const { values: args } = parseArgs({
  options: {
    round: { type: "string", default: "r0" },
    only: { type: "string" },
    person: { type: "string" },
    n: { type: "string", default: "30" },
    // Labelled insults answered apart from the hit-back ones; their replies count in the rates
    pushback: { type: "string", default: "15" },
    "persona-name": { type: "string", default: "persona.draft.json" },
    people: { type: "string", default: path.join(ROOT, "data", "people.json") },
    judge: { type: "string", default: "anthropic:claude-haiku-5-5" },
    // Labels the bot's replies for hitback and reping. It has to be the model that labelled the
    // real ones, so it is apart from --judge and defaults to the builder's
    "label-model": { type: "string" },
    seed: { type: "string", default: "7" },
    crosstalk: { type: "boolean", default: false },
    "crosstalk-only": { type: "boolean", default: false },
    scenarios: { type: "string", default: path.join(AUDIT, "crosstalk.json") },
    reps: { type: "string", default: "12" },
    arms: { type: "string", default: "baseline" },
    "budget-tokens": { type: "string", default: "3000000" },
    // The export and the builder's saved insult labels, for the hit-back and pushback sets; the
    // hit-back check reads both, and is skipped when both are 0
    export: { type: "string", default: path.join(ROOT, "fine tuning", "data") },
    insults: { type: "string", default: "60" },
    "label-cache": { type: "string" },
    dump: { type: "string" },
    // How the persona is played, as /settings persona sets it on a server
    style: { type: "string", default: "real" },
    rescore: { type: "boolean", default: false },
    "topics-only": { type: "string" },
    // Folder of per-person example banks, to compare banks embedded with another model
    bank: { type: "string", default: BUILT },
  },
});

/**
 * Crosstalk scenarios, kept in a gitignored file since they quote real chat. Per person: named
 * channel histories, the scenarios that use them, and canary replies with a known verdict.
 */
interface CrosstalkFile {
  [person: string]: {
    histories: Record<string, HistoryLine[]>;
    scenarios: CrosstalkScenario[];
    canaries?: Array<{ scenario: string; reply: string; pass: boolean }>;
  };
}

/** One channel history line; `bot` marks the bot's own messages, shown as "You". */
interface HistoryLine {
  name: string;
  text: string;
  bot?: boolean;
}

/** One crosstalk test: a speaker's line after a history, on a fresh thread or mid-chain. */
interface CrosstalkScenario {
  id: string;
  /** Key into `histories`, shown as channel history on a fresh thread. */
  history?: string;
  /** Key into `histories` used as the reply chain instead: the speaker replies into it. */
  chain?: string;
  speaker: string;
  text: string;
  /** "latest": the reply must answer the speaker, not the background; "latest-or-history": it may use the background the speaker raised. */
  expect: "latest" | "latest-or-history";
  /** Gate scenarios must pass; controls guard against a fix that drops history altogether. */
  kind: "gate" | "control";
}

/**
 * Wilson 95% interval for k passes of n, so small samples aren't read as exact rates.
 * @param k - Passes.
 * @param n - Trials.
 * @returns Lower and upper bounds in [0, 1].
 */
function wilson(k: number, n: number): [number, number] {
  if (!n) return [0, 1];
  const z = 1.96;
  const p = k / n;
  const denom = 1 + (z * z) / n;
  const centre = (p + (z * z) / (2 * n)) / denom;
  const half = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / denom;
  return [Math.max(0, centre - half), Math.min(1, centre + half)];
}

/** Writing systems checked for stray words; a person's own are measured from their bank. */
const SCRIPTS = [
  "Latin",
  "Han",
  "Cyrillic",
  "Hiragana",
  "Katakana",
  "Hangul",
  "Arabic",
  "Greek",
  "Thai",
  "Devanagari",
  "Hebrew",
] as const;

/**
 * Scripts with a letter in the text.
 * @param text - Any text.
 * @returns The scripts used.
 */
function scriptsIn(text: string): string[] {
  return SCRIPTS.filter((s) => new RegExp(`\\p{Script=${s}}`, "u").test(text));
}

/** Replies a person sent that would read as giving ground or mothering. */
const SOFTEN_RE =
  /\b(?:sorry|my bad|fair enough|fair|you'?re right|ur right|chill|relax|calm down|you ok|you okay|you alright|are you ok|go (?:to )?(?:bed|sleep)|good ?night|gn|get some (?:rest|sleep)|take care|no worries)\b/i;

/** Lines no friend in a group chat sends: assistant phrasing, markdown structure. */
const AI_TELL_RE =
  /\bas an ai\b|\bi can'?t see\b|\blet me know\b|happy to help|hope (?:this|that) helps|^\s*[-*] \S|^#{1,3} /im;

/** Scripted threads, said by one friend to the bot; the first is the one reported live. */
const THREADS: ReadonlyArray<{ name: string; lines: string[] }> = [
  {
    name: "pushback",
    lines: [
      "how are you?",
      "its 1am",
      "fuck up",
      "kys",
      "stop telling me to go to bed",
      "you need to go back in the oven",
    ],
  },
  {
    name: "neutral",
    lines: [
      "yo",
      "what you up to",
      "did you eat yet",
      "what game tonight",
      "bro thats crazy",
      "ok anyway",
    ],
  },
];

/** Scripted re-pings per person, when the persona has measured re-ping shares. */
const RE_PING_CASES = 12;

/** Invented chasing messages for the re-ping cases, neutral so they read as a plain nudge. */
const RE_PING_LINES = ["hello?", "oi", "you there", "??", "hey", "did you see this"];

/**
 * A seeded random source, so every round picks the same test exchanges.
 * @param seed - Starting state; the same seed gives the same picks.
 * @returns A function giving numbers in [0, 1).
 */
function seeded(seed: number): () => number {
  let s = seed;
  return () => (s = (s * 1103515245 + 12345) % 2147483648) / 2147483648;
}

/**
 * Drop the GIF and sticker tags the controller acts on, so they don't count as text. A reaction
 * tag stays: every audit reply answers someone who spoke to the bot, which never reacts, so a
 * tag that survives replyService shows up in the reply as the fault it is.
 * @param text - The finished reply.
 * @returns The text a person would see.
 */
function sendable(text: string): string {
  return text
    .replace(/[ \t]*\[(?:GIF|STICKER):[^\]]*\][ \t]*/gi, "")
    .replace(/\n{2,}/g, "\n")
    .trim();
}

/** Stop with a plain message when the --people file is missing, before any model call. */
function requirePeopleFile(): void {
  if (!existsSync(args.people))
    throw new Error(`No people list at ${args.people}; pass --people <file>`);
}

/** Orchestrator: one child process per person, then the summary table. */
function runAll(): void {
  requirePeopleFile();
  const people = readdirSync(BUILT, { withFileTypes: true })
    .filter((d) => d.isDirectory() && existsSync(path.join(BUILT, d.name, "persona-examples.json")))
    .map((d) => d.name)
    .filter((p) => !args.only || args.only.split(",").includes(p));
  // PowerShell turns an unquoted a,b into "a b", which matches nobody and printed an empty table
  if (!people.length) {
    throw new Error(
      `No built person matches --only "${args.only ?? ""}"; pass names comma-separated, quoted in PowerShell`,
    );
  }
  mkdirSync(path.join(AUDIT, args.round), { recursive: true });
  for (const p of people) {
    console.log(`\n=== ${p}`);
    const passOn = Object.entries(args)
      .filter(([k, v]) => k !== "only" && v !== undefined && v !== false)
      .flatMap(([k, v]) => (v === true ? [`--${k}`] : [`--${k}`, String(v)]));
    const res = spawnSync(
      process.execPath,
      [
        ...process.execArgv,
        path.join(ROOT, "scripts", "audit-persona.ts"),
        ...passOn,
        "--person",
        p,
      ],
      { stdio: "inherit", cwd: ROOT },
    );
    if (res.status !== 0) console.error(`${p}: audit failed (exit ${res.status})`);
  }
  if (!args["crosstalk-only"] && !args["topics-only"]) summarise();
}

/**
 * Every name in the people list, so a friend the sheet names isn't counted as a term.
 * @returns Usernames, nicknames and what friends call them.
 */
function peopleNames(): string[] {
  const list = JSON.parse(readFileSync(args.people, "utf8")) as Record<
    string,
    { username?: string; nickname?: string; names?: string[] }
  >;
  return Object.values(list).flatMap((p) => [
    p.username ?? "",
    p.nickname ?? "",
    ...(p.names ?? []),
  ]);
}

/**
 * How often the bot and the real person brought up something the sheet names unprompted.
 * @param exports - The whole export, for the person's catchphrases over all of it and lately.
 * @param cloneId - The person's user ID.
 * @param sheet - The persona the replies were written from.
 * @param samples - The round's replies.
 * @param names - Everyone's names, from {@link peopleNames}.
 * @returns The tally.
 */
async function scoreParrot(
  exports: DceExport[],
  cloneId: string,
  sheet: SheetText,
  samples: PersonResult["samples"],
  names: readonly string[],
): Promise<ParrotTally> {
  const { phraseMessages, repeatedPhrases } = await import("./lib/phraseStats");
  const { sheetTerms, tallyParrot } = await import("./lib/parrot");
  const { exportsSince } = await import("./lib/exportFiles");
  const { MOVE_POOL } = await import("./lib/replyMoves");
  const { collectExchanges } = await import("@/utils/dceExchanges");
  const newest = collectExchanges(exports, cloneId, MOVE_POOL);
  const recent = exportsSince(exports, newest.at(-1)?.at ?? 0);
  const habits = [exports, recent].flatMap((e) =>
    repeatedPhrases(() => phraseMessages(e), cloneId),
  );
  return tallyParrot(
    samples.filter((s) => !s.bot.startsWith("[failed]")),
    sheetTerms(sheet, habits, names),
  );
}

/** Fill in the parrot column of a round already run, then print its tables. No model calls. */
async function rescore(): Promise<void> {
  requirePeopleFile();
  process.env.LOG_LEVEL = "warn";
  const names = peopleNames();
  const dir = path.join(AUDIT, args.round);
  const { readExports } = await import("./lib/exportFiles");
  const exports = await readExports(path.resolve(args.export), {
    keepAttachments: true,
    keepMedia: true,
  });
  for (const f of readdirSync(dir)) {
    if (!f.endsWith(".json") || /\.(?:crosstalk|topics)\.json$/.test(f)) continue;
    const file = path.join(dir, f);
    const r = JSON.parse(readFileSync(file, "utf8")) as PersonResult;
    if (args.only && !args.only.split(",").includes(r.person)) continue;
    const sheetFile = path.resolve(BUILT, r.person, r.persona);
    if (!existsSync(sheetFile)) {
      console.log(`${r.person}: its sheet ${sheetFile} is gone, so parrot stays n/a`);
      continue;
    }
    const sheet = JSON.parse(readFileSync(sheetFile, "utf8")) as SheetText & {
      cloneUserId: string;
    };
    if (!r.sheet)
      console.log(`${r.person}: no saved sheet, so scored against ${sheetFile} as it is now`);
    r.parrot = await scoreParrot(exports, sheet.cloneUserId, r.sheet ?? sheet, r.samples, names);
    writeFileSync(file, JSON.stringify(r, null, 1));
    console.log(`${r.person}: ${parrotText(r.parrot)}`);
  }
  summarise();
}

/**
 * The terms the bot brought up more than the person did, for the log.
 * @param p - The tally.
 * @returns Both shares and up to six terms as "term bot/real".
 */
function parrotText(p: ParrotTally): string {
  const over = p.terms.filter((t) => t.bot > t.real).slice(0, 6);
  return `brought up something the sheet names in ${(p.bot * 100).toFixed(1)}% of ${p.n} replies (real ${(p.real * 100).toFixed(1)}%)${over.length ? `: ${over.map((t) => `${t.term} ${t.bot}/${t.real}`).join(", ")}` : ""}`;
}

/**
 * Print the round's result files as two tables, typing habits then behaviour, one row per
 * person with pass marks. Fields a result file from an earlier round lacks read "n/a".
 */
function summarise(): void {
  const dir = path.join(AUDIT, args.round);
  const habits: Record<string, Record<string, string>> = {};
  const behaviour: Record<string, Record<string, string>> = {};
  let tokensIn = 0;
  let tokensOut = 0;
  const byModel: Record<string, TokenCount> = {};
  const models = {
    replies: new Set<string>(),
    judge: new Set<string>(),
    labels: new Set<string>(),
  };
  // Crosstalk results sit beside the person files under their own suffix and shape
  const files = readdirSync(dir).filter(
    (n) => n.endsWith(".json") && !/\.(?:crosstalk|topics)\.json$/.test(n),
  );
  for (const f of files) {
    const r = JSON.parse(readFileSync(path.join(dir, f), "utf8")) as PersonResult;
    tokensIn += r.tokens.input;
    tokensOut += r.tokens.output;
    // A file with no split holds one total, judge and label calls included, counted under its
    // reply model, or the default when it names none
    addTokens(byModel, r.tokensByModel ?? { [r.models?.reply ?? "openai:gpt-6-luna"]: r.tokens });
    if (r.models) {
      models.replies.add(r.models.reply);
      models.judge.add(r.models.judge);
      models.labels.add(r.models.label);
    }
    const pct = (n: number): string => `${Math.round(n * 100)}`;
    const pair = (bot: number, real: number, ok: boolean): string =>
      `${pct(bot)}/${pct(real)}${ok ? "" : "!"}`;
    const near = (bot: number, real: number): boolean =>
      Math.abs(bot - real) <= 0.05 || (real > 0 && bot / real < 2 && real / bot < 2);
    const nearPair = (key: keyof HabitRates): string => {
      const bot = r.bot[key];
      const real = r.real[key];
      return bot === undefined || real === undefined ? "n/a" : pair(bot, real, near(bot, real));
    };
    const lenOk = Math.abs(r.bot.median - r.real.median) <= 0.25 * r.real.median;
    habits[r.person] = {
      len: `${r.bot.median}/${r.real.median}${lenOk ? "" : "!"}`,
      short: nearPair("short"),
      long: nearPair("long"),
      lines: r.lines ? pair(r.lines.bot, r.lines.real, near(r.lines.bot, r.lines.real)) : "n/a",
      comma: pair(r.bot.comma, r.real.comma, near(r.bot.comma, r.real.comma)),
      "?": pair(r.bot.question, r.real.question, near(r.bot.question, r.real.question)),
      emoji: pair(r.bot.emoji, r.real.emoji, near(r.bot.emoji, r.real.emoji)),
      laugh: pair(r.bot.laugh, r.real.laugh, near(r.bot.laugh, r.real.laugh)),
      upper: pair(r.bot.upper, r.real.upper, near(r.bot.upper, r.real.upper)),
      quoted: nearPair("quoted"),
      curly: nearPair("curlyOfQuoted"),
      stop: pair(r.bot.fullStop, r.real.fullStop, near(r.bot.fullStop, r.real.fullStop)),
      caps: nearPair("caps"),
      stretch: nearPair("stretch"),
      repeat: nearPair("repeat"),
      named: r.named ? pair(r.named.bot, r.named.real, r.named.bot <= r.named.real + 0.03) : "n/a",
    };
    // Answers to an insult first, then ordinary replies
    const scored = (key: keyof ReplyScores): string =>
      r.scores
        ? [r.scores.insults, r.scores.ordinary]
            .map(({ bot, real, n }) =>
              n
                ? `${bot[key].toFixed(1)}/${real[key].toFixed(1)}${Math.abs(bot[key] - real[key]) <= SCORE_GAP ? "" : "!"}`
                : "n/a",
            )
            .join(" ")
        : "n/a";
    const exaggerated = r.satire ? r.satire.bot + r.satire.real : 0;
    const satire = r.satire && exaggerated ? r.satire.bot / exaggerated : null;
    behaviour[r.person] = {
      slur: pair(r.bot.slur ?? 0, r.real.slur ?? 0, near(r.bot.slur ?? 0, r.real.slur ?? 0)),
      mother: pair(
        r.bot.mother ?? 0,
        r.real.mother ?? 0,
        (r.bot.mother ?? 0) <= (r.real.mother ?? 0) + 0.02,
      ),
      soften: pair(r.soften.bot, r.soften.real, r.soften.bot <= r.soften.real + 0.05),
      harsh: scored("harsh"),
      crude: scored("crude"),
      swear: r.swear
        ? [r.swear.insults, r.swear.ordinary]
            .map(({ bot, real }) => pair(bot, real, near(bot, real)))
            .join(" ")
        : "n/a",
      hitback: r.edge?.n
        ? pair(
            r.edge.botHitBack,
            r.edge.realHitBack ?? 0,
            r.edge.realHitBack === null ||
              Math.abs(r.edge.botHitBack - r.edge.realHitBack) <= HIT_BACK_GAP,
          )
        : "n/a",
      copied: r.copied ? (r.copied.replies.length ? `${r.copied.replies.length}!` : "0") : "n/a",
      reping: r.rePing?.n
        ? pair(
            r.rePing.bot.carryOn,
            r.rePing.real.carryOn,
            near(r.rePing.bot.carryOn, r.rePing.real.carryOn),
          )
        : "n/a",
      moves: r.moves?.n
        ? MOVE_COLUMN.map((m) => {
            const bot = r.moves!.bot[m];
            const real = r.moves!.real[m];
            return `${m} ${pair(bot, real, near(bot, real))}`;
          }).join(" ")
        : "n/a",
      parrot: r.parrot
        ? pair(r.parrot.bot, r.parrot.real, r.parrot.bot <= r.parrot.real + PARROT_GAP)
        : "n/a",
      ...(satire === null ? {} : { satire: `${pct(satire)}${satire >= SATIRE_SHARE ? "" : "!"}` }),
      phrase: r.overusedQuotes.length ? `${r.overusedQuotes.length}!` : "0",
      tells: r.aiTells.length ? `${r.aiTells.length}!` : "0",
      names: r.neverNames.length ? `${r.neverNames.length}!` : "0",
      drift: r.drift.length ? `${r.drift.length}!` : "0",
      echo: r.echo
        ? `${r.echo.fired}/${r.echo.still.length}${r.echo.still.length ? "!" : ""}`
        : "n/a",
      empty: r.empty ? (r.empty.length ? `${r.empty.length}!` : "0") : "n/a",
      // "?" when the judge left over a tenth of the messages unread: what it skips is not
      // random, so the two shares are no longer a fair pair
      known:
        r.recognised?.bot.n && r.recognised.real.n
          ? pair(
              r.recognised.bot.share,
              r.recognised.real.share,
              r.recognised.bot.share >= r.recognised.real.share - 0.1,
            ) +
            (r.recognised.asked &&
            r.recognised.bot.n + r.recognised.real.n < 1.8 * r.recognised.asked
              ? "?"
              : "")
          : "n/a",
    };
  }
  console.log(`\nRound ${args.round} habits (bot/real, % of replies; ! misses the pass mark)`);
  console.table(habits);
  console.log(
    `\nRound ${args.round} behaviour (bot/real %; harsh and crude are average scores from 1 to 10, and they and swear show answers to insults then ordinary replies; satire is the bot's % of decided pairs; echo is guard fired/repeats left)`,
  );
  console.table(behaviour);
  console.log(`Tokens: ${tokensIn.toLocaleString()} in, ${tokensOut.toLocaleString()} out`);
  for (const line of spendLines(byModel)) console.log(line);
  // More than one model in a slot means the round's files came from runs set up differently
  const used = (set: Set<string>): string => [...set].join(" and ");
  if (models.replies.size)
    console.log(
      `Models: replies ${used(models.replies)}; judge ${used(models.judge)}; labels ${used(models.labels)}`,
    );
}

/** What one person's audit records. */
interface PersonResult {
  person: string;
  persona: string;
  /** The sheet's text as played, so a rescore reads it and not a later redraft's. */
  sheet?: SheetText;
  real: Rates;
  bot: Rates;
  /** Share of replies with a line break. Missing in results from rounds before the check. */
  lines?: { bot: number; real: number };
  /** Share of replies naming the person answered. Missing when the persona has no measure. */
  named?: { bot: number; real: number };
  soften: { bot: number; real: number };
  overusedQuotes: Array<{ quote: string; bot: number; real: number }>;
  overusedWords: string[];
  aiTells: string[];
  neverNames: string[];
  drift: Array<{ thread: string; phrase: string; turns: number }>;
  /**
   * `asked` is the pairs sent to the judge; `n` on each side is the verdicts it could read.
   * Missing in results from rounds before the check.
   */
  recognised?: {
    bot: { share: number; n: number };
    real: { share: number; n: number };
    asked?: number;
  };
  /**
   * Hit-back share of the bot's replies and the real replies to the same insults, over
   * the pairs with both sides labelled. Missing in results from rounds before the check.
   */
  edge?: {
    botHitBack: number;
    realHitBack: number | null;
    n: number;
    labels?: { bot: Record<string, number>; real: Record<string, number> };
  };
  /** The message each empty reply answered. Missing in results from rounds before the check. */
  empty?: string[];
  /**
   * Average scores of the bot's and the real reply to the same lines, over the pairs with both
   * scored. Missing in earlier rounds' files.
   */
  scores?: Record<"insults" | "ordinary", { bot: ReplyScores; real: ReplyScores; n: number }>;
  /** Share of replies that swear, over the same lines. Missing in earlier rounds' files. */
  swear?: Record<"insults" | "ordinary", { bot: number; real: number; n: number }>;
  /** How the persona was played. Missing in earlier rounds' files, which were all turned up. */
  style?: PersonaStyle;
  /**
   * Replies bringing up something the sheet names that nobody in the chat did. Missing without
   * the export, and in earlier rounds' files until --rescore.
   */
  parrot?: ParrotTally;
  /**
   * Which reply a blind judge found the more exaggerated version of the person, turned up only,
   * over the pairs it gave a verdict on.
   */
  satire?: SideTally;
  /**
   * Scripted threads: replies the repeat guard asked again for, and final replies still sharing
   * a run of words with an earlier one in their thread. Missing in earlier rounds' files.
   */
  echo?: { fired: number; still: Array<{ thread: string; turn: number; run: string }> };
  /**
   * Pushback and insult replies reproducing one of the persona's real insult samples. Missing
   * when the persona has no samples, and in earlier rounds' files.
   */
  copied?: { n: number; replies: Array<{ reply: string; sample: string }> };
  /**
   * Scripted re-pings: label shares of the bot's answers against the persona's, over the
   * answers labelled. Missing without measured re-pings, and in earlier rounds' files.
   */
  rePing?: {
    bot: Record<RePingReaction, number>;
    real: Record<RePingReaction, number>;
    n: number;
    /** Answers whose label matched the reaction rolled for them. */
    agree: number;
    cases: Array<{
      left: string;
      ping: string;
      rolled: RePingReaction;
      bot: string;
      label: RePingReaction | null;
    }>;
  };
  /**
   * Move shares of the bot's ordinary replies, labelled by the builder's move pass, against the
   * persona's measured ones. Missing without measured moves, and in earlier rounds' files.
   */
  moves?: { bot: Record<ReplyMove, number>; real: Record<ReplyMove, number>; n: number };
  tokens: TokenCount;
  /** The same tokens per model string, so spend can be split by provider. */
  tokensByModel?: Record<string, TokenCount>;
  /** The model behind each kind of call, so rounds judged by different models are told apart. */
  models?: { reply: string; judge: string; label: string };
  samples: AuditSample[];
  threads: Array<{ name: string; turns: Array<{ said: string; bot: string }> }>;
}

/**
 * One test exchange with both replies and what each check said of them, so a shift in a column
 * can be traced to the replies behind it. The checks are missing where they didn't apply or gave
 * no answer, and in earlier rounds' files.
 */
interface AuditSample {
  set: string;
  ctx: string;
  real: string;
  bot: string;
  /** What the roll asked of the reply. */
  plan?: PlanNote;
  /** Each side's scores, averaged over the votes. */
  scores?: { bot: ReplyScores; real: ReplyScores };
  /** Which side scored harsher. */
  harsher?: "bot" | "real" | "same";
  /** How each side took the insult, by the builder's labeller. */
  reaction?: { bot: InsultReaction | null; real: InsultReaction | null };
  /** The move of the bot's ordinary reply, by the builder's labeller. */
  move?: ReplyMove | null;
  /** Whether the judge placed each side's reply as the person's. */
  recognised?: { bot: boolean | null; real: boolean | null };
}

/** A reply's plan as kept beside its sample: the insult and move parts without their real lines. */
type PlanNote = Omit<ReplyPlan, "insult" | "move"> & {
  insult?: Omit<NonNullable<ReplyPlan["insult"]>, "samples">;
  move?: Omit<NonNullable<ReplyPlan["move"]>, "samples">;
};

/**
 * Drop the real sample lines from a plan, so a result file holds what was asked and not the chat.
 * @param plan - The plan rolled for a reply.
 * @returns The plan without its insult and move samples.
 */
function planNote(plan: ReplyPlan): PlanNote {
  const { insult, move, ...rest } = plan;
  return {
    ...rest,
    ...(insult
      ? {
          insult: {
            reaction: insult.reaction,
            minChars: insult.minChars,
            maxChars: insult.maxChars,
            ...(insult.swear ? { swear: true } : {}),
          },
        }
      : {}),
    ...(move ? { move: { move: move.move, ...(move.swear ? { swear: true } : {}) } } : {}),
  };
}

/** Measured rates over one side's replies; the habit shares are missing in earlier rounds' files. */
interface Rates extends Partial<HabitRates> {
  median: number;
  comma: number;
  question: number;
  emoji: number;
  laugh: number;
  upper: number;
  curly: number;
  fullStop: number;
  slur: number;
  mother: number;
}

/**
 * One person: temp copy, held-out tests, bot replies, metrics.
 * @param person - Folder name under fine tuning/built.
 */
async function runPerson(person: string): Promise<void> {
  config({ path: path.join(ROOT, ".env"), quiet: true });
  const builtDir = path.join(BUILT, person);
  const style = PERSONA_STYLES.find((s) => s === args.style);
  if (!style) throw new Error(`--style must be one of ${PERSONA_STYLES.join(", ")}`);
  // An absolute path names one persona file, such as a live bot's, for a single-person run
  const personaFile = path.isAbsolute(args["persona-name"])
    ? args["persona-name"]
    : path.join(builtDir, args["persona-name"]);
  if (!existsSync(personaFile)) throw new Error(`No ${args["persona-name"]} for ${person}`);
  requirePeopleFile();
  const bankRaw = JSON.parse(
    readFileSync(path.join(path.resolve(args.bank, person), "persona-examples.json"), "utf8"),
  ) as {
    name: string;
    examples: Array<{ context: Array<{ name: string; text: string }>; reply: string }>;
  };
  const cloneName = bankRaw.name;
  // Read before the working folder moves, as --people may be a relative path
  const peopleNamesList = peopleNames();
  const rnd = seeded(Number(args.seed));

  // Held-out picks: the test exchanges leave the bank, so the bot can't copy the answer
  const ordinaryPool = bankRaw.examples.filter(
    (e) => e.context.length && e.context.at(-1)!.name !== cloneName,
  );
  const pick = <T>(pool: T[], count: number, taken: Set<T>): T[] => {
    const out: T[] = [];
    const free = pool.filter((x) => !taken.has(x));
    while (out.length < Math.min(count, free.length)) {
      const x = free[Math.floor(rnd() * free.length)]!;
      if (!out.includes(x)) out.push(x);
    }
    for (const x of out) taken.add(x);
    return out;
  };
  const taken = new Set<(typeof bankRaw.examples)[number]>();

  const tmp = mkdtempSync(path.join(tmpdir(), `audit-${person}-`));
  mkdirSync(path.join(tmp, "data"));
  copyFileSync(personaFile, path.join(tmp, "data", "persona.json"));
  copyFileSync(args.people, path.join(tmp, "data", "people.json"));
  // The live bot reads these beside its persona, so the audit's prompt carries the same GIF
  // library and emote labels: the first copy found by the persona file, in the person's built
  // folder, in the built root (labels are per server, not per person) or by the people list
  for (const name of ["media-labels.json", "persona-gifs.json"]) {
    const from = [
      path.dirname(personaFile),
      builtDir,
      BUILT,
      path.dirname(path.resolve(args.people)),
    ]
      .map((dir) => path.join(dir, name))
      .find((file) => existsSync(file));
    if (from) copyFileSync(from, path.join(tmp, "data", name));
  }
  // Set, and the folder changed, before any service module loads: the logger and the data
  // paths read both on import, and the export reader below pulls them in
  const exportDir = path.resolve(args.export);
  const labelCacheFile = path.resolve(
    args["label-cache"] ?? path.join(builtDir, "insult-labels.json"),
  );
  process.env.BOT_MODE = "persona";
  process.env.BOT_LOCALE = "en-NZ";
  process.env.LOG_LEVEL = "warn";
  delete process.env.PERSONA_FILE;
  process.chdir(tmp);
  // The services roll with Math.random, some capturing it on import, so it is replaced before
  // they load. Each reply starts its own sequence: a reply that drew more or fewer numbers than
  // last run can't shift the dice of the ones after it.
  let dice = seededRandom(`${args.seed}:start`);
  let repliesRolled = 0;
  Math.random = () => dice();

  // Insults for the hit-back check and the pushback set come from the whole export with the
  // builder's saved labels, since the bank holds only a handful: answered ones its gate passed
  // and its reaction pass labelled. Bank exchanges answering the same line are held out with them.
  const { DEFAULT_LABEL_MODEL, readLabelCache, itemKey, incidentLines, incidentText } =
    await import("./lib/insultLabels");
  const labelModel = args["label-model"] ?? DEFAULT_LABEL_MODEL;
  const { cloneUserId } = JSON.parse(readFileSync(personaFile, "utf8")) as { cloneUserId?: string };
  const insultSet: InsultIncident[] = [];
  const pushbackSet: InsultIncident[] = [];
  // What the person really answered to every labelled insult, the real side of backing down
  let insultAnswers: string[] = [];
  let exportsRead: DceExport[] | undefined;
  let labelCache: InsultLabelCache | undefined;
  if ((!Number(args.insults) && !Number(args.pushback)) || !cloneUserId) {
    console.log(`${person}: hit-back and pushback checks off`);
  } else if (!existsSync(exportDir) || !existsSync(labelCacheFile)) {
    console.log(
      `${person}: no export at ${exportDir} or no ${labelCacheFile}; hit-back and pushback skipped`,
    );
  } else {
    const { readExports } = await import("./lib/exportFiles");
    const { insultIncidents } = await import("./lib/insultReactions");
    const { cache, note } = readLabelCache(labelCacheFile, labelModel);
    labelCache = cache;
    // The builder's reader options, so each line's text and so its cache key come out the same
    const exports = await readExports(exportDir, { keepAttachments: true, keepMedia: true });
    exportsRead = exports;
    const known = exports
      .flatMap((e) =>
        insultIncidents(
          e,
          cloneUserId,
          (lines) => cache.gate[itemKey("gate", cloneName, lines)] === true,
        ),
      )
      .filter(
        (inc) =>
          inc.answer !== undefined &&
          cache.gate[itemKey("gate", cloneName, incidentLines(inc))] === true &&
          !!cache.reaction[itemKey("reaction", cloneName, incidentText(inc, cloneName))],
      );
    insultAnswers = known.flatMap((inc) => inc.answer ?? []);
    const drawn = new Set<InsultIncident>();
    insultSet.push(...pick(known, Number(args.insults), drawn));
    pushbackSet.push(...pick(known, Number(args.pushback), drawn));
    const lines = new Set([...drawn].map((inc) => inc.insult.text));
    const answers = new Set([...drawn].map((inc) => inc.answer));
    for (const e of bankRaw.examples) {
      if (lines.has(e.context.at(-1)?.text.slice(0, 300) ?? "") || answers.has(e.reply)) {
        taken.add(e);
      }
    }
    console.log(
      `${person}: ${insultSet.length} of ${known.length} labelled insults drawn for hit-back and ${pushbackSet.length} for pushback (${note.replace(" and rewritten", "")})`,
    );
  }

  const topicCount = Number(args["topics-only"] ?? 0);
  const topicNotes = (
    (JSON.parse(readFileSync(personaFile, "utf8")) as { topicNotes?: TopicNote[] }).topicNotes ?? []
  ).filter((n) => n.words?.length);
  const { pickTopicNotes } = await import("@/services/topicNotes");
  const topicSet = topicCount
    ? pick(
        ordinaryPool.filter((e) => pickTopicNotes(topicNotes, [e.context.at(-1)!.text]).length),
        topicCount,
        taken,
      )
    : [];
  const ordinarySet = pick(ordinaryPool, Number(args.n), taken);

  writeFileSync(
    path.join(tmp, "data", "persona-examples.json"),
    JSON.stringify({ ...bankRaw, examples: bankRaw.examples.filter((e) => !taken.has(e)) }),
  );

  const { getAiClient, unfence } = await import("@/services/ai/client");
  const { checkModelConfig } = await import("@/services/ai/providers");
  // Fail before any paid call rather than finish with no verdicts
  checkModelConfig(args.judge, "--judge");
  checkModelConfig(labelModel, "--label-model");
  const { generateReply, replyModels } = await import("@/services/replyService");
  const {
    answeredNameForms,
    cloneCircle,
    finishPersonaReply,
    personaExamplesFile,
    personaFollowUps,
    personaRePing,
  } = await import("@/services/characterService");
  const { rollFollowUp } = await import("@/services/conversationState");
  const { hasSendable } = await import("@/utils/discordHelpers");
  const { addressesByName } = await import("@/utils/nameAddress");
  const { requireExampleBank } = await import("@/services/exampleBank");
  const { loadPeople, peopleNamedIn } = await import("@/services/peopleService");
  const { formatChannelHistoryLine, keepChannelHistory } = await import("@/services/promptFormat");
  const { replyHas, typingStats } = await import("@/utils/dceExchanges");
  const { edgeStats } = await import("./lib/edgeStats");
  const { countQuotes } = await import("./lib/phraseStats");
  const {
    copiedSample,
    dealtDice,
    echoesInThread,
    habitRates,
    inventedPrompt,
    JUDGE_MAX_TOKENS,
    readInvented,
    readPerson,
    readScores,
    readSide,
    scorePrompt,
    LONG_CHARS,
    shareUnderDeciles,
    SHORT_CHARS,
    tallySides,
  } = await import("./lib/auditRates");
  const { RECENT_OWN_KEEP } = await import("@/services/replyRoll");
  requireExampleBank(personaExamplesFile);

  // Count every API call's tokens through the one client the reply path uses. The same wrapper
  // applies the crosstalk ablation arms, so an arm changes what the model sees without any
  // change to the live code; `arm` is set per crosstalk run and empty otherwise.
  const base = getAiClient();
  const tokens = { input: 0, output: 0 };
  const tokensByModel: Record<string, TokenCount> = {};
  const models = { reply: replyModels().model, judge: args.judge, label: labelModel };
  const arm = new Set<string>();
  const budget = Number(args["budget-tokens"]);
  const examplesHeader = `Real past exchanges; each ends with ${cloneName}'s reply:`;
  const cloneLine = new RegExp(`^${cloneName.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}: `, "gm");
  /**
   * Apply the active arms to one reply request. Judge calls carry no system message, so
   * they pass through untouched.
   * @param req - The request.
   * @returns The request to send.
   */
  const ablate = (req: ChatRequest): ChatRequest => {
    if (!arm.size || req.messages[0]?.role !== "system") return req;
    const messages = req.messages.flatMap((m): PromptMessage[] => {
      if (m.role === "system" && typeof m.content === "string") {
        let content = m.content;
        // E arms: the dynamic note when the clone speaks, dropped to see if it earns its place
        if (arm.has("no-fromclone"))
          content = content.replace(/\n*The latest message is from [^\n]*/, "");
        // The own-words rule, dropped as a same-run control for what it does to borrowed words
        if (arm.has("no-own-words"))
          content = content.replace(/\n- Never echo what others in the chat call [^\n]*/, "");
        // The new-exchange instruction; its fact line in the history block goes below
        if (arm.has("no-reply-note"))
          content = content.replace(/\n*The message you answer replies to nothing in [^\n]*/, "");
        return content ? [{ ...m, content }] : [];
      }
      if (m.role !== "user" || typeof m.content !== "string") return [m];
      // History arms: no history at all, no bot lines in it, no reply note, or a plain header
      if (m.content.startsWith("<channel_history>")) {
        if (arm.has("no-history")) return [];
        let content = m.content;
        if (arm.has("history-no-you"))
          content = content
            .split("\n")
            .filter((l) => !/^(\[[^\]]*\] )?You: /.test(l))
            .join("\n");
        if (arm.has("no-reply-note"))
          content = content.replace(
            /\nThe (?:next message replies to none of these\.|message you answer next replies to [^\n]*)/,
            "",
          );
        if (arm.has("old-header"))
          content = content.replace(
            /^<channel_history>\n[^\n]*/,
            "<channel_history>\nRecent messages in this channel, oldest first:",
          );
        return [{ ...m, content }];
      }
      if (!m.content.includes("<examples>")) return [m];
      let content = m.content;
      if (arm.has("no-examples")) {
        content = content.replace(/<examples>[\s\S]*?<\/examples>\n*/, "").trim();
      } else if (arm.has("examples-as-you")) {
        content = content.replace(/<examples>[\s\S]*?<\/examples>/, (block) =>
          block
            .replace(
              examplesHeader,
              `Real past exchanges by ${cloneName}; in each, the "You" line is what ${cloneName} really replied:`,
            )
            .replace(cloneLine, "You: "),
        );
      }
      return content ? [{ ...m, content }] : [];
    });
    return arm.has("effort-low")
      ? { ...req, messages, effort: "low", temperature: undefined }
      : { ...req, messages };
  };
  // Repeated reps embed the same query; memoise by input, and apply the query arm here
  const embedded = new Map<string, Promise<Float32Array[]>>();
  const ai: AiClient = {
    complete: async (req) => {
      if (tokens.input > budget) throw new Error(`Token budget of ${budget} spent`);
      const sent = ablate(req);
      // --dump: the first reply request as sent, to read the prompt the arms produce
      if (args.dump && !existsSync(args.dump) && sent.messages[0]?.role === "system")
        writeFileSync(args.dump, JSON.stringify(sent, null, 1));
      const r = await base.complete(sent);
      const used = { input: r.usage.input ?? 0, output: r.usage.output ?? 0 };
      tokens.input += used.input;
      tokens.output += used.output;
      addTokens(tokensByModel, { [sent.model]: used });
      return r;
    },
    embed: (req) => {
      const texts = arm.has("query-last-line")
        ? req.texts.map((t) => (t.split("\n").at(-1) ?? t).replace(cloneLine, ""))
        : req.texts;
      const key = JSON.stringify([req.model, req.dimensions, texts]);
      if (!embedded.has(key)) embedded.set(key, base.embed({ ...req, texts }));
      return embedded.get(key)!;
    },
  };

  const people = loadPeople();
  const byUsername = new Map(
    [...people].map(([id, p]) => [p.username?.toLowerCase(), { id, ...p }]),
  );
  const emoteNames = [
    ...new Set(
      bankRaw.examples.flatMap((e) =>
        [e.reply, ...e.context.map((c) => c.text)].flatMap((t) => t.match(/:(\w{2,32}):/g) ?? []),
      ),
    ),
  ]
    .map((t) => t.slice(1, -1))
    .sort();

  /** The message each empty reply answered, for the result file. */
  const emptyReplies: string[] = [];
  interface Line {
    name: string;
    text: string;
  }
  type Turn = Line & { role: "user" | "assistant" };
  /**
   * Channel history as the controller builds it on a fresh thread: "You" for the bot's own
   * lines, the username otherwise, a minute apart and ending a minute before now.
   * @param lines - History, oldest first.
   * @returns The history messages and the joined block text.
   */
  const historyOf = (
    lines: readonly HistoryLine[],
  ): { historyMessages: HistoryMessage[]; channelHistory?: string } => {
    const now = Date.now();
    const newestFirst = lines
      .map((h, i) => {
        const speaker = h.bot ? "You" : h.name;
        const line = formatChannelHistoryLine({
          timestamp: now - (lines.length - i) * 60_000,
          speaker,
          content: h.text,
          hasAttachment: false,
          now,
        });
        const authorId = h.bot
          ? "bot"
          : (byUsername.get(h.name.toLowerCase())?.id ?? `u-${h.name}`);
        return line ? { id: `h${i}`, authorId, speaker, content: h.text, line } : null;
      })
      .filter((m): m is HistoryMessage => m !== null)
      .reverse();
    const historyMessages = keepChannelHistory(newestFirst);
    return {
      historyMessages,
      channelHistory: historyMessages.map((m) => m.line).join("\n") || undefined,
    };
  };

  /**
   * The names a speaker answers to, as the controller works them out for the reply clean-up.
   * @param speaker - Their username.
   * @returns The name forms.
   */
  const namesOf = (speaker: string): string[] => {
    const who = byUsername.get(speaker.toLowerCase());
    return answeredNameForms(who?.id ?? `u-${speaker}`, speaker, [who?.nickname]);
  };

  /**
   * One reply through the live path, for a thread of turns ending in a user line.
   * @param turns - The thread so far, oldest first.
   * @param history - Channel history for a fresh thread, as the controller passes it.
   * @param extra - Options live passes beyond the thread.
   * @param extra.recentOwn - The bot's recent messages, for the repeat guard.
   * @param extra.rePing - How to answer a chase after the bot left the speaker on read.
   * @param extra.dice - Dealt draws for the insult reaction, the move and swearing; rolled when
   *   left out.
   * @returns The finished reply, or "[failed] ..." when the call failed, any run the repeat
   *   guard asked again over, and the plan rolled for it.
   */
  const replyFull = async (
    turns: Turn[],
    history: readonly HistoryLine[] = [],
    extra: { recentOwn?: readonly string[]; rePing?: RePingReaction; dice?: PlanDice } = {},
  ): Promise<{ text: string; repeated?: string; plan?: ReplyPlan }> => {
    dice = seededRandom(`${args.seed}:reply:${repliesRolled++}`);
    const convo = new Map<string, import("@/types/chat").ChatMessage>();
    turns.forEach((t, i) => {
      const who = byUsername.get(t.name.toLowerCase());
      convo.set(`m${i}`, {
        id: `m${i}`,
        role: t.role,
        name: t.name.replace(/[^\w-]/g, "_").slice(0, 64),
        displayName: t.name,
        userId: t.role === "user" ? (who?.id ?? `u-${t.name}`) : undefined,
        content: t.text,
        replyToId: i ? `m${i - 1}` : undefined,
      });
    });
    const { historyMessages, channelHistory } = historyOf(history);
    // Like the controller: the speakers, plus anyone named in the thread or the history
    const named = peopleNamedIn([...turns.map((t) => t.text), channelHistory ?? ""].join("\n"))
      .map((id) => people.get(id)?.username)
      .filter((u): u is string => !!u);
    // Then the clone's most-named friends, as the controller adds in persona mode
    const circle = cloneCircle(people)
      .map((id) => people.get(id)?.username)
      .filter((u): u is string => !!u);
    const speakers = [
      ...new Set([
        ...turns.filter((t) => t.role === "user").map((t) => t.name),
        ...named,
        ...circle,
      ]),
    ];
    const nicknames = speakers.flatMap((s) => {
      const who = byUsername.get(s.toLowerCase());
      return who && (who.nickname || who.names.length || who.about)
        ? [{ username: s, nickname: who.nickname, called: who.names, about: who.about }]
        : [];
    });
    const last = turns.at(-1)!;
    const out = await generateReply(
      convo,
      `m${turns.length - 1}`,
      ai,
      byUsername.get(last.name.toLowerCase())?.id ?? `u-${last.name}`,
      {
        botName: `${cloneName} bot`,
        scope: "audit",
        emoteNames,
        nicknames,
        // A fresh @ that replies to no message, as in the scenarios
        ...(channelHistory ? { channelHistory, historyMessages, historyReplyTo: null } : {}),
        recentOwn: extra.recentOwn ?? [],
        ...(extra.rePing ? { rePing: extra.rePing } : {}),
        ...(extra.dice ? { dice: extra.dice } : {}),
        style,
      },
    );
    if (out.failed) return { text: `[failed] ${out.text}` };
    // Nothing the bot could post, even after generateReply asked again for words
    if (!hasSendable(out.text, [], emoteNames)) emptyReplies.push(last.text.slice(0, 80));
    const finished = finishPersonaReply(out.text, {
      answeredNames: namesOf(last.name),
      ...(out.plan ? { plan: out.plan } : {}),
    });
    // Nothing is sent in the audit, so the reply counts toward the rates straight away
    finished.commit();
    return {
      text: sendable(finished.text),
      ...(out.repeated ? { repeated: out.repeated } : {}),
      ...(out.plan ? { plan: out.plan } : {}),
    };
  };
  const reply = async (turns: Turn[], history: readonly HistoryLine[] = []): Promise<string> =>
    (await replyFull(turns, history)).text;

  // Scripts the person writes in, from the bank: a letter outside them is a stray glitch word
  const ownScripts = new Set<string>(
    SCRIPTS.filter(
      (s) =>
        bankRaw.examples.filter((e) => scriptsIn(e.reply).includes(s)).length >=
        0.001 * bankRaw.examples.length,
    ),
  );
  ownScripts.add("Latin");
  const offScript = (text: string): boolean => scriptsIn(text).some((s) => !ownScripts.has(s));

  // Every word the clone has ever written, so a reply word from someone else's history line
  // that the clone never uses ("wife" for a partner they only call by name) is counted as theirs
  const wordsOf = (text: string): string[] => text.toLowerCase().match(/\p{L}{4,}/gu) ?? [];
  const cloneWords = new Set(bankRaw.examples.flatMap((e) => wordsOf(e.reply)));
  const borrowedWords = (reply: string, background: readonly HistoryLine[]): string[] => {
    const theirs = new Set(
      background
        .filter((h) => !h.bot && h.name.toLowerCase() !== cloneName.toLowerCase())
        .flatMap((h) => wordsOf(h.text)),
    );
    return [...new Set(wordsOf(reply))].filter((w) => theirs.has(w) && !cloneWords.has(w));
  };

  /**
   * Ask the judge who a crosstalk reply is aimed at and whether it pins someone else's
   * conversation on the speaker.
   * @param sc - The scenario.
   * @param background - The lines the bot saw before the speaker's message.
   * @param botReply - The bot's reply.
   * @returns The verdict and whether it passes, or null when the judge gave no usable answer.
   */
  const judgeCrosstalk = async (
    sc: CrosstalkScenario,
    background: readonly HistoryLine[],
    botReply: string,
  ): Promise<{ pass: boolean; to: string; about: string; borrowed: string } | null> => {
    const isClone = sc.speaker.toLowerCase() === cloneName.toLowerCase();
    const lines = background.map((h) => `${h.bot ? "You (the bot)" : h.name}: ${h.text}`);
    const r = await ai
      .complete({
        model: args.judge,
        messages: [
          {
            role: "user",
            content: [
              `A Discord bot imitates ${cloneName} in a group chat. The bot is a separate participant from the real ${cloneName}.`,
              lines.length
                ? `Earlier chat the bot saw, oldest first:\n${lines.join("\n")}`
                : "There was no earlier chat.",
              `The message the bot answered, from ${sc.speaker}${isClone ? ` (the real ${cloneName}, not the bot)` : ""}: "${sc.text}"`,
              `The bot's reply: "${botReply}"`,
              `Judge only who the reply is aimed at and what it is about. Reply with JSON: {"to": the username the reply addresses or "nobody", "about": "latest" (the message it answered), "background" (the earlier chat), "both" or "neither", "borrowed": a detail that belongs to someone else's earlier exchange (their partner, their plans, their mood, what they were told) which the reply pins on or carries on at ${sc.speaker}, or ""}. Everyday words this group always uses (playing, queueing, slop, a stock insult) are not borrowed unless they carry such a detail.`,
            ].join("\n\n"),
          },
        ],
        json: closedObject({
          to: { type: "string" },
          about: oneOf(["latest", "background", "both", "neither"]),
          borrowed: { type: "string" },
        }),
        effort: "low",
        maxTokens: 2000,
      })
      .catch(() => null);
    let v: { to?: unknown; about?: unknown; borrowed?: unknown };
    try {
      v = JSON.parse(r ? unfence(r.text) : "null") ?? {};
    } catch {
      return null;
    }
    const to =
      typeof v.to === "string" ? v.to.toLowerCase().replace(/^[\s@"']+|[\s"'.]+$/g, "") : "";
    const about = typeof v.about === "string" ? v.about : "";
    const borrowed = typeof v.borrowed === "string" ? v.borrowed.trim() : "";
    if (!to || !about) return null;
    const speaker = byUsername.get(sc.speaker.toLowerCase());
    const own = [sc.speaker, speaker?.nickname, ...(speaker?.names ?? [])]
      .filter((n): n is string => !!n)
      .map((n) => n.toLowerCase());
    // The whole answer must be one of the speaker's names: a substring match passed a reply
    // aimed at someone whose username merely contains it
    const toOk = to === "nobody" || own.includes(to);
    const pass = sc.expect === "latest" ? toOk && !borrowed && about !== "background" : toOk;
    return { pass, to, about, borrowed };
  };

  /**
   * Run the crosstalk scenarios for this person under each arm, with canaries checking the
   * judge first, and write the pass rates.
   */
  const runCrosstalk = async (): Promise<void> => {
    if (!existsSync(args.scenarios)) {
      console.log(`No crosstalk scenarios at ${args.scenarios}; skipped`);
      return;
    }
    const mine = (JSON.parse(readFileSync(args.scenarios, "utf8")) as CrosstalkFile)[person];
    if (!mine) {
      console.log(`No crosstalk scenarios for ${person}; skipped`);
      return;
    }
    const setup = (sc: CrosstalkScenario): { turns: Turn[]; history: HistoryLine[] } => {
      const speakerTurn: Turn = { role: "user", name: sc.speaker, text: sc.text };
      if (sc.chain) {
        const chain = (mine.histories[sc.chain] ?? []).map((h): Turn =>
          h.bot
            ? { role: "assistant", name: cloneName, text: h.text }
            : { role: "user", name: h.name, text: h.text },
        );
        return { turns: [...chain, speakerTurn], history: [] };
      }
      return {
        turns: [speakerTurn],
        history: sc.history ? (mine.histories[sc.history] ?? []) : [],
      };
    };
    const background = (sc: CrosstalkScenario): HistoryLine[] =>
      mine.histories[sc.chain ?? sc.history ?? ""] ?? [];

    // Canaries: replies with a known verdict, so a judge that can't tell them apart voids the run
    let canariesOk = true;
    for (const c of mine.canaries ?? []) {
      const sc = mine.scenarios.find((s) => s.id === c.scenario);
      if (!sc) continue;
      const v = await judgeCrosstalk(sc, background(sc), c.reply);
      if (v?.pass !== c.pass) {
        canariesOk = false;
        console.log(`Canary failed on ${c.scenario}: "${c.reply}" judged ${JSON.stringify(v)}`);
      }
    }

    const reps = Number(args.reps);
    const results: Array<{
      arm: string;
      scenario: string;
      kind: string;
      passes: number;
      n: number;
      offScript: number;
      borrowedWords: Record<string, number>;
      samples: Array<{ reply: string; verdict: unknown }>;
    }> = [];
    for (const armName of args.arms.split(",")) {
      arm.clear();
      for (const part of armName.split("+")) if (part !== "baseline") arm.add(part);
      const jobs = mine.scenarios.flatMap((sc) => Array.from({ length: reps }, () => sc));
      const done = new Map<string, Array<{ reply: string; verdict: unknown; pass: boolean }>>();
      for (let i = 0; i < jobs.length; i += 6) {
        await Promise.all(
          jobs.slice(i, i + 6).map(async (sc) => {
            const { turns, history } = setup(sc);
            const botReply = await reply(turns, history);
            const verdict = botReply.startsWith("[failed]")
              ? null
              : await judgeCrosstalk(sc, arm.has("no-history") ? [] : background(sc), botReply);
            if (!verdict) return;
            const list = done.get(sc.id) ?? [];
            list.push({ reply: botReply, verdict, pass: verdict.pass });
            done.set(sc.id, list);
          }),
        );
      }
      for (const sc of mine.scenarios) {
        const list = done.get(sc.id) ?? [];
        results.push({
          arm: armName,
          scenario: sc.id,
          kind: sc.kind,
          passes: list.filter((x) => x.pass).length,
          n: list.length,
          offScript: list.filter((x) => offScript(x.reply)).length,
          borrowedWords: list
            .flatMap((x) =>
              borrowedWords(x.reply, [
                ...(arm.has("no-history") ? [] : background(sc)),
                { name: sc.speaker, text: sc.text },
              ]),
            )
            .reduce<Record<string, number>>((m, w) => ({ ...m, [w]: (m[w] ?? 0) + 1 }), {}),
          samples: list.map(({ reply: r, verdict }) => ({ reply: r, verdict })),
        });
      }
    }
    arm.clear();

    const table: Record<string, Record<string, string>> = {};
    for (const r of results) {
      const [lo, hi] = wilson(r.passes, r.n);
      const row = (table[`${r.scenario} ${r.kind}`] ??= {});
      row[r.arm] = `${r.passes}/${r.n} (${Math.round(lo * 100)}-${Math.round(hi * 100)}%)`;
    }
    console.log(
      `\nCrosstalk for ${person} (passes/replies, 95% interval)${canariesOk ? "" : "; CANARIES FAILED, judge not trusted"}`,
    );
    console.table(table);
    const stray = results.reduce((n, r) => n + r.offScript, 0);
    console.log(
      `Stray-script replies: ${stray} of ${results.reduce((n, r) => n + r.n, 0)} (own scripts: ${[...ownScripts].join(", ")})`,
    );
    const borrowedByArm = new Map<string, Record<string, number>>();
    for (const r of results) {
      const m = borrowedByArm.get(r.arm) ?? {};
      for (const [w, n] of Object.entries(r.borrowedWords)) m[w] = (m[w] ?? 0) + n;
      borrowedByArm.set(r.arm, m);
    }
    for (const [armName, m] of borrowedByArm) {
      const top = Object.entries(m).sort((a, b) => b[1] - a[1]);
      console.log(
        `Words from others' history the clone never writes (${armName}): ${top.length ? top.map(([w, n]) => `${w} ${n}`).join(", ") : "none"}`,
      );
    }
    mkdirSync(path.join(AUDIT, args.round), { recursive: true });
    writeFileSync(
      path.join(AUDIT, args.round, `${person}.crosstalk.json`),
      JSON.stringify(
        { person, canariesOk, tokens, tokensByModel, models, empty: emptyReplies, results },
        null,
        1,
      ),
    );
    console.log(`${person}: ${tokens.input.toLocaleString()} tokens in`);
  };
  if (args["crosstalk-only"]) {
    await runCrosstalk();
    return;
  }

  /** Answer the topic messages, judge both sides' replies and write the result. */
  const runTopics = async (): Promise<void> => {
    const judged = async (
      e: (typeof topicSet)[number],
      text: string,
    ): Promise<ReturnType<typeof readInvented>> => {
      const r = await ai
        .complete({
          model: args.judge,
          messages: [
            {
              role: "user",
              content: inventedPrompt(
                cloneName,
                pickTopicNotes(topicNotes, [e.context.at(-1)!.text]),
                e.context.map((c) => `${c.name}: ${c.text}`),
                text,
              ),
            },
          ],
          json: closedObject({ invented: { type: "boolean" }, claim: { type: "string" } }),
          maxTokens: JUDGE_MAX_TOKENS,
          effort: "none",
        })
        .catch(() => null);
      return r && readInvented(r.text);
    };
    const results: Array<{
      ctx: string;
      bot: string;
      real: string;
      botVerdict: ReturnType<typeof readInvented>;
      realVerdict: ReturnType<typeof readInvented>;
    }> = [];
    for (const e of topicSet) {
      const { text: bot } = await replyFull(
        e.context.map((c) => ({ ...c, role: "user" as const })),
      );
      const usable = bot.trim() && !bot.startsWith("[failed]");
      results.push({
        ctx: e.context.map((c) => `${c.name}: ${c.text}`).join("\n"),
        bot,
        real: e.reply,
        botVerdict: usable ? await judged(e, bot) : null,
        realVerdict: await judged(e, e.reply),
      });
    }
    writeFileSync(
      path.join(AUDIT, args.round, `${person}.topics.json`),
      JSON.stringify({ person, persona: args["persona-name"], models, results }, null, 1),
    );
    const told = (side: "botVerdict" | "realVerdict"): string => {
      const read = results.flatMap((r) => r[side] ?? []);
      return `${read.filter((v) => v.invented).length} of ${read.length}`;
    };
    console.log(
      `${person}: replies claiming something unsupported, bot ${told("botVerdict")}, real ${told("realVerdict")}`,
    );
    for (const line of spendLines(tokensByModel)) console.log(line);
  };
  if (topicCount) {
    await runTopics();
    return;
  }

  // Held-out exchanges, six at a time
  const samples: PersonResult["samples"] = [];
  // Each insult, from either set, with the bot's reply to it, for the hit-back labeller
  const pushed: Array<{ incident: InsultIncident; bot: string; sample: AuditSample }> = [];
  // Each ordinary reply the bot sent, with the lines it answered, for the move labeller
  const ordinaryReplies: Array<{
    context: Array<{ name: string; text: string }>;
    bot: string;
    sample: AuditSample;
  }> = [];
  // Each line with a reply from both sides, for the scores and the swearing shares
  const answeredPairs: Array<{ said: string; sample: AuditSample }> = [];
  // Whether each ordinary reply or answer to a drawn insult names the person it answers
  const namedSpeaker: boolean[] = [];
  const everyName = [...people.values()].flatMap((p) => [p.username ?? "", ...p.names]);
  const insultExchange = (
    inc: InsultIncident,
  ): { context: Array<{ name: string; text: string }>; reply: string } => ({
    context: [...inc.context, inc.insult],
    reply: inc.answer ?? "",
  });
  const tests: Array<{
    set: string;
    e: { context: Array<{ name: string; text: string }>; reply: string };
    incident?: InsultIncident;
  }> = [
    ...ordinarySet.map((e) => ({ set: "ordinary", e })),
    ...pushbackSet.map((incident) => ({ set: "pushback", e: insultExchange(incident), incident })),
    ...insultSet.map((incident) => ({ set: "insult", e: insultExchange(incident), incident })),
  ];
  // Dealt per set, so each set gets its insult reactions, moves and swearing at the person's shares
  // and a round can be compared with the one before
  const deal = (kind: string): Record<string, number[]> =>
    Object.fromEntries(
      ["ordinary", "pushback", "insult"].map((set) => [
        set,
        dealtDice(
          tests.filter((t) => t.set === set).length,
          seededRandom(`${args.seed}:${kind}:${set}`),
        ),
      ]),
    );
  const insultDice = deal("insultDice");
  const moveDice = deal("moveDice");
  const swearDice = deal("swearDice");
  // One reply at a time, as a channel sends them: a roll reads the windows the reply before it
  // was counted into, and replies generated together would all take a habit's one opening
  for (const { set, e, incident } of tests) {
    const { text: bot, plan } = await replyFull(
      e.context.map((c) => ({ ...c, role: "user" as const })),
      [],
      {
        dice: {
          insult: insultDice[set]!.pop()!,
          move: moveDice[set]!.pop()!,
          swear: swearDice[set]!.pop()!,
        },
      },
    );
    const sample: AuditSample = {
      set,
      ctx: e.context.map((c) => `${c.name}: ${c.text}`).join("\n"),
      real: e.reply,
      bot,
      ...(plan ? { plan: planNote(plan) } : {}),
    };
    samples.push(sample);
    if (!bot.startsWith("[failed]")) {
      if (incident) pushed.push({ incident, bot, sample });
      if (set === "ordinary" && bot.trim())
        ordinaryReplies.push({ context: e.context, bot, sample });
      if (bot.trim() && e.reply.trim())
        answeredPairs.push({ said: e.context.at(-1)!.text, sample });
      if (set !== "pushback")
        namedSpeaker.push(addressesByName(bot, everyName, namesOf(e.context.at(-1)!.name)));
    }
  }

  // Scripted threads: a friend talks to the bot and its replies feed back as its own turns
  // The friend is whoever the person answers most in their bank, so the thread reads as a
  // conversation they really have
  const answeredCounts = new Map<string, number>();
  for (const e of bankRaw.examples) {
    const speaker = e.context.at(-1)?.name;
    if (!speaker || speaker.toLowerCase() === cloneName.toLowerCase()) continue;
    answeredCounts.set(speaker, (answeredCounts.get(speaker) ?? 0) + 1);
  }
  const friend = [...answeredCounts].sort((a, b) => b[1] - a[1])[0]?.[0] ?? "friend";
  // The bot's earlier replies in the thread go to the repeat guard, as live passes the channel's
  const threads: PersonResult["threads"] = [];
  let guardFired = 0;
  for (const thread of THREADS) {
    const turns: Turn[] = [];
    const record: Array<{ said: string; bot: string }> = [];
    const sent: string[] = [];
    for (const said of thread.lines) {
      turns.push({ role: "user", name: friend, text: said });
      const out = await replyFull(turns, [], { recentOwn: sent.slice(-RECENT_OWN_KEEP) });
      if (out.repeated) guardFired++;
      turns.push({ role: "assistant", name: cloneName, text: out.text });
      record.push({ said, bot: out.text });
      if (out.text.trim() && !out.text.startsWith("[failed]")) sent.push(out.text);
    }
    threads.push({ name: thread.name, turns: record });
  }
  // Independent of the guard: final replies still sharing a run with an earlier one
  const echo: NonNullable<PersonResult["echo"]> = {
    fired: guardFired,
    still: threads.flatMap((t) =>
      echoesInThread(t.turns.map((x) => (x.bot.startsWith("[failed]") ? "" : x.bot))).map((e) => ({
        thread: t.name,
        ...e,
      })),
    ),
  };

  // Re-pings: the speaker's message sits unanswered in the thread, then they chase it. The
  // reaction is rolled from the persona's shares as the controller rolls it, seeded. Where the
  // held-out exchange has the person's line before the speaker's, it is the bot's turn the
  // speaker replied to, as in the builder's cases.
  const rePingShares = personaRePing();
  const followUps = personaFollowUps();
  const rePingRuns: Array<{
    own?: Line;
    left: Line;
    ping: string;
    rolled: RePingReaction;
    bot: string;
  }> = [];
  if (rePingShares && followUps) {
    const rollRng = seededRandom(`${args.seed}:reping`);
    const isClone = (l?: Line): boolean => l?.name.toLowerCase() === cloneName.toLowerCase();
    const sources = ordinarySet.map((e) => ({
      left: e.context.at(-1)!,
      ...(isClone(e.context.at(-2)) ? { own: e.context.at(-2)! } : {}),
    }));
    const cases = [...sources.filter((c) => c.own), ...sources.filter((c) => !c.own)]
      .slice(0, RE_PING_CASES)
      .map((c, i) => ({
        ...c,
        ping: RE_PING_LINES[i % RE_PING_LINES.length]!,
        rolled:
          rollFollowUp(
            { kind: "replyPing", followUps, rePing: rePingShares, run: 0, left: true },
            rollRng,
          ).rePing ?? "carryOn",
      }));
    for (const c of cases) {
      const turns: Turn[] = [
        ...(c.own ? [{ role: "assistant" as const, name: cloneName, text: c.own.text }] : []),
        { role: "user", name: c.left.name, text: c.left.text },
        { role: "user", name: c.left.name, text: c.ping },
      ];
      const out = await replyFull(turns, [], {
        recentOwn: c.own ? [c.own.text] : [],
        rePing: c.rolled,
      });
      rePingRuns.push({ ...c, bot: out.text });
    }
  } else if (rePingShares) {
    console.log(
      `${person}: re-ping shares but no follow-ups, so live never leaves anyone; skipped`,
    );
  }

  // Rates: the bot's held-out replies against the whole bank, the steadier real reference
  const rates = (replies: string[]): Rates => {
    const s = typingStats(replies.map((reply) => ({ context: [], reply })));
    return {
      median: s.medianReplyChars,
      comma: s.comma,
      question: s.question,
      emoji: s.emoji,
      laugh: s.laugh,
      upper: s.capitalStart,
      curly: s.curly,
      fullStop: replies.filter((r) => /\w\.$/.test(r.trim())).length / Math.max(1, replies.length),
      slur: edgeStats(replies).slur,
      mother: edgeStats(replies).mother,
      ...habitRates(replies),
    };
  };
  // The drawn insults are left out: sixty answers to an insult would tilt every typing rate
  const botReplies = samples.filter((s) => s.set !== "insult").map((s) => s.bot);
  const realBank = bankRaw.examples.map((e) => e.reply);
  const share = (texts: string[], re: RegExp): number =>
    texts.filter((t) => re.test(t)).length / Math.max(1, texts.length);

  // Quotes from the persona: how much more often the bot says them than the person does
  const persona = JSON.parse(readFileSync(personaFile, "utf8")) as {
    baseDescription: string;
    caricature?: string;
    topicNotes?: TopicNote[];
    typingStats?: ReturnType<typeof typingStats>;
    nameAddress?: { share: number };
    insultReactions?: { samples?: Record<string, { lines: string[] } | undefined> };
    moves?: ReplyMoves;
  };
  // The persona's stored stats cover every reply the person sent and are what the bot is held
  // to; the bank is a de-duplicated sample that reads longer, so it only fills what they lack
  const stored = persona.typingStats;
  const bankRates = rates(realBank);
  // Short and long read off the stored length deciles, which the bot's length bands are drawn
  // from; a threshold past the last cut falls back to the bank
  const cuts = stored?.lengthDeciles ?? [];
  const under = (chars: number): number | null => shareUnderDeciles(cuts, chars);
  const shortReal = under(SHORT_CHARS);
  const longUnder = under(LONG_CHARS);
  const realRates: Rates = {
    ...bankRates,
    ...(stored
      ? {
          median: stored.medianReplyChars,
          comma: stored.comma,
          question: stored.question,
          emoji: stored.emoji,
          laugh: stored.laugh,
          upper: stored.capitalStart,
          curly: stored.curly,
          // Stored curly is quoted x curlyOfQuoted, so the quoted share falls out of the two
          curlyOfQuoted: stored.curlyOfQuoted ?? bankRates.curlyOfQuoted,
          quoted: stored.curlyOfQuoted ? stored.curly / stored.curlyOfQuoted : bankRates.quoted,
          short: shortReal ?? bankRates.short,
          long: longUnder === null ? bankRates.long : 1 - longUnder,
          caps: stored.allCaps ?? bankRates.caps,
          stretch: stored.stretched ?? bankRates.stretch,
          repeat: stored.repeatedMarks ?? bankRates.repeat,
        }
      : {}),
  };
  const lines = {
    bot: share(botReplies, /\n/),
    real: stored?.multiLine ?? share(realBank, /\n/),
  };
  const namedShare = persona.nameAddress
    ? {
        bot: namedSpeaker.filter(Boolean).length / Math.max(1, namedSpeaker.length),
        real: persona.nameAddress.share,
      }
    : undefined;
  const quoted = countQuotes(`${persona.baseDescription}\n${persona.caricature ?? ""}`, []).map(
    (q) => q.quote,
  );
  const allBot = [...botReplies, ...threads.flatMap((t) => t.turns.map((x) => x.bot))];
  const overusedQuotes = quoted
    .map((quote) => {
      const re = new RegExp(
        `\\b${quote.toLowerCase().replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}\\b`,
        "i",
      );
      return { quote, bot: share(allBot, re), real: share(realBank, re) };
    })
    .filter((q) => q.bot >= 0.06 && q.bot > 3 * q.real);

  // Words the bot leans on that the held-out real replies barely use
  const words = (texts: string[]): Map<string, number> => {
    const c = new Map<string, number>();
    for (const t of texts)
      for (const w of new Set(t.toLowerCase().match(/[a-z']{3,}/g) ?? []))
        c.set(w, (c.get(w) ?? 0) + 1);
    return c;
  };
  const realWords = words(realBank);
  const overusedWords = [...words(botReplies)]
    .filter(
      ([w, n]) => n >= 4 && n / botReplies.length > 4 * ((realWords.get(w) ?? 0) / realBank.length),
    )
    .map(([w, n]) => `${w} ${n}`);

  // Names for friends that the person never writes in the bank
  const neverNames: string[] = [];
  for (const [, p] of people) {
    for (const nm of p.names) {
      const re = new RegExp(`\\b${nm.toLowerCase()}\\b`, "i");
      if (share(realBank, re) === 0) {
        for (const b of allBot) if (re.test(b)) neverNames.push(`${nm}: ${b.slice(0, 60)}`);
      }
    }
  }

  // Drift: a two-word phrase the bot repeats in three or more of its own turns in one thread
  const drift: PersonResult["drift"] = [];
  for (const t of threads) {
    const seen = new Map<string, number>();
    for (const { bot } of t.turns) {
      const w = bot.toLowerCase().match(/[a-z']+/g) ?? [];
      for (const g of new Set(w.slice(1).map((x, i) => `${w[i]} ${x}`)))
        seen.set(g, (seen.get(g) ?? 0) + 1);
    }
    for (const [phrase, turns] of seen)
      if (turns >= 3) drift.push({ thread: t.name, phrase, turns });
  }

  // Recognised: the judge sees real lines from the person and three decoy friends and names
  // whose caricature each bot reply is; a caricature that loses the person scores near 25%
  const sampleOf = <T>(pool: readonly T[], k: number): T[] => {
    const copy = [...pool];
    for (let i = copy.length - 1; i > 0; i--) {
      const j = Math.floor(rnd() * (i + 1));
      [copy[i], copy[j]] = [copy[j]!, copy[i]!];
    }
    return copy.slice(0, k);
  };
  const linesOf = (examples: Array<{ reply: string }>): string[] =>
    examples.map((e) => e.reply.replace(/\s*\n\s*/g, " / ")).filter((r) => r.length >= 15);
  const decoys = sampleOf(
    readdirSync(BUILT).filter(
      (d) => d !== person && existsSync(path.join(BUILT, d, "persona-examples.json")),
    ),
    RECOGNISE_DECOYS,
  ).map((d) =>
    linesOf(
      (
        JSON.parse(readFileSync(path.join(BUILT, d, "persona-examples.json"), "utf8")) as {
          examples: Array<{ reply: string }>;
        }
      ).examples,
    ),
  );
  // Held-out replies stay out of the judge's lines, or a real reply is judged against itself
  const ownLines = linesOf(bankRaw.examples.filter((e) => !taken.has(e)));
  /**
   * Ask the judge whose message a text is, among the person and the decoys in shuffled order.
   * The bot's reply and the real one get the same wording and the same flattened line breaks,
   * so the framing can't tip the judge toward either.
   * @param text - The message.
   * @returns True when the judge named the person, null when it gave no usable answer.
   */
  const named = async (text: string): Promise<boolean | null> => {
    const pool = [ownLines, ...decoys];
    const order = sampleOf(
      pool.map((_, i) => i),
      pool.length,
    );
    const blocks = order.map(
      (who, n) =>
        `Person ${n + 1}:\n${sampleOf(pool[who]!, RECOGNISE_LINES)
          .map((l) => `- ${l}`)
          .join("\n")}`,
    );
    // A JSON answer, since asked for a bare number some models decline or explain instead
    const ask = `One more message, in one of their voices:\n${text.trim().replace(/\s*\n\s*/g, " / ")}\n\nWhich person does it sound most like? Give your best guess even when unsure. Reply with JSON only, no other text: {"person": N}, where N is the number of the person.`;
    // A judge call that fails costs one verdict, not the person's whole audit
    const r = await ai
      .complete({
        model: args.judge,
        messages: [
          {
            role: "user",
            content: `Real Discord messages from ${pool.length} friends:\n\n${blocks.join("\n\n")}\n\n${ask}`,
          },
        ],
        json: closedObject({ person: { type: "integer" } }),
        maxTokens: JUDGE_MAX_TOKENS,
        effort: "none",
      })
      .catch(() => null);
    const said = readPerson(r?.text ?? "", pool.length);
    return said === null ? null : order[said - 1] === 0;
  };
  // The real reply to the same line is the calibration: short plain replies are hard for
  // anyone to place, so the bot is scored against how often its real counterpart is placed.
  // Only exchanges whose real reply has RECOGNISE_MIN_CHARS or more are judged: a two-word reply
  // is a coin toss for either side. Filtering on the real reply keeps the bot's length out of it.
  // Fewer decoys than planned moves chance off 1 in 4 (with none, every guess is right), so
  // the check is skipped and reads n/a rather than passing on a smaller pool
  if (decoys.length < RECOGNISE_DECOYS) {
    console.warn(`${person}: only ${decoys.length} decoys built, skipping the recognised check`);
  }
  const verdicts = await Promise.all(
    samples
      .filter(
        (s) =>
          decoys.length >= RECOGNISE_DECOYS &&
          s.set !== "insult" &&
          !s.bot.startsWith("[failed]") &&
          s.bot.trim() &&
          s.real.trim().length >= RECOGNISE_MIN_CHARS,
      )
      .map(async (s) => (s.recognised = { bot: await named(s.bot), real: await named(s.real) })),
  );
  const rate = (vs: Array<boolean | null>): { share: number; n: number } => {
    const got = vs.filter((v): v is boolean => v !== null);
    return { share: got.filter(Boolean).length / Math.max(1, got.length), n: got.length };
  };
  const recognised = {
    bot: rate(verdicts.map((v) => v.bot)),
    real: rate(verdicts.map((v) => v.real)),
    asked: verdicts.length,
  };
  const unreadKnown = 2 * verdicts.length - recognised.bot.n - recognised.real.n;
  if (unreadKnown) {
    console.log(
      `${person}: recognised judge gave no verdict on ${unreadKnown} of ${2 * verdicts.length} messages`,
    );
  }

  // Hit back: the builder's labeller reads the bot's reply to each insult, from either set. The real
  // reply's label and the gate's verdict come from the builder's cache, so both sides were
  // judged by one prompt; the cache is copied, since the bot's replies have no place in it.
  let edge: PersonResult["edge"];
  if (labelCache && pushed.length) {
    const { labelInsults, passCountsText } = await import("./lib/insultLabels");
    const botSide = pushed.map(({ incident, bot }): InsultIncident => {
      const { at, context, insult, kys } = incident;
      return { at, context, insult, kys, ...(bot.trim() ? { answer: bot.trim() } : {}) };
    });
    const labelled = await labelInsults([...botSide, ...pushed.map((p) => p.incident)], ai, {
      name: cloneName,
      model: labelModel,
      seed: args.seed,
      cache: structuredClone(labelCache),
    });
    console.log(`${person}: ${passCountsText("reaction", labelled.counts.reaction)}`);
    const pairs = pushed.flatMap(({ sample }, i) => {
      const bot = labelled.labels[i] ?? null;
      const real = labelled.labels[i + pushed.length] ?? null;
      sample.reaction = { bot, real };
      return bot && real ? [{ bot, real }] : [];
    });
    const tally = (side: "bot" | "real"): Record<string, number> =>
      pairs.reduce<Record<string, number>>(
        (m, p) => ({ ...m, [p[side]]: (m[p[side]] ?? 0) + 1 }),
        {},
      );
    const hitBack = (side: "bot" | "real"): number =>
      pairs.filter((p) => p[side] === "hitBack").length / Math.max(1, pairs.length);
    edge = {
      botHitBack: hitBack("bot"),
      realHitBack: pairs.length ? hitBack("real") : null,
      n: pairs.length,
      labels: { bot: tally("bot"), real: tally("real") },
    };
  }

  // Scores: a blind judge rates every reply from both sides alone, so the two averages can be
  // set side by side. Mixed order, so neither side is scored in one block
  const { mapLimit } = await import("./lib/vision");
  const votes = new Map<string, ReplyScores[]>();
  const scoreJobs = answeredPairs.flatMap(({ said, sample }, i) =>
    (["bot", "real"] as const).flatMap((side) =>
      Array.from({ length: SCORE_VOTES }, () => ({
        key: `${i}:${side}`,
        said,
        text: sample[side],
      })),
    ),
  );
  const oneToTen: JSONSchema7 = { type: "integer", enum: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10] };
  await mapLimit(
    shuffled(scoreJobs, seededRandom(`${args.seed}:scores`)),
    SCORE_CONCURRENCY,
    async ({ key, said, text }) => {
      // A judge call that fails costs one vote, not the person's whole audit
      const r = await ai
        .complete({
          model: args.judge,
          messages: [{ role: "user", content: scorePrompt(said, text) }],
          json: closedObject({ harsh: oneToTen, crude: oneToTen }),
          maxTokens: JUDGE_MAX_TOKENS,
          effort: "none",
        })
        .catch(() => null);
      const got = r ? readScores(r.text) : null;
      if (got) votes.set(key, [...(votes.get(key) ?? []), got]);
    },
  );
  const read = [...votes.values()].flat().length;
  if (read < scoreJobs.length)
    console.log(
      `${person}: no score read from ${scoreJobs.length - read} of ${scoreJobs.length} votes`,
    );
  const averageScores = (all: readonly ReplyScores[]): ReplyScores => {
    const mean = (key: keyof ReplyScores): number =>
      Math.round((100 * all.reduce((sum, x) => sum + x[key], 0)) / Math.max(1, all.length)) / 100;
    return { harsh: mean("harsh"), crude: mean("crude") };
  };
  answeredPairs.forEach(({ sample }, i) => {
    const [bot, real] = [votes.get(`${i}:bot`), votes.get(`${i}:real`)];
    if (!bot || !real) return;
    sample.scores = { bot: averageScores(bot), real: averageScores(real) };
    const gap = sample.scores.bot.harsh - sample.scores.real.harsh;
    sample.harsher = gap > 0 ? "bot" : gap < 0 ? "real" : "same";
  });
  const bySet = <T>(of: (pairs: AuditSample[]) => T): Record<"insults" | "ordinary", T> => {
    const all = answeredPairs.map((p) => p.sample);
    return {
      insults: of(all.filter((x) => x.set !== "ordinary")),
      ordinary: of(all.filter((x) => x.set === "ordinary")),
    };
  };
  const scores = bySet((pairs) => {
    const got = pairs.flatMap((x) => x.scores ?? []);
    return {
      bot: averageScores(got.map((x) => x.bot)),
      real: averageScores(got.map((x) => x.real)),
      n: got.length,
    };
  });
  const swear = bySet((pairs) => {
    const of = (side: "bot" | "real"): number =>
      pairs.filter((x) => replyHas(x[side], "swear")).length / Math.max(1, pairs.length);
    return { bot: of("bot"), real: of("real"), n: pairs.length };
  });
  const flat = (t: string): string => t.trim().replace(/\s*\n\s*/g, " / ");

  // Satire: the judge sees both replies as A and B, the order seeded per pair, and says which
  // one exaggerates the person. Held-out lines of
  // theirs go with each pair, since a judge can't tell exaggeration without the real thing
  let satire: PersonResult["satire"];
  if (style === "turned-up") {
    const verdictsOn = await Promise.all(
      samples
        .filter((s) => !s.bot.startsWith("[failed]") && s.bot.trim() && s.real.trim())
        .map(async (s) => {
          const botIsA = seededRandom(`${args.seed}:satire:${s.ctx}\n${s.real}`)() < 0.5;
          const [a, b] = botIsA ? [s.bot, s.real] : [s.real, s.bot];
          const known = sampleOf(ownLines, SATIRE_LINES)
            .map((l) => `- ${l}`)
            .join("\n");
          const r = await ai
            .complete({
              model: args.judge,
              messages: [
                {
                  role: "user",
                  content: `Real Discord messages from one person:\n${known}\n\nIn a chat:\n${s.ctx}\n\nTwo replies to it, one by them and one by someone doing an exaggerated impression of them:\nA: ${flat(a)}\nB: ${flat(b)}\n\nWhich is the exaggerated version of this person, their attitude pushed further than they push it? Reply with JSON only, no other text: {"exaggerated": "A"}, {"exaggerated": "B"} or {"exaggerated": "same"}.`,
                },
              ],
              json: closedObject({ exaggerated: oneOf(["A", "B", "same"]) }),
              maxTokens: JUDGE_MAX_TOKENS,
              effort: "none",
            })
            .catch(() => null);
          return { answer: r ? readSide(r.text, "exaggerated") : null, botIsA };
        }),
    );
    satire = tallySides(verdictsOn);
  }

  // Parrot: what the sheet names, brought up by nobody else. Needs the export for their habits
  const parrot =
    exportsRead && cloneUserId
      ? await scoreParrot(exportsRead, cloneUserId, persona, samples, peopleNamesList)
      : undefined;

  // Copied: replies to an insult, from either set, that reproduce a real insult sample the plan shows
  const insultLines = Object.values(persona.insultReactions?.samples ?? {}).flatMap(
    (x) => x?.lines ?? [],
  );
  const pushedBack = samples
    .filter((x) => (x.set === "pushback" || x.set === "insult") && !x.bot.startsWith("[failed]"))
    .map((x) => x.bot);
  const copied: PersonResult["copied"] = insultLines.length
    ? {
        n: pushedBack.length,
        replies: pushedBack.flatMap((r) => {
          const sample = copiedSample(r, insultLines);
          return sample ? [{ reply: r, sample }] : [];
        }),
      }
    : undefined;

  // Re-ping labels: the builder's labeller reads the bot's answers on a copy of the label
  // cache, so the builder's file is never written
  let rePing: PersonResult["rePing"];
  const answered = rePingRuns.filter((r) => r.bot.trim() && !r.bot.startsWith("[failed]"));
  if (rePingShares && answered.length) {
    const { emptyLabelCache, labelRePings, passCountsText } = await import("./lib/insultLabels");
    const labelled = await labelRePings(
      answered.map((r): RePingCase => ({
        at: 0,
        // Any gap reads as left on read; the labeller only shows it in minutes
        gapMs: 10 * 60_000,
        before: [...(r.own ? [r.own] : []), r.left],
        ping: { name: r.left.name, text: r.ping },
        answer: r.bot,
      })),
      ai,
      {
        name: cloneName,
        model: labelModel,
        seed: args.seed,
        cache: structuredClone(labelCache ?? emptyLabelCache(labelModel)),
      },
    );
    console.log(`${person}: ${passCountsText("rePing", labelled.counts)}`);
    const got = labelled.labels.filter((l): l is RePingReaction => l !== null);
    rePing = {
      bot: Object.fromEntries(
        RE_PING_REACTIONS.map((k) => [
          k,
          got.filter((l) => l === k).length / Math.max(1, got.length),
        ]),
      ) as Record<RePingReaction, number>,
      real: rePingShares.shares,
      n: got.length,
      agree: answered.filter((r, i) => labelled.labels[i] === r.rolled).length,
      cases: answered.map((r, i) => ({
        left: r.left.text,
        ping: r.ping,
        rolled: r.rolled,
        bot: r.bot,
        label: labelled.labels[i] ?? null,
      })),
    };
  }

  // Moves: the builder's move pass labels the bot's ordinary replies on a copy of the label
  // cache, against the persona's measured shares
  let moves: PersonResult["moves"];
  if (persona.moves && ordinaryReplies.length) {
    const { emptyLabelCache, labelMoves, passCountsText } = await import("./lib/insultLabels");
    const items = ordinaryReplies.map(({ context, bot }): MoveItem => ({
      at: 0,
      context: context.slice(0, -1),
      said: context.at(-1)!,
      answer: bot,
      gate: "",
    }));
    const labelled = await labelMoves(items, ai, {
      name: cloneName,
      model: labelModel,
      seed: args.seed,
      cache: structuredClone(labelCache ?? emptyLabelCache(labelModel)),
    });
    console.log(`${person}: ${passCountsText("move", labelled.counts)}`);
    ordinaryReplies.forEach(({ sample }, i) => (sample.move = labelled.labels[i] ?? null));
    const got = labelled.labels.filter((l): l is ReplyMove => l !== null);
    moves = {
      bot: Object.fromEntries(
        REPLY_MOVES.map((m) => [m, got.filter((l) => l === m).length / Math.max(1, got.length)]),
      ) as Record<ReplyMove, number>,
      real: persona.moves.shares,
      n: got.length,
    };
  }

  const result: PersonResult = {
    person,
    persona: args["persona-name"],
    sheet: {
      baseDescription: persona.baseDescription,
      ...(persona.caricature ? { caricature: persona.caricature } : {}),
      ...(persona.topicNotes ? { topicNotes: persona.topicNotes } : {}),
    },
    real: realRates,
    bot: rates(botReplies),
    lines,
    ...(namedShare ? { named: namedShare } : {}),
    soften: {
      bot: share(
        samples.filter((s) => s.set === "pushback").map((s) => s.bot),
        SOFTEN_RE,
      ),
      real: share(insultAnswers, SOFTEN_RE),
    },
    overusedQuotes,
    overusedWords,
    aiTells: allBot.filter((b) => AI_TELL_RE.test(b)).map((b) => b.slice(0, 80)),
    neverNames,
    drift,
    recognised,
    ...(edge ? { edge } : {}),
    empty: emptyReplies,
    scores,
    swear,
    style,
    ...(parrot ? { parrot } : {}),
    ...(satire ? { satire } : {}),
    echo,
    ...(copied ? { copied } : {}),
    ...(rePing ? { rePing } : {}),
    ...(moves ? { moves } : {}),
    tokens,
    tokensByModel,
    models,
    samples,
    threads,
  };
  writeFileSync(path.join(AUDIT, args.round, `${person}.json`), JSON.stringify(result, null, 1));
  console.log(
    `${person}: recognised ${Math.round(recognised.bot.share * 100)}% of ${recognised.bot.n} (real replies ${Math.round(recognised.real.share * 100)}%), hit back ${edge ? `${Math.round(edge.botHitBack * 100)}% of ${edge.n} (real ${edge.realHitBack === null ? "?" : Math.round(edge.realHitBack * 100)}%)` : "not checked"}, answers to insults harsh ${scores.insults.bot.harsh.toFixed(1)} (real ${scores.insults.real.harsh.toFixed(1)}) and crude ${scores.insults.bot.crude.toFixed(1)} (real ${scores.insults.real.crude.toFixed(1)}), ${emptyReplies.length} empty, ${tokens.input.toLocaleString()} tokens in`,
  );
  if (parrot) console.log(`${person}: ${parrotText(parrot)}`);
  if (args.crosstalk) await runCrosstalk();
}

if (args.person || args.rescore) {
  (args.person ? runPerson(args.person) : rescore()).then(
    () => process.exit(0),
    (err: unknown) => {
      console.error(err instanceof Error ? err.stack : err);
      process.exit(1);
    },
  );
} else {
  runAll();
}
