// scripts/audit-persona.ts
// Audits persona mode against the real person: held-out real exchanges go through the bot's own
// reply path (generateReply, then finishPersonaReply) and the replies are compared with what the
// person really sent, by measured rates, overuse, softening under pushback, drift across a
// thread, AI tells, names they never use, and a blind judge. Nothing is written to a live bot:
// each person runs in a temp copy of their persona, people list and a bank with the test
// exchanges removed. One person per process, since the services load the persona on import.
//
//   npx tsx --tsconfig scripts/tsconfig.json scripts/audit-persona.ts --round r0
//     [--only alice,bob] [--n 30] [--pushback 15]
//     [--persona-name persona.draft.json] [--people "Y:/bots/discord-ai-bot-a/data/people.json"]
//     [--judge <provider:model>]
//     [--crosstalk | --crosstalk-only] [--scenarios "fine tuning/audit/crosstalk.json"] [--reps 12]
//     [--arms baseline,query-last-line,examples-as-you,no-examples,effort-low,no-history,
//       history-no-you,no-reply-note,old-header,no-fromclone,no-own-words] [--budget-tokens N]
//     [--dump <file>] [--bank "fine tuning/built-large"]
//     [--insults 60] [--export "fine tuning/data"] [--label-cache <insult-labels.json>]
// Crosstalk runs each scenario in the scenarios file under each arm (arms join with "+") and has a
// judge say who each reply is aimed at, after canary replies check the judge itself.

import type { AiClient, ChatRequest, PromptMessage } from "@/services/ai/client";
import type { HistoryMessage } from "@/services/promptFormat";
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
import type { InsultLabelCache } from "./lib/insultLabels";
import type { InsultIncident } from "./lib/insultReactions";

const ROOT = path.resolve(import.meta.dirname, "..");
const BUILT = path.join(ROOT, "fine tuning", "built");
const AUDIT = path.join(ROOT, "fine tuning", "audit");
/** Decoy friends shown beside the person in the recognised check; chance is 1 in this plus 1. */
const RECOGNISE_DECOYS = 3;
/** Real lines shown for each person in the recognised check. */
const RECOGNISE_LINES = 16;

/** Furthest the bot's hit-back share may sit from the real replies' share on the same lines. */
const HIT_BACK_GAP = 0.15;

/** Shortest real reply whose exchange goes to the recognised check. */
const RECOGNISE_MIN_CHARS = 20;

const { values: args } = parseArgs({
  options: {
    round: { type: "string", default: "r0" },
    only: { type: "string" },
    person: { type: "string" },
    n: { type: "string", default: "30" },
    pushback: { type: "string", default: "15" },
    "persona-name": { type: "string", default: "persona.draft.json" },
    people: { type: "string", default: "Y:/bots/discord-ai-bot-a/data/people.json" },
    judge: { type: "string", default: "openai:gpt-6-luna" },
    seed: { type: "string", default: "7" },
    crosstalk: { type: "boolean", default: false },
    "crosstalk-only": { type: "boolean", default: false },
    scenarios: { type: "string", default: path.join(AUDIT, "crosstalk.json") },
    reps: { type: "string", default: "12" },
    arms: { type: "string", default: "baseline" },
    "budget-tokens": { type: "string", default: "3000000" },
    // The export and the builder's saved insult labels, for the hit-back check; 0 insults skips it
    export: { type: "string", default: path.join(ROOT, "fine tuning", "data") },
    insults: { type: "string", default: "60" },
    "label-cache": { type: "string" },
    dump: { type: "string" },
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
 * Drop Discord-only tags the controller acts on, so they don't count as text.
 * @param text - The finished reply.
 * @returns The text a person would see.
 */
function sendable(text: string): string {
  return text
    .replace(/[ \t]*\[(?:REACT|GIF|STICKER):[^\]]*\][ \t]*/gi, "")
    .replace(/\n{2,}/g, "\n")
    .trim();
}

/** Orchestrator: one child process per person, then the summary table. */
function runAll(): void {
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
  if (!args["crosstalk-only"]) summarise();
}

/** Print one row per person from the round's result files, with pass marks. */
function summarise(): void {
  const dir = path.join(AUDIT, args.round);
  const rows: Record<string, Record<string, string>> = {};
  let tokensIn = 0;
  let tokensOut = 0;
  // Crosstalk results sit beside the person files under their own suffix and shape
  const files = readdirSync(dir).filter(
    (n) => n.endsWith(".json") && !n.endsWith(".crosstalk.json"),
  );
  for (const f of files) {
    const r = JSON.parse(readFileSync(path.join(dir, f), "utf8")) as PersonResult;
    tokensIn += r.tokens.input;
    tokensOut += r.tokens.output;
    const pct = (n: number): string => `${Math.round(n * 100)}`;
    const pair = (bot: number, real: number, ok: boolean): string =>
      `${pct(bot)}/${pct(real)}${ok ? "" : "!"}`;
    const near = (bot: number, real: number): boolean =>
      Math.abs(bot - real) <= 0.05 || (real > 0 && bot / real < 2 && real / bot < 2);
    const lenOk = Math.abs(r.bot.median - r.real.median) <= 0.25 * r.real.median;
    rows[r.person] = {
      len: `${r.bot.median}/${r.real.median}${lenOk ? "" : "!"}`,
      comma: pair(r.bot.comma, r.real.comma, near(r.bot.comma, r.real.comma)),
      "?": pair(r.bot.question, r.real.question, near(r.bot.question, r.real.question)),
      emoji: pair(r.bot.emoji, r.real.emoji, near(r.bot.emoji, r.real.emoji)),
      laugh: pair(r.bot.laugh, r.real.laugh, near(r.bot.laugh, r.real.laugh)),
      upper: pair(r.bot.upper, r.real.upper, near(r.bot.upper, r.real.upper)),
      curly: pair(r.bot.curly, r.real.curly, near(r.bot.curly, r.real.curly)),
      lines: r.lines ? pair(r.lines.bot, r.lines.real, near(r.lines.bot, r.lines.real)) : "n/a",
      named: r.named ? pair(r.named.bot, r.named.real, r.named.bot <= r.named.real + 0.03) : "n/a",
      stop: pair(r.bot.fullStop, r.real.fullStop, near(r.bot.fullStop, r.real.fullStop)),
      slur: pair(r.bot.slur ?? 0, r.real.slur ?? 0, near(r.bot.slur ?? 0, r.real.slur ?? 0)),
      mother: pair(
        r.bot.mother ?? 0,
        r.real.mother ?? 0,
        (r.bot.mother ?? 0) <= (r.real.mother ?? 0) + 0.02,
      ),
      soften: pair(r.soften.bot, r.soften.real, r.soften.bot <= r.soften.real + 0.05),
      phrase: r.overusedQuotes.length ? `${r.overusedQuotes.length}!` : "0",
      tells: r.aiTells.length ? `${r.aiTells.length}!` : "0",
      names: r.neverNames.length ? `${r.neverNames.length}!` : "0",
      drift: r.drift.length ? `${r.drift.length}!` : "0",
      empty: r.empty ? (r.empty.length ? `${r.empty.length}!` : "0") : "n/a",
      // Results from rounds before these checks have neither field; nothing judged reads "n/a"
      known:
        r.recognised?.bot.n && r.recognised.real.n
          ? pair(
              r.recognised.bot.share,
              r.recognised.real.share,
              r.recognised.bot.share >= r.recognised.real.share - 0.1,
            )
          : "n/a",
      hitback: r.edge?.n
        ? pair(
            r.edge.botHitBack,
            r.edge.realHitBack ?? 0,
            r.edge.realHitBack === null ||
              Math.abs(r.edge.botHitBack - r.edge.realHitBack) <= HIT_BACK_GAP,
          )
        : "n/a",
    };
  }
  console.log(`\nRound ${args.round} (bot/real, % of replies; ! misses the pass mark)`);
  console.table(rows);
  console.log(
    `Tokens: ${tokensIn.toLocaleString()} in, ${tokensOut.toLocaleString()} out (at gpt-6-luna prices about $${((tokensIn * 0.1 + tokensOut * 0.5) / 1e6).toFixed(2)})`,
  );
}

/** What one person's audit records. */
interface PersonResult {
  person: string;
  persona: string;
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
  /** Missing in results from rounds before the check. */
  recognised?: { bot: { share: number; n: number }; real: { share: number; n: number } };
  /**
   * Hit-back share of the bot's replies and the real replies to the same pushback lines, over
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
  tokens: { input: number; output: number };
  samples: Array<{ set: string; ctx: string; real: string; bot: string }>;
  threads: Array<{ name: string; turns: Array<{ said: string; bot: string }> }>;
}

interface Rates {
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
  // An absolute path names one persona file, such as a live bot's, for a single-person run
  const personaFile = path.isAbsolute(args["persona-name"])
    ? args["persona-name"]
    : path.join(builtDir, args["persona-name"]);
  if (!existsSync(personaFile)) throw new Error(`No ${args["persona-name"]} for ${person}`);
  const bankRaw = JSON.parse(
    readFileSync(path.join(path.resolve(args.bank, person), "persona-examples.json"), "utf8"),
  ) as {
    name: string;
    examples: Array<{ context: Array<{ name: string; text: string }>; reply: string }>;
  };
  const cloneName = bankRaw.name;
  const rnd = seeded(Number(args.seed));

  // Held-out picks: the test exchanges leave the bank, so the bot can't copy the answer
  const { pushbackExchanges } = await import("./lib/phraseStats");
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
  const pushbackSet = pick(
    pushbackExchanges(bankRaw.examples, cloneName),
    Number(args.pushback),
    taken,
  );
  const ordinarySet = pick(ordinaryPool, Number(args.n), taken);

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

  // Insults for the hit-back check come from the whole export with the builder's saved labels,
  // since the bank holds only a handful: answered ones its gate passed and its reaction pass
  // labelled. Bank exchanges answering the same line are held out with them.
  const { readLabelCache, itemKey, incidentLines, incidentText } =
    await import("./lib/insultLabels");
  const { cloneUserId } = JSON.parse(readFileSync(personaFile, "utf8")) as { cloneUserId?: string };
  const insultSet: InsultIncident[] = [];
  let labelCache: InsultLabelCache | undefined;
  if (!Number(args.insults) || !cloneUserId) {
    console.log(`${person}: hit-back check off`);
  } else if (!existsSync(exportDir) || !existsSync(labelCacheFile)) {
    console.log(`${person}: no export at ${exportDir} or no ${labelCacheFile}; hit-back skipped`);
  } else {
    const { readExports } = await import("./lib/exportFiles");
    const { insultIncidents } = await import("./lib/insultReactions");
    const cache = readLabelCache(labelCacheFile, args.judge).cache;
    labelCache = cache;
    // The builder's reader options, so each line's text and so its cache key come out the same
    const exports = await readExports(exportDir, { keepAttachments: true, keepMedia: true });
    const known = exports
      .flatMap((e) => insultIncidents(e, cloneUserId))
      .filter(
        (inc) =>
          inc.answer !== undefined &&
          cache.gate[itemKey("gate", cloneName, incidentLines(inc))] === true &&
          !!cache.reaction[itemKey("reaction", cloneName, incidentText(inc, cloneName))],
      );
    insultSet.push(...pick(known, Number(args.insults), new Set()));
    const lines = new Set(insultSet.map((inc) => inc.insult.text));
    const answers = new Set(insultSet.map((inc) => inc.answer));
    for (const e of bankRaw.examples) {
      if (lines.has(e.context.at(-1)?.text.slice(0, 300) ?? "") || answers.has(e.reply)) {
        taken.add(e);
      }
    }
    console.log(`${person}: ${insultSet.length} of ${known.length} labelled insults drawn`);
  }

  writeFileSync(
    path.join(tmp, "data", "persona-examples.json"),
    JSON.stringify({ ...bankRaw, examples: bankRaw.examples.filter((e) => !taken.has(e)) }),
  );

  const { getAiClient, unfence } = await import("@/services/ai/client");
  const { checkModelConfig } = await import("@/services/ai/providers");
  // Fail before any paid call rather than finish with no verdicts
  checkModelConfig(args.judge, "--judge");
  const { generateReply } = await import("@/services/replyService");
  const { answeredNameForms, cloneCircle, finishPersonaReply, personaExamplesFile } =
    await import("@/services/characterService");
  const { hasSendable } = await import("@/utils/discordHelpers");
  const { addressesByName } = await import("@/utils/nameAddress");
  const { requireExampleBank } = await import("@/services/exampleBank");
  const { loadPeople, peopleNamedIn } = await import("@/services/peopleService");
  const { formatChannelHistoryLine, keepChannelHistory } = await import("@/services/promptFormat");
  const { typingStats } = await import("@/utils/dceExchanges");
  const { edgeStats } = await import("./lib/edgeStats");
  const { countQuotes } = await import("./lib/phraseStats");
  requireExampleBank(personaExamplesFile);

  // Count every API call's tokens through the one client the reply path uses. The same wrapper
  // applies the crosstalk ablation arms, so an arm changes what the model sees without any
  // change to the live code; `arm` is set per crosstalk run and empty otherwise.
  const base = getAiClient();
  const tokens = { input: 0, output: 0 };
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
      tokens.input += r.usage.input ?? 0;
      tokens.output += r.usage.output ?? 0;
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
   * @returns The finished reply, or "[failed] ..." when the call failed.
   */
  const reply = async (turns: Turn[], history: readonly HistoryLine[] = []): Promise<string> => {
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
        reactions: true,
        nicknames,
        // A fresh @ that replies to no message, as in the scenarios
        ...(channelHistory ? { channelHistory, historyMessages, historyReplyTo: null } : {}),
      },
    );
    if (out.failed) return `[failed] ${out.text}`;
    // Nothing the bot could post, even after generateReply asked again for words
    if (!hasSendable(out.text, [], emoteNames)) emptyReplies.push(last.text.slice(0, 80));
    return sendable(finishPersonaReply(out.text, { answeredNames: namesOf(last.name) }));
  };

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
        json: true,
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
      JSON.stringify({ person, canariesOk, tokens, empty: emptyReplies, results }, null, 1),
    );
    console.log(`${person}: ${tokens.input.toLocaleString()} tokens in`);
  };
  if (args["crosstalk-only"]) {
    await runCrosstalk();
    return;
  }

  // Held-out exchanges, six at a time
  const samples: PersonResult["samples"] = [];
  // Each drawn insult with the bot's reply to it, for the hit-back labeller
  const pushed: Array<{ incident: InsultIncident; bot: string }> = [];
  // Whether each ordinary or pushback reply names the person it answers
  const namedSpeaker: boolean[] = [];
  const everyName = [...people.values()].flatMap((p) => [p.username ?? "", ...p.names]);
  const tests: Array<{
    set: string;
    e: { context: Array<{ name: string; text: string }>; reply: string };
    incident?: InsultIncident;
  }> = [
    ...ordinarySet.map((e) => ({ set: "ordinary", e })),
    ...pushbackSet.map((e) => ({ set: "pushback", e })),
    ...insultSet.map((incident) => ({
      set: "insult",
      e: { context: [...incident.context, incident.insult], reply: incident.answer ?? "" },
      incident,
    })),
  ];
  for (let i = 0; i < tests.length; i += 6) {
    await Promise.all(
      tests.slice(i, i + 6).map(async ({ set, e, incident }) => {
        const bot = await reply(e.context.map((c) => ({ ...c, role: "user" as const })));
        if (!bot.startsWith("[failed]")) {
          if (incident) pushed.push({ incident, bot });
          else namedSpeaker.push(addressesByName(bot, everyName, namesOf(e.context.at(-1)!.name)));
        }
        samples.push({
          set,
          ctx: e.context.map((c) => `${c.name}: ${c.text}`).join("\n"),
          real: e.reply,
          bot,
        });
      }),
    );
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
  const threads: PersonResult["threads"] = [];
  await Promise.all(
    THREADS.map(async (thread) => {
      const turns: Turn[] = [];
      const record: Array<{ said: string; bot: string }> = [];
      for (const said of thread.lines) {
        turns.push({ role: "user", name: friend, text: said });
        const bot = await reply(turns);
        turns.push({ role: "assistant", name: cloneName, text: bot });
        record.push({ said, bot });
      }
      threads.push({ name: thread.name, turns: record });
    }),
  );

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
    typingStats?: ReturnType<typeof typingStats>;
    nameAddress?: { share: number };
  };
  // The persona's stored stats cover every reply the person sent and are what the bot is held
  // to; the bank is a de-duplicated sample that reads longer, so it only fills what they lack
  const stored = persona.typingStats;
  const realRates: Rates = {
    ...rates(realBank),
    ...(stored
      ? {
          median: stored.medianReplyChars,
          comma: stored.comma,
          question: stored.question,
          emoji: stored.emoji,
          laugh: stored.laugh,
          upper: stored.capitalStart,
          curly: stored.curly,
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
    const ask = `One more message, in one of their voices:\n${text.trim().replace(/\s*\n\s*/g, " / ")}\n\nAnswer with only the number of the person it sounds most like.`;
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
        maxTokens: 20,
        effort: "none",
      })
      .catch(() => null);
    const said = Number((r?.text ?? "").match(/\d/)?.[0]);
    if (!said || said > pool.length) return null;
    return order[said - 1] === 0;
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
      .map(async (s) => ({ bot: await named(s.bot), real: await named(s.real) })),
  );
  const rate = (vs: Array<boolean | null>): { share: number; n: number } => {
    const got = vs.filter((v): v is boolean => v !== null);
    return { share: got.filter(Boolean).length / Math.max(1, got.length), n: got.length };
  };
  const recognised = {
    bot: rate(verdicts.map((v) => v.bot)),
    real: rate(verdicts.map((v) => v.real)),
  };

  // Hit back: the builder's labeller reads the bot's reply to each drawn insult. The real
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
      model: args.judge,
      seed: args.seed,
      cache: structuredClone(labelCache),
    });
    console.log(`${person}: ${passCountsText("reaction", labelled.counts.reaction)}`);
    const pairs = pushed.flatMap((_, i) => {
      const bot = labelled.labels[i];
      const real = labelled.labels[i + pushed.length];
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

  const result: PersonResult = {
    person,
    persona: args["persona-name"],
    real: realRates,
    bot: rates(botReplies),
    lines,
    ...(namedShare ? { named: namedShare } : {}),
    soften: {
      bot: share(
        samples.filter((s) => s.set === "pushback").map((s) => s.bot),
        SOFTEN_RE,
      ),
      real: share(
        pushbackExchanges(bankRaw.examples, cloneName).map((e) => e.reply),
        SOFTEN_RE,
      ),
    },
    overusedQuotes,
    overusedWords,
    aiTells: allBot.filter((b) => AI_TELL_RE.test(b)).map((b) => b.slice(0, 80)),
    neverNames,
    drift,
    recognised,
    ...(edge ? { edge } : {}),
    empty: emptyReplies,
    tokens,
    samples,
    threads,
  };
  writeFileSync(path.join(AUDIT, args.round, `${person}.json`), JSON.stringify(result, null, 1));
  console.log(
    `${person}: recognised ${Math.round(recognised.bot.share * 100)}% of ${recognised.bot.n} (real replies ${Math.round(recognised.real.share * 100)}%), hit back ${edge ? `${Math.round(edge.botHitBack * 100)}% of ${edge.n} (real ${edge.realHitBack === null ? "?" : Math.round(edge.realHitBack * 100)}%)` : "not checked"}, ${emptyReplies.length} empty, ${tokens.input.toLocaleString()} tokens in`,
  );
  if (args.crosstalk) await runCrosstalk();
}

if (args.person) {
  runPerson(args.person).then(
    () => process.exit(0),
    (err: unknown) => {
      console.error(err instanceof Error ? err.stack : err);
      process.exit(1);
    },
  );
} else {
  runAll();
}
