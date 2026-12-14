// scripts/audit-persona.ts
// Audits persona mode against the real person: held-out real exchanges go through the bot's own
// reply path (generateReply, then finishPersonaReply) and the replies are compared with what the
// person really sent, by measured rates, overuse, softening under pushback, drift across a
// thread, AI tells, names they never use, and a blind judge. Nothing is written to a live bot:
// each person runs in a temp copy of their persona, people list and a bank with the test
// exchanges removed. One person per process, since the services load the persona on import.
//
//   npx tsx --tsconfig scripts/tsconfig.json scripts/audit-persona.ts --round r0
//     [--only abuffaloherd,gentleman_nathan] [--n 30] [--pushback 15]
//     [--persona-name persona.draft.json] [--people "Y:/bots/gpt-bot-a/data/people.json"]
//     [--judge <provider:model>]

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

const ROOT = path.resolve(import.meta.dirname, "..");
const BUILT = path.join(ROOT, "fine tuning", "built");
const AUDIT = path.join(ROOT, "fine tuning", "audit");

const { values: args } = parseArgs({
  options: {
    round: { type: "string", default: "r0" },
    only: { type: "string" },
    person: { type: "string" },
    n: { type: "string", default: "30" },
    pushback: { type: "string", default: "15" },
    "persona-name": { type: "string", default: "persona.draft.json" },
    people: { type: "string", default: "Y:/bots/gpt-bot-a/data/people.json" },
    judge: { type: "string", default: "openai:gpt-6-luna" },
    seed: { type: "string", default: "7" },
  },
});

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
  mkdirSync(path.join(AUDIT, args.round), { recursive: true });
  for (const p of people) {
    console.log(`\n=== ${p}`);
    const passOn = Object.entries(args)
      .filter(([k, v]) => k !== "only" && typeof v === "string")
      .flatMap(([k, v]) => [`--${k}`, v]);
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
  summarise();
}

/** Print one row per person from the round's result files, with pass marks. */
function summarise(): void {
  const dir = path.join(AUDIT, args.round);
  const rows: Record<string, Record<string, string>> = {};
  let tokensIn = 0;
  let tokensOut = 0;
  for (const f of readdirSync(dir).filter((n) => n.endsWith(".json"))) {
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
      judge: `${pct(r.judge.fooled)}%${r.judge.fooled >= 0.35 ? "" : "!"}`,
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
  soften: { bot: number; real: number };
  overusedQuotes: Array<{ quote: string; bot: number; real: number }>;
  overusedWords: string[];
  aiTells: string[];
  neverNames: string[];
  drift: Array<{ thread: string; phrase: string; turns: number }>;
  judge: { fooled: number; n: number; saidA: number };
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
    readFileSync(path.join(builtDir, "persona-examples.json"), "utf8"),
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
  writeFileSync(
    path.join(tmp, "data", "persona-examples.json"),
    JSON.stringify({ ...bankRaw, examples: bankRaw.examples.filter((e) => !taken.has(e)) }),
  );
  process.env.BOT_MODE = "persona";
  process.env.BOT_LOCALE = "en-NZ";
  process.env.LOG_LEVEL = "warn";
  delete process.env.PERSONA_FILE;
  process.chdir(tmp);

  const { getAiClient } = await import("@/services/ai/client");
  const { checkModelConfig } = await import("@/services/ai/providers");
  // Fail before any paid call rather than finish with no verdicts
  checkModelConfig(args.judge, "--judge");
  const { generateReply } = await import("@/services/replyService");
  const { finishPersonaReply, personaExamplesFile } = await import("@/services/characterService");
  const { requireExampleBank } = await import("@/services/exampleBank");
  const { loadPeople } = await import("@/services/peopleService");
  const { typingStats } = await import("@/utils/dceExchanges");
  const { edgeStats } = await import("./lib/edgeStats");
  const { countQuotes } = await import("./lib/phraseStats");
  requireExampleBank(personaExamplesFile);

  // Count every API call's tokens through the one client the reply path uses
  const base = getAiClient();
  const tokens = { input: 0, output: 0 };
  const ai: typeof base = {
    ...base,
    complete: async (req) => {
      const r = await base.complete(req);
      tokens.input += r.usage.input ?? 0;
      tokens.output += r.usage.output ?? 0;
      return r;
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

  interface Line {
    name: string;
    text: string;
  }
  type Turn = Line & { role: "user" | "assistant" };
  /**
   * One reply through the live path, for a thread of turns ending in a user line.
   * @param turns - The thread so far, oldest first.
   * @returns The finished reply, or "[failed] ..." when the call failed.
   */
  const reply = async (turns: Turn[]): Promise<string> => {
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
    const speakers = [...new Set(turns.filter((t) => t.role === "user").map((t) => t.name))];
    const nicknames = speakers.flatMap((s) => {
      const who = byUsername.get(s.toLowerCase());
      return who && (who.nickname || who.names.length)
        ? [{ username: s, nickname: who.nickname, called: who.names }]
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
      },
    );
    if (out.failed) return `[failed] ${out.text}`;
    return sendable(finishPersonaReply(out.text));
  };

  // Held-out exchanges, six at a time
  const samples: PersonResult["samples"] = [];
  const tests = [
    ...ordinarySet.map((e) => ({ set: "ordinary", e })),
    ...pushbackSet.map((e) => ({ set: "pushback", e })),
  ];
  for (let i = 0; i < tests.length; i += 6) {
    await Promise.all(
      tests.slice(i, i + 6).map(async ({ set, e }) => {
        const bot = await reply(e.context.map((c) => ({ ...c, role: "user" as const })));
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
  const friend = cloneName.toLowerCase() === "wobkobi" ? "csonic235" : "wobkobi";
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
  // An ignored insult sent no text, so it has no typing to measure
  const botReplies = samples.map((s) => s.bot);
  const realBank = bankRaw.examples.map((e) => e.reply);
  const share = (texts: string[], re: RegExp): number =>
    texts.filter((t) => re.test(t)).length / Math.max(1, texts.length);

  // Quotes from the persona: how much more often the bot says them than the person does
  const persona = JSON.parse(readFileSync(personaFile, "utf8")) as {
    baseDescription: string;
    caricature?: string;
  };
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

  // Blind judge: real and bot reply in random order, which one did the person send?
  let fooled = 0;
  let judged = 0;
  // Share of "A" verdicts: far from half means the judge leans on position, not the text
  let saidA = 0;
  let judgeFailures = 0;
  await Promise.all(
    samples.map(async (s) => {
      if (s.bot.startsWith("[failed]")) return;
      const botFirst = rnd() < 0.5;
      const [a, b] = botFirst ? [s.bot, s.real] : [s.real, s.bot];
      // A judge call that fails costs one verdict, not the person's whole audit
      const r = await ai
        .complete({
          model: args.judge,
          messages: [
            {
              role: "user",
              content: `A Discord group chat, then two possible next messages from ${cloneName}. One is what they really sent; the other is an imitation. Answer with only A or B: which is real?\n\n${s.ctx}\n\nA: ${a}\n\nB: ${b}`,
            },
          ],
          maxTokens: 50,
          effort: "none",
        })
        .catch((err: unknown) => {
          judgeFailures++;
          if (judgeFailures === 1) {
            console.warn(`Judge call failed: ${err instanceof Error ? err.message : String(err)}`);
          }
          return null;
        });
      const said = (r?.text ?? "").trim().toUpperCase().replace(/\W/g, "");
      if (said !== "A" && said !== "B") return;
      judged++;
      if (said === "A") saidA++;
      if ((said === "A") === botFirst) fooled++;
    }),
  );

  const result: PersonResult = {
    person,
    persona: args["persona-name"],
    real: rates(realBank),
    bot: rates(botReplies),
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
    judge: { fooled: judged ? fooled / judged : 0, n: judged, saidA: judged ? saidA / judged : 0 },
    tokens,
    samples,
    threads,
  };
  writeFileSync(path.join(AUDIT, args.round, `${person}.json`), JSON.stringify(result, null, 1));
  console.log(
    `${person}: judge fooled ${Math.round(result.judge.fooled * 100)}% of ${judged}${judgeFailures ? ` (${judgeFailures} judge calls failed)` : ""}, ${tokens.input.toLocaleString()} tokens in`,
  );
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
