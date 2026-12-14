// scripts/build-persona.ts
// Builds a persona from DiscordChatExporter JSON exports: an example bank of the person's real
// exchanges with embeddings (persona-examples.json), and with --describe a draft persona file
// (persona.draft.json) whose description, styleRules and caricature the model writes from
// their messages, for review before it becomes persona.json. --describe-only redrafts
// the persona file without rebuilding the bank. With BOT_LOCALE set in .env, the description
// is spelt for that locale.
//
//   npx tsx scripts/build-persona.ts --export <folder> --user <id|name> --out <folder>
//     [--describe | --describe-only] [--notes "<caricature notes>"] [--name <display name>] [--max 3000]
//     [--model <provider:model>]
//
// Chat calls use --model, else AI_MODEL, as provider:model (see .env.example); embeddings use
// EMBEDDING_MODEL and EMBEDDING_DIMENSIONS, and the bank records the model and vector length.

import { botLocale } from "@/config/locale";
import { type AiClient, createAiClient, modelTraits } from "@/services/ai/client";
import { checkModelConfig } from "@/services/ai/providers";
import { encodeVector } from "@/services/exampleBank";
import type { BankSource, ExampleBankFile } from "@/types/exampleBank";
import { INSULT_REACTIONS, type InsultReaction, type InsultReactions } from "@/types/persona";
import {
  CHAT_TYPES,
  cleanContent,
  collectExchanges,
  type DceExport,
  DceExportParser,
  exchangeText,
  newestId,
  resolveTarget,
  type TimedExchange,
  typingStats,
  type TypingStats,
} from "@/utils/dceExchanges";
import { getOptional } from "@/utils/env";
import { edgeStats } from "./lib/edgeStats";
import {
  type InsultIncident,
  insultIncidents,
  type ReactionShares,
  reactionShares,
} from "./lib/insultReactions";
import {
  countQuotes,
  type PhraseMessage,
  pushbackExchanges,
  type RepeatedPhrase,
  repeatedPhrases,
} from "./lib/phraseStats";

import { createReadStream, mkdirSync, readdirSync, writeFileSync } from "fs";
import path from "path";
import { parseArgs } from "util";

/** Embedding model when EMBEDDING_MODEL is unset; the bank records which one it used. */
const DEFAULT_EMBEDDING_MODEL = "openai:text-embedding-3-small";
/**
 * Vector length asked for when EMBEDDING_DIMENSIONS is unset: 512 of text-embedding-3-small's
 * 1536, a third of the file size for little loss in ranking. Only models that can shorten
 * their vectors honour it; the bank records the length that came back.
 */
const DEFAULT_EMBEDDING_DIMENSIONS = 512;
/** Inputs per embeddings request; far under the API's 2048-input and 300k-token caps. */
const EMBED_BATCH = 256;
/**
 * Exchanges shown to the model when drafting the description: mostly ones with context and a
 * reply long enough to carry an opinion or a joke, where character shows, plus random ones
 * for the everyday texture. Short context-free replies ("lol", "oh") say little about who
 * someone is.
 */
const DESCRIBE_SUBSTANTIVE = 220;
const DESCRIBE_RANDOM = 100;
/** Shortest reply counted as substantive. */
const SUBSTANTIVE_REPLY_CHARS = 25;
/** Fewest messages a quote in the draft should appear in before it reads as a habit. */
const QUOTE_MIN_USES = 3;
/** Most pushback exchanges shown when drafting: enough to show a pattern, not every argument. */
const DESCRIBE_PUSHBACK = 40;
/** Drafts the description when neither --model nor AI_MODEL is given. */
const DEFAULT_DRAFT_MODEL = "openai:gpt-6.1-terra";
/**
 * Labels each insult's reaction: a short judgement, so AI_MODEL (the bot's own chat model) or
 * else OpenAI's cheap model does it.
 */
const LABEL_MODEL = getOptional("AI_MODEL", "openai:gpt-6-luna");
/** Per-try timeout for the script's model calls. */
const SCRIPT_TIMEOUT_MS = 10 * 60 * 1000;
/** Insults per labelling request. */
const LABEL_BATCH = 40;
/** Fewest labelled death wishes before they get rates of their own. */
const KYS_MIN = 8;
/** Labelled insults shown when drafting, spread across the reactions. */
const DESCRIBE_INSULTS = 40;

const { values: args } = parseArgs({
  options: {
    export: { type: "string" },
    user: { type: "string" },
    out: { type: "string" },
    name: { type: "string" },
    max: { type: "string", default: "3000" },
    describe: { type: "boolean", default: false },
    "describe-only": { type: "boolean", default: false },
    notes: { type: "string" },
    model: { type: "string" },
  },
});

/**
 * Stream one export file through {@link DceExportParser}. The stream's utf-8 decoding keeps a
 * character split across chunks whole.
 * @param file - Path to the export.
 * @returns The parsed export.
 * @throws {Error} Naming the file, when it is unreadable or not an export.
 */
async function readExport(file: string): Promise<DceExport> {
  const parser = new DceExportParser();
  try {
    for await (const chunk of createReadStream(file, { encoding: "utf-8" })) {
      parser.push(chunk as string);
    }
    return parser.finish();
  } catch (err) {
    throw new Error(`Could not read ${file}: ${(err as Error).message}`, { cause: err });
  }
}

/**
 * Read every .json file in the export folder (not recursive).
 * @param folder - Folder holding DiscordChatExporter JSON files.
 * @returns The parsed exports.
 * @throws {Error} When the folder has no export files, or one cannot be read.
 */
async function readExports(folder: string): Promise<DceExport[]> {
  const files = readdirSync(folder).filter((f) => f.toLowerCase().endsWith(".json"));
  const exports: DceExport[] = [];
  for (const f of files) {
    const parsed = await readExport(path.join(folder, f));
    console.log(`Read ${parsed.messages.length} messages from ${f}`);
    exports.push(parsed);
  }
  if (!exports.length) throw new Error(`No DiscordChatExporter JSON files in ${folder}`);
  return exports;
}

/**
 * Every human chat message in the exports, reduced for {@link repeatedPhrases}. A generator,
 * so the whole group's messages are never copied into one array.
 * @param exports - The parsed exports.
 * @yields {PhraseMessage} Author, cleaned text and UTC day of each message.
 */
function* phraseMessages(exports: readonly DceExport[]): Generator<PhraseMessage> {
  for (const e of exports) {
    for (const m of e.messages) {
      if (m.author.isBot || !CHAT_TYPES.has(m.type)) continue;
      yield { authorId: m.author.id, text: cleanContent(m), day: m.timestamp.slice(0, 10) };
    }
  }
}

/**
 * Embed every exchange in batches, logging progress.
 * @param ai - Client.
 * @param model - Embedding model string.
 * @param requested - Vector length to ask for, where the model can shorten its vectors.
 * @param texts - Text per exchange.
 * @returns base64 vectors in input order, and their length.
 * @throws {Error} If the vectors do not all have one length, which no bank can hold.
 */
async function embedAll(
  ai: AiClient,
  model: string,
  requested: number,
  texts: string[],
): Promise<{ vectors: string[]; dimensions: number }> {
  const vectors: string[] = [];
  let dimensions = 0;
  for (let start = 0; start < texts.length; start += EMBED_BATCH) {
    const batch = texts.slice(start, start + EMBED_BATCH);
    const embedded = await ai.embed({ model, texts: batch, dimensions: requested });
    for (const vec of embedded) {
      dimensions ||= vec.length;
      if (vec.length !== dimensions) {
        throw new Error(`${model} returned vectors of ${dimensions} and ${vec.length} dimensions`);
      }
      vectors.push(encodeVector(vec));
    }
    console.log(`  embedded ${Math.min(start + EMBED_BATCH, texts.length)}/${texts.length}`);
  }
  return { vectors, dimensions };
}

/**
 * Pick `count` items at random without replacement.
 * @param items - Pool.
 * @param count - How many.
 * @returns The sample.
 */
function sample<T>(items: readonly T[], count: number): T[] {
  const copy = [...items];
  for (let i = copy.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [copy[i], copy[j]] = [copy[j]!, copy[i]!];
  }
  return copy.slice(0, count);
}

/** What the draft is written from, beyond the sampled exchanges. */
interface DraftEvidence {
  /** Measured typing habits, so the description states them exactly. */
  stats: TypingStats;
  /** What they really repeat; the only source of quoted catchphrases. */
  phrases: readonly RepeatedPhrase[];

  /** Exchanges where someone insulted or challenged them, from {@link pushbackExchanges}. */
  pushback: readonly TimedExchange[];
  /** Measured reactions to insults, including the ones they never answered. */
  reactions?: InsultReactions;
  /** Labelled insults to show, the unanswered ones too. */
  insults: ReadonlyArray<{ incident: InsultIncident; label: InsultReaction }>;
}

/** How each reaction reads to the models, in labels and in the draft evidence. */
const REACTION_WORDS: Record<InsultReaction, string> = {
  hitBack: "hit back (insulted, roasted or threatened them back)",
  brushOff: "brushed it off (flat, dismissive or deadpan, played along, laughed it off)",
  hurt: "was hurt (offended, sulky, upset, put out)",
  concede: "backed down (apologised, agreed they were wrong, gave in)",
  ignore: "ignored it (said nothing, or carried on with something else)",
};

/**
 * One insult as the labelling and drafting models read it.
 * @param incident - The insult.
 * @param name - The person's username.
 * @returns The lines, ending with their answer or that they said nothing.
 */
function incidentText(incident: InsultIncident, name: string): string {
  const lines = [...incident.context, incident.insult].map((l) => `${l.name}: ${l.text}`);
  lines.push(
    incident.answer === undefined
      ? `(${name} said nothing in the next 5 minutes)`
      : `${name}: ${incident.answer}`,
  );
  return lines.join("\n");
}

/**
 * Label how the person reacted to each insult. The finder works on words, so a "cunt" aimed
 * at a client or a friendly "shut up" also turns up; the model marks those null.
 * @param ai - Client.
 * @param name - The person's username.
 * @param incidents - The insults found.
 * @returns One label per incident, null where it wasn't really an insult at them.
 */
async function labelIncidents(
  ai: AiClient,
  name: string,
  incidents: readonly InsultIncident[],
): Promise<Array<InsultReaction | null>> {
  const labels: Array<InsultReaction | null> = [];
  const system = [
    `Each numbered item is a Discord moment: a few lines of chat, then a line that may insult ${name}, then what ${name} did next.`,
    `For each, decide whether that line really insults or attacks ${name} (rough banter counts; a swear aimed at someone else or a thing does not). If it does, label ${name}'s reaction:`,
    ...INSULT_REACTIONS.map((r) => `- ${r}: ${REACTION_WORDS[r]}`),
    `If it doesn't insult ${name}, the label is null. A death wish ("kys") answered with a flat "yea" or "ok" is brushOff, not concede.`,
    `Reply with a JSON object: {"labels": [...]}, one label per item, in order.`,
  ].join("\n");
  for (let i = 0; i < incidents.length; i += LABEL_BATCH) {
    const batch = incidents.slice(i, i + LABEL_BATCH);
    const user = batch.map((inc, j) => `${j + 1}.\n${incidentText(inc, name)}`).join("\n\n");
    // A batch whose answer is cut off, not JSON or the wrong length is asked once more, then
    // left unlabelled rather than misaligning the rest
    let got: unknown[] = [];
    for (let attempt = 1; attempt <= 2 && got.length !== batch.length; attempt++) {
      const res = await ai.complete({
        model: LABEL_MODEL,
        messages: [
          { role: "system", content: system },
          { role: "user", content: user },
        ],
        json: true,
        effort: "low",
        maxTokens: 4000,
      });
      let parsed: unknown;
      try {
        parsed = JSON.parse(res.text || "null");
      } catch {
        parsed = null;
      }
      const list = (parsed as { labels?: unknown } | null)?.labels;
      got = Array.isArray(list) ? list : [];
      if (got.length !== batch.length) {
        // A refusal comes back as text with a content-filter finish, so the text says why
        const said = res.finish === "content-filter" ? `, refused: ${res.text.slice(0, 200)}` : "";
        console.warn(
          `Labelling batch ${i / LABEL_BATCH + 1} (attempt ${attempt}): got ${got.length} labels for ${batch.length} items, finish ${res.finish}${said}`,
        );
      }
    }
    for (let j = 0; j < batch.length; j++) {
      const label = got.length === batch.length ? got[j] : null;
      labels.push(
        INSULT_REACTIONS.includes(label as InsultReaction) ? (label as InsultReaction) : null,
      );
    }
  }
  return labels;
}

/**
 * Measured reactions over the labelled insults, with death wishes on their own when there are
 * enough of them.
 * @param incidents - The insults.
 * @param labels - Their labels.
 * @returns The reactions, or undefined when none were labelled.
 */
function measureReactions(
  incidents: readonly InsultIncident[],
  labels: ReadonlyArray<InsultReaction | null>,
): InsultReactions | undefined {
  const all = reactionShares(labels);
  if (!all) return undefined;
  const kys = reactionShares(labels.filter((_, i) => incidents[i]!.kys));
  return kys && kys.n >= KYS_MIN ? { ...all, kys } : all;
}

/**
 * Rates as the draft reads them.
 * @param r - Count and shares.
 * @returns "hit back 40%, ..." over the count.
 */
function sharesText(r: ReactionShares): string {
  return `over ${r.n}: ${INSULT_REACTIONS.map((k) => `${REACTION_WORDS[k].replace(/ \(.*\)$/, "")} ${Math.round(r.shares[k] * 100)}%`).join(", ")}`;
}

/**
 * A share as the draft reads it, with one decimal under 10% so a rare habit doesn't read as none.
 * @param share - Share from 0 to 1.
 * @returns The percentage, or "none".
 */
function shareText(share: number): string {
  return share === 0 ? "none" : `${(share * 100).toFixed(share < 0.1 ? 1 : 0)}%`;
}

/**
 * Ask the chat model for a persona description and a caricature. The evidence covers what a
 * sample can't show: habits they never have, and how they take an insult, since the bot's
 * model otherwise falls back on laughing along, apologising and conceding.
 * @param ai - Client.
 * @param model - Chat model string.
 * @param name - The person's display name.
 * @param exchanges - Their exchanges.
 * @param evidence - Measured habits, repeated phrases and pushback exchanges.
 * @param notes - Caricature notes from --notes, if any.
 * @param locale - Canonical tag from BOT_LOCALE, if set; the description is spelt for it.
 * @returns The drafted fields.
 */
async function draftDescription(
  ai: AiClient,
  model: string,
  name: string,
  exchanges: TimedExchange[],
  evidence: DraftEvidence,
  notes: string | undefined,
  locale: string | undefined,
): Promise<{ baseDescription: string; caricature?: string }> {
  const { stats, phrases, pushback, reactions, insults } = evidence;
  const edge = edgeStats(exchanges.map((ex) => ex.reply));
  const substantive = exchanges.filter(
    (ex) => ex.context.length && ex.reply.length >= SUBSTANTIVE_REPLY_CHARS,
  );
  const picked = new Set(sample(substantive, DESCRIBE_SUBSTANTIVE));
  for (const ex of sample(exchanges, DESCRIBE_RANDOM + DESCRIBE_SUBSTANTIVE)) {
    if (picked.size >= DESCRIBE_SUBSTANTIVE + DESCRIBE_RANDOM) break;
    picked.add(ex);
  }
  const shown = [...picked].sort((a, b) => a.at - b.at).map((ex) => exchangeText(ex, name));
  const pct = (n: number): string => `${Math.round(n * 100)}%`;

  const system = [
    `You write the character sheet for a Discord bot that imitates a real person, ${name}, in their friend group's server. The bot already gets hundreds of their real messages as examples, so it can copy their spelling, slang and message length from those. Your job is the part examples alone don't carry: who ${name} is.`,
    `Read the exchanges (other people's lines, then ${name}'s reply) and write it in the second person ("You are ...", "You always ..."), plain text, no markdown, 300-450 words. Cover:`,
    "- Their role in the group: instigator, hype man, contrarian, the one everyone roasts, the mum friend, the chaos goblin, and so on. Their energy and attitude.",
    "- Their sense of humour: what kind of jokes, bits and running gags they do, and how mean, dark, dry or absurd it gets.",
    "- Hot takes, strong opinions, obsessions and pet hates that come up again and again.",
    "- How they usually treat specific friends, by the usernames in the exchanges: who they roast, back up, flirt with, argue with, or defer to.",
    "- How they take an insult, a \"shut up\" or being told they're wrong, from the measured reactions and the labelled insults: who they hit back at, when they shrug it off, go quiet or let it hurt. Match the measured shares; don't make them softer or harder than they are. Say it plainly.",
    "- What gets them hyped, annoyed or defensive, and how each sounds. If they have a soft side, say exactly when it shows (with whom, in what situation), so it doesn't leak into ordinary replies.",
    "- Signature phrases and reactions, quoted from the repeated phrases list. The bot shows anything named here in nearly every reply, so say how often each comes up: most are a few times a week, not every message.",
    "- How much of what they send is plain (reactions, answers, logistics) and how much is a joke or a bit. Most people's messages are mostly plain; say so if theirs are.",
    "- Custom emotes appear as :name: in the exchanges. If one is a habit, name it exactly as :name:; never quote an emote's name as if it were a word they type.",
    "- One short paragraph on typing habits only (caps, punctuation, bursts), since the examples show the rest.",
    'Be specific and vivid, and commit: write what they do, not what they sometimes might do. No hedges like "can also be" or "occasionally" unless it is genuinely rare. Keep their edge: if they are crude, rude, petty or unhinged, say so plainly rather than softening it.',
    `The bot runs on a model whose reflex is a warm, agreeable assistant: it laughs at everything, apologises, concedes, checks on people and tells them to get some rest. Judge from the exchanges and the measured shares how often ${name} does each. Where they rarely or never do one, write it as a plain rule ("You never apologise in an argument", "You rarely laugh in text"). Don't add rules about anything else they don't do, and end with one line saying they never sound like an AI assistant (no polished paragraphs, bullet lists or offers of help).`,
    "If they use slurs, say which and how often from the measured share, plainly, so the bot keeps them at that rate; a bot never told drifts to none. Never add slurs they don't use.",
    "Only use what the messages show; don't invent facts about their life.",
    `Describe patterns, not moments. The exchanges are a random sample, so a joke, insult or story that appears once in them happened once: describe the kind of thing they say instead of quoting it, and don't name one-off events. The bot sees those moments itself when a chat comes close to one. Quote only phrases from the repeated phrases list, which counts how many days ${name} used each, word for word as listed.`,
    locale
      ? `Write it in ${new Intl.DisplayNames(["en"], { type: "language" }).of(locale) ?? locale} spelling.`
      : "",
    `Also write "caricature": 80-200 words, as short "- " lines, naming which of their real traits to push well past life-size${notes ? ", merged with the user's notes" : ""}. Start with the edges a polite model sands off: how they take an insult, how crude, mean or blunt they get, what they refuse to do. Turn up how far a trait goes when it comes up, never how often: no line may make a catchphrase, topic or obsession appear more often. Write each as a behaviour, never as a sample line: the bot copies any quoted line word for word. It sits on top of the description, so do not repeat the description; only say what gets turned up.`,
    `Reply with a JSON object: {"baseDescription": "...", "caricature": "..."}.`,
  ]
    .filter(Boolean)
    .join("\n");
  const user = [
    `Measured over ${stats.lines} lines: ${pct(stats.lowercase)} all lowercase, ${pct(stats.trailingPeriod)} end in a full stop, ${pct(stats.dashes)} use a dash, median message ${stats.medianReplyChars} characters. Of their replies, ${shareText(edge.slur)} have a slur${edge.slurForms.length ? ` (${edge.slurForms.join(", ")})` : ""} and ${shareText(edge.mother)} tell someone to sleep, rest or take care.`,

    pushback.length
      ? `${pushback.length} times someone insulted or challenged ${name}, each ending with ${name}'s reply:\n${pushback.map((ex) => exchangeText(ex, name)).join("\n---\n")}`
      : `No exchange in the export shows someone insulting or challenging ${name}.`,
    reactions
      ? [
          `Measured across the whole export, every insult aimed at ${name} while they were in the chat, answered or not, ${sharesText(reactions)}.`,
          reactions.kys ? `Death wishes ("kys") alone, ${sharesText(reactions.kys)}.` : "",
          insults.length
            ? `Some of those insults, labelled:\n${insults.map(({ incident, label }) => `[${label}]\n${incidentText(incident, name)}`).join("\n---\n")}`
            : "",
        ]
          .filter(Boolean)
          .join("\n")
      : "",
    notes ? `Caricature notes from the user:\n${notes}` : "",
    phrases.length
      ? `Phrases ${name} repeats far more than the rest of the group (days used):\n${phrases.map((p) => `${p.phrase} (${p.days})`).join("\n")}`
      : `No phrase recurs often enough to quote; describe their voice without quotes.`,
    `${shown.length} exchanges, oldest first, each ending with ${name}'s reply (a burst sent together is one reply on several lines):`,
    shown.join("\n---\n"),
  ]
    .filter(Boolean)
    .join("\n\n");

  console.log(`Drafting the description with ${model}...`);
  const res = await ai.complete({
    model,
    messages: [
      { role: "system", content: system },
      { role: "user", content: user },
    ],
    json: true,
    ...(modelTraits(model).reasoning ? { effort: "medium" as const } : { temperature: 0.8 }),
    maxTokens: 8000,
  });
  let parsed: { baseDescription?: string; caricature?: string };
  try {
    parsed = JSON.parse(res.text || "{}") as typeof parsed;
  } catch {
    throw new Error(
      `${model} did not return JSON (finish ${res.finish}); it began: ${res.text.slice(0, 300)}`,
    );
  }
  if (!parsed.baseDescription) throw new Error("The model returned no baseDescription");
  return { baseDescription: parsed.baseDescription, caricature: parsed.caricature };
}

/**
 * Round shares to three places so the draft stays readable.
 * @param r - Measured reactions.
 * @returns The same, rounded.
 */
function roundReactions(r: InsultReactions): InsultReactions {
  const round = (x: ReactionShares): ReactionShares => ({
    n: x.n,
    shares: Object.fromEntries(
      INSULT_REACTIONS.map((k) => [k, Math.round(x.shares[k] * 1000) / 1000]),
    ) as Record<InsultReaction, number>,
  });
  return r.kys ? { ...round(r), kys: round(r.kys) } : round(r);
}

/**
 * Each exported channel with its newest message, so the bot can fetch what was posted after
 * the export. An export without a channel ID is left out and gets no catch-up.
 * @param exports - Parsed export files.
 * @returns The sources.
 */
function bankSources(exports: DceExport[]): BankSource[] {
  const sources: BankSource[] = [];
  for (const e of exports) {
    const lastMessageId = newestId(e.messages.map((m) => m.id));
    if (e.channel?.id && lastMessageId) sources.push({ channelId: e.channel.id, lastMessageId });
    else console.warn("An export has no channel ID; the bot can't catch up on that channel");
  }
  return sources;
}

/**
 * Embed every exchange and write persona-examples.json.
 * @param ai - Client.
 * @param name - Name the clone's replies are labelled with, in the bank and its embeddings.
 * @param exchanges - The exchanges.
 * @param outDir - Folder to write into.
 * @param sources - Each exported channel and its newest message, where the bot resumes reading.
 */
async function writeBank(
  ai: AiClient,
  name: string,
  exchanges: TimedExchange[],
  outDir: string,
  sources: BankSource[],
): Promise<void> {
  const embeddingModel = getOptional("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL);
  const requested = Number(
    getOptional("EMBEDDING_DIMENSIONS", String(DEFAULT_EMBEDDING_DIMENSIONS)),
  );
  if (!Number.isInteger(requested) || requested < 1) {
    throw new Error("EMBEDDING_DIMENSIONS must be a positive whole number");
  }
  console.log(`Embedding with ${embeddingModel}...`);
  const { vectors, dimensions } = await embedAll(
    ai,
    embeddingModel,
    requested,
    exchanges.map((ex) => exchangeText(ex, name)),
  );
  const bank: ExampleBankFile = {
    version: 1,
    embeddingModel,
    dimensions,
    builtAt: new Date().toISOString(),
    name,
    sources,
    examples: exchanges.map(({ context, reply }, i) => ({ context, reply, vec: vectors[i]! })),
  };
  const bankFile = path.join(outDir, "persona-examples.json");
  writeFileSync(bankFile, JSON.stringify(bank));
  console.log(`Wrote ${bankFile}`);
}

void (async () => {
  if (!args.export || !args.user || !args.out) {
    console.error(
      "Usage: npx tsx scripts/build-persona.ts --export <folder> --user <id|name> --out <folder> [--describe | --describe-only] [--notes <text>] [--name <name>] [--max 3000] [--model <provider:model>]",
    );
    process.exit(1);
  }
  const max = Number(args.max);
  if (!Number.isInteger(max) || max < 1) throw new Error("--max must be a positive whole number");
  if (args.notes && !args.describe && !args["describe-only"]) {
    throw new Error("--notes needs --describe or --describe-only");
  }
  const locale = botLocale();

  const exports = await readExports(args.export);
  const target = resolveTarget(exports, args.user);
  const name = args.name ?? target.name;
  const ownMessages = exports
    .flatMap((e) => e.messages)
    .filter((m) => m.author.id === target.id).length;
  // Every exchange, newest first; the bank keeps the newest `max`, pushback searches them all
  const allExchanges = collectExchanges(exports, target.id, Infinity);
  const exchanges = allExchanges.slice(0, max);
  if (!exchanges.length) throw new Error(`No usable messages from ${name} in the export`);
  const stats = typingStats(exchanges);

  console.log(`\n${name} (${target.id}): ${ownMessages} messages > ${exchanges.length} exchanges`);
  console.log(
    `  with context: ${exchanges.filter((e) => e.context.length).length}, median reply ${stats.medianReplyChars} chars`,
  );
  console.log("\nFive random exchanges, to check the grouping:");
  for (const ex of sample(exchanges, 5)) console.log(`\n${exchangeText(ex, name)}`);
  console.log("");

  const describeOnly = args["describe-only"];
  const describing = args.describe || describeOnly;
  const draftModel = args.model ?? getOptional("AI_MODEL", DEFAULT_DRAFT_MODEL);
  // Fail on a missing key or unknown provider before any paid call
  if (!describeOnly) {
    checkModelConfig(
      getOptional("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
      "EMBEDDING_MODEL",
      "embed",
    );
  }
  if (describing) {
    checkModelConfig(LABEL_MODEL, "AI_MODEL");
    checkModelConfig(draftModel, args.model ? "--model" : "AI_MODEL");
  }
  // Drafting is one long JSON answer that only arrives when it is finished, which can take
  // minutes, so the bot's one-minute per-try timeout would abort it and pay for each retry
  const ai = createAiClient({ timeoutMs: SCRIPT_TIMEOUT_MS });
  mkdirSync(args.out, { recursive: true });

  if (!describeOnly) await writeBank(ai, name, exchanges, args.out, bankSources(exports));

  if (describing) {
    const phrases = repeatedPhrases(() => phraseMessages(exports), target.id);
    console.log(
      `Repeated phrases: ${phrases
        .slice(0, 15)
        .map((p) => `${p.phrase} (${p.days})`)
        .join(", ")}`,
    );
    // Context lines carry usernames, so the person's own lines are matched by target.name
    const pushback = pushbackExchanges(allExchanges, target.name);
    console.log(`Pushback exchanges: ${pushback.length}`);
    // Every insult aimed at them, unanswered ones too, which exchanges never hold
    const incidents = exports.flatMap((e) => insultIncidents(e, target.id));
    console.log(`Insults aimed at ${name}: ${incidents.length}; labelling with ${LABEL_MODEL}...`);
    const labels = await labelIncidents(ai, target.name, incidents);
    const reactions = measureReactions(incidents, labels);
    if (reactions) console.log(`Reactions ${sharesText(reactions)}`);
    if (reactions?.kys) console.log(`kys ${sharesText(reactions.kys)}`);
    const labelled = incidents.flatMap((incident, i) => {
      const label = labels[i];
      return label ? [{ incident, label }] : [];
    });
    // Spread across reactions so a rare one still shows, then oldest first
    const insults = INSULT_REACTIONS.flatMap((r) =>
      sample(
        labelled.filter((x) => x.label === r),
        Math.ceil(DESCRIBE_INSULTS / INSULT_REACTIONS.length),
      ),
    ).sort((a, b) => a.incident.at - b.incident.at);
    const drafted = await draftDescription(
      ai,
      draftModel,
      name,
      exchanges,
      {
        stats,
        phrases,
        pushback: sample(pushback, DESCRIBE_PUSHBACK).sort((a, b) => a.at - b.at),
        reactions,
        insults,
      },
      args.notes,
      locale,
    );
    // Audit: a quote they barely said is a one-off the model treated as a trait
    const ownTexts = exports
      .flatMap((e) => e.messages)
      .filter((m) => m.author.id === target.id)
      .map(cleanContent);
    const rare = countQuotes(
      `${drafted.baseDescription}\n${drafted.caricature ?? ""}`,
      ownTexts,
    ).filter((q) => q.uses < QUOTE_MIN_USES);
    const rareNote = rare.map((q) => `"${q.quote}" (${q.uses})`).join(", ");
    if (rare.length) {
      console.warn(`Quotes said fewer than ${QUOTE_MIN_USES} times, check them: ${rareNote}`);
    }
    // Rules switch on only for habits the person shows nearly always, or nearly never
    const draft = {
      comment:
        "Review and edit, then save as persona.json beside persona-examples.json." +
        (rare.length ? ` Quotes said fewer than ${QUOTE_MIN_USES} times: ${rareNote}` : ""),
      cloneUserId: target.id,
      name,
      styleRules: {
        lowercase: stats.lowercase >= 0.85,
        stripTrailingPeriod: stats.trailingPeriod <= 0.1,
        stripDashes: stats.dashes <= 0.01,
      },
      baseDescription: drafted.baseDescription,
      ...(drafted.caricature ? { caricature: drafted.caricature } : {}),
      ...(reactions ? { insultReactions: roundReactions(reactions) } : {}),
    };
    const draftFile = path.join(args.out, "persona.draft.json");
    writeFileSync(draftFile, `${JSON.stringify(draft, null, 2)}\n`);
    console.log(`Wrote ${draftFile}`);
  }
})().catch((err: unknown) => {
  console.error(err instanceof Error ? err.message : err);
  process.exit(1);
});
