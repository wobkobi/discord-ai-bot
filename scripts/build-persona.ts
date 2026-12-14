// scripts/build-persona.ts
// Builds a persona from DiscordChatExporter JSON exports: an example bank of the person's real
// exchanges with embeddings (persona-examples.json), and with --describe a draft persona file
// (persona.draft.json) whose description, styleRules and caricature the model writes from
// their messages, for review before it becomes persona.json. --describe-only redrafts
// the persona file without rebuilding the bank. With BOT_LOCALE set in .env, the description
// is spelt for that locale.
//
//   npx tsx scripts/build-persona.ts --export <folder> --user <id|name> --out <folder>
//     [--describe | --describe-only] [--notes "<caricature notes>"] [--about "<their own notes>"]
//     [--name <display name>] [--max 3000] [--model <provider:model>]
// --notes says what to exaggerate; --about is the person's own word on interests and tastes the
// export under-shows, folded in at the rate the export shows for each item.
//
// Chat calls use --model, else AI_MODEL, as provider:model (see .env.example); embeddings use
// EMBEDDING_MODEL and EMBEDDING_DIMENSIONS, and the bank records the model and vector length.

import { botLocale } from "@/config/locale";
import { type AiClient, createAiClient, modelTraits } from "@/services/ai/client";
import { checkModelConfig } from "@/services/ai/providers";
import type { BankSource, ExampleBankFile } from "@/types/exampleBank";
import { INSULT_REACTIONS, type InsultReaction, type InsultReactions } from "@/types/persona";
import {
  CHAT_TYPES,
  cleanContent,
  collectExchanges,
  type DceExport,
  exchangeText,
  newestId,
  resolveTarget,
  type TimedExchange,
  typingStats,
  type TypingStats,
} from "@/utils/dceExchanges";
import { getOptional } from "@/utils/env";
import { edgeStats, SLUR_RE } from "./lib/edgeStats";
import {
  DEFAULT_EMBEDDING_DIMENSIONS,
  DEFAULT_EMBEDDING_MODEL,
  embedAll,
  readExports,
} from "./lib/exportFiles";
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

import { mkdirSync, writeFileSync } from "fs";
import path from "path";
import { parseArgs } from "util";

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

/** Replies an emote must appear in before the draft is told its rate. */
const EMOTE_MIN_USES = 10;

/** Most custom emotes listed with rates for the draft. */
const EMOTE_MAX_LISTED = 6;

/** Answered slur insults needed before the slur-back rate is stored. */
const SLUR_BACK_MIN = 5;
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
    about: { type: "string" },
    model: { type: "string" },
  },
});

/** How recent someone else's message must be for a non-reply to count as answering it. */
const ANSWER_WINDOW_MS = 10 * 60_000;

/**
 * Every human chat message in the exports, reduced for {@link repeatedPhrases}. A generator,
 * so the whole group's messages are never copied into one array. A message answers the author
 * of the message it replies to, else whoever else spoke last within {@link ANSWER_WINDOW_MS}.
 * @param exports - The parsed exports.
 * @yields {PhraseMessage} Author, cleaned text, UTC day and who each message answers.
 */
function* phraseMessages(exports: readonly DceExport[]): Generator<PhraseMessage> {
  for (const e of exports) {
    const authorOf = new Map<string, string>();
    let last: { authorId: string; at: number } | undefined;
    for (const m of e.messages) {
      if (m.author.isBot || !CHAT_TYPES.has(m.type)) continue;
      authorOf.set(m.id, m.author.id);
      const at = Date.parse(m.timestamp);
      const replied = m.reference?.messageId ? authorOf.get(m.reference.messageId) : undefined;
      const before =
        last && last.authorId !== m.author.id && at - last.at <= ANSWER_WINDOW_MS
          ? last.authorId
          : undefined;
      const toId = replied && replied !== m.author.id ? replied : before;
      // A burst keeps answering the same person, so only someone else's message moves `last`
      if (last?.authorId !== m.author.id) last = { authorId: m.author.id, at };
      else last.at = at;
      yield {
        authorId: m.author.id,
        text: cleanContent(m),
        day: m.timestamp.slice(0, 10),
        ...(toId ? { toId } : {}),
      };
    }
  }
}

/**
 * Describe a repeated phrase for the drafting prompt: days used, how rare it is per message and,
 * when most of its uses went to one or two people, who.
 * @param p - The phrase.
 * @param nameOf - Username by user ID.
 * @returns Such as "ma'am (8 days, 1 in 380 messages; to lisa38 6 of 8)".
 */
function phraseLine(p: RepeatedPhrase, nameOf: ReadonlyMap<string, string>): string {
  const top = p.to.filter((t) => nameOf.has(t.id)).slice(0, 2);
  const aimed = top.reduce((n, t) => n + t.uses, 0);
  const to =
    p.uses >= 3 && aimed >= p.uses * 0.6
      ? `; to ${top.map((t) => `${nameOf.get(t.id)} ${t.uses}`).join(", ")} of ${p.uses}`
      : "";
  return `${p.phrase} (${p.days} days, 1 in ${p.oneIn} messages${to})`;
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
  /** Username by user ID, to say who a phrase goes to. */
  names: ReadonlyMap<string, string>;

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
  // search, not test: SLUR_RE is global, and test would carry lastIndex between calls
  const answeredSlurs = incidents.filter(
    (inc, i) => labels[i] !== null && inc.answer && inc.insult.text.search(SLUR_RE) >= 0,
  );
  const slurBack =
    answeredSlurs.length >= SLUR_BACK_MIN
      ? {
          n: answeredSlurs.length,
          share:
            answeredSlurs.filter((inc) => inc.answer!.search(SLUR_RE) >= 0).length /
            answeredSlurs.length,
        }
      : undefined;
  return {
    ...all,
    ...(kys && kys.n >= KYS_MIN ? { kys } : {}),
    ...(slurBack ? { slurBack } : {}),
  };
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

/** One item from --about with how many of the person's messages name it. */
interface AboutCount {
  item: string;
  uses: number;
}

/**
 * Split --about into items (on commas, semicolons, colons and brackets) and count the person's
 * messages naming each, as a whole word or phrase, ignoring case. A long item such as a whole
 * clause usually counts 0; the count is evidence for the draft, not a filter.
 * @param about - The --about text.
 * @param texts - The person's own messages.
 * @returns Each item with its count, in the order given.
 */
function aboutCounts(about: string, texts: readonly string[]): AboutCount[] {
  const items = about
    .split(/[,;:()]/)
    .map((i) => i.trim().replace(/^(?:and|likes?|loves?)\s+/i, ""))
    .filter((i) => i.length >= 2);
  return [...new Set(items)].map((item) => {
    const escaped = item.replace(/[.*+?^${}()|[\]\\]/g, "\\$&").replace(/\s+/g, "\\s+");
    const re = new RegExp(`(?<![\\p{L}\\p{N}])${escaped}(?![\\p{L}\\p{N}])`, "iu");
    return { item, uses: texts.filter((t) => re.test(t)).length };
  });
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
 * @param about - The person's own notes from --about, with how many of their messages name
 *   each item, if any.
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
  about: { text: string; counts: AboutCount[]; total: number } | undefined,
  locale: string | undefined,
): Promise<{ baseDescription: string; caricature?: string }> {
  const { stats, phrases, names, pushback, reactions, insults } = evidence;
  const edge = edgeStats(exchanges.map((ex) => ex.reply));
  // Replies using each custom emote: the drafting model sees only a sample, so its own guess at
  // a rate runs high, and an emote named without one turns up in nearly every reply
  const emoteCounts = new Map<string, number>();
  for (const ex of exchanges) {
    for (const emote of new Set(ex.reply.match(/:[\w~]{2,32}:/g) ?? []))
      emoteCounts.set(emote, (emoteCounts.get(emote) ?? 0) + 1);
  }
  const emoteRates = [...emoteCounts]
    .filter(([, n]) => n >= EMOTE_MIN_USES)
    .sort((a, b) => b[1] - a[1])
    .slice(0, EMOTE_MAX_LISTED)
    .map(([emote, n]) => ({ emote, every: Math.round(exchanges.length / n) }));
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
    "- How they usually treat specific friends, by the usernames in the exchanges: who they roast, back up, flirt with, argue with, or defer to. Name a pairing only when several exchanges show it, and get the direction right (who insults whom); a handful of messages is a moment, not a relationship. A demand or bit they keep making of one friend (to play, to hurry up, to pay up) gets its rough rate (now and then, about 1 in 70 replies); unrated, the bot makes it every time that friend speaks.",
    "- How they take an insult, a \"shut up\" or being told they're wrong, from the measured reactions and the labelled insults: who they hit back at, when they shrug it off, go quiet or let it hurt. Give the measured shares as the real person's; the caricature turns them up. Say it plainly.",
    "- What gets them hyped, annoyed or defensive, and how each sounds. If they have a soft side, say exactly when it shows (with whom, in what situation), so it doesn't leak into ordinary replies.",
    '- Signature phrases and reactions, quoted from the repeated phrases list. The bot shows anything named here in nearly every reply, so give each its rate from the list ("about 1 in 300 messages"), and where the list says who a phrase goes to, say it is only for them.',
    "- Custom emotes appear as :name: in the exchanges. If one is a habit, name it exactly as :name: with its rate from the measured emote list, and say who it goes to when that is one person; an emote named without a rate turns up in nearly every reply; never quote an emote's name as if it were a word they type.",
    "- One short paragraph on typing habits only (caps, punctuation, bursts), since the examples show the rest.",
    'Be specific and vivid, and commit: write what they do, not what they sometimes might do. No hedges like "can also be" or "occasionally" unless it is genuinely rare. Write only what they do, never what they do not do or how they hold back (no "without turning every exchange into a fight", no "not relentlessly crude"): if they are crude, rude, petty or unhinged, say so plainly.',
    `The bot runs on a model whose reflex is a warm, agreeable assistant: it laughs at everything, apologises, concedes, checks on people and tells them to get some rest. Judge from the exchanges and the measured shares how often ${name} does each. Where they rarely or never do one, write it as a plain rule ("You never apologise in an argument", "You rarely laugh in text"). Don't add rules about anything else they don't do, and end with one line saying they never sound like an AI assistant (no polished paragraphs, bullet lists or offers of help).`,
    "If they use slurs, say which and how often from the measured share, plainly, as the real person's floor; a bot never told drifts to none. Never add slurs they don't use.",
    "Only use what the messages show; don't invent facts about their life.",
    `Describe patterns, not moments. The exchanges are a random sample, so a joke, insult or story that appears once in them happened once: describe the kind of thing they say instead of quoting it, and don't name one-off events. The bot sees those moments itself when a chat comes close to one. Quote only phrases from the repeated phrases list, which counts how many days ${name} used each, word for word as listed.`,
    locale
      ? `Write it in ${new Intl.DisplayNames(["en"], { type: "language" }).of(locale) ?? locale} spelling.`
      : "",
    `Also write "caricature": 120-250 words, as short "- " lines: ${name} turned up to 11${notes ? ", merged with the user's notes" : ""}. The bot is meant to be a caricature, not a faithful copy. Their edges come more often and go further than the measured person: hitting back at insults, crudeness, meanness, bluntness, hot takes, starting bits, roasting particular friends (name who gets what), and the slurs they already use. Their catchphrases, named interests and topics, and emotes stay at the rates the description gives: no line may make one appear more often. So do message length and how often they ask questions, use emoji or laugh, which the bot is measured on: turn up what they say, never how much they write, and no line may tell them to question, quiz, explain, spell out, keep a debate going or answer with emotes. Write each as a behaviour, never as a sample line: the bot copies any quoted line word for word. No qualifier that pulls a trait back ("without", "but not", "only when"). It sits on top of the description, so do not repeat it; only say what gets turned up and how far.`,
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
    about
      ? `${name} says this about themselves: ${about.text}\nHow many of their ${about.total} messages in this export name each item: ${about.counts.map((c) => `${c.item} ${c.uses}`).join(", ")}. Fold these in as their own interests and tastes, at those rates: something they rarely name here comes up now and then, often lost on this group, never in most replies. Don't turn an item into a catchphrase or a running bit unless the counts show one.`
      : "",
    phrases.length
      ? `Phrases ${name} repeats far more than the rest of the group: days used, how rare per message and, where most uses answered one or two people, who:\n${phrases.map((p) => phraseLine(p, names)).join("\n")}`
      : `No phrase recurs often enough to quote; describe their voice without quotes.`,
    emoteRates.length
      ? `Custom emotes in ${name}'s ${exchanges.length} replies, as measured rates: ${emoteRates.map((e) => `${e.emote} about 1 in ${e.every}`).join(", ")}. Any other emote is too rare to name.`
      : `No custom emote is a habit of ${name}'s; name none.`,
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
  // The bot copies the sheet's typography, so curly quotes and long dashes go plain here
  const plain = (text: string): string =>
    text
      .replace(/[‘’]/g, "'")
      .replace(/[“”]/g, '"')
      .replace(/[ \t]*[–—][ \t]*/g, " - ");
  return {
    baseDescription: plain(parsed.baseDescription),
    caricature: parsed.caricature && plain(parsed.caricature),
  };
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
  return {
    ...round(r),
    ...(r.kys ? { kys: round(r.kys) } : {}),
    ...(r.slurBack
      ? { slurBack: { n: r.slurBack.n, share: Math.round(r.slurBack.share * 1000) / 1000 } }
      : {}),
  };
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
      "Usage: npx tsx scripts/build-persona.ts --export <folder> --user <id|name> --out <folder> [--describe | --describe-only] [--notes <text>] [--about <text>] [--name <name>] [--max 3000] [--model <provider:model>]",
    );
    process.exit(1);
  }
  const max = Number(args.max);
  if (!Number.isInteger(max) || max < 1) throw new Error("--max must be a positive whole number");
  if ((args.notes || args.about) && !args.describe && !args["describe-only"]) {
    throw new Error("--notes and --about need --describe or --describe-only");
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
    const names = new Map(
      exports.flatMap((e) => e.messages).map((m) => [m.author.id, m.author.name]),
    );
    console.log(
      `Repeated phrases:\n  ${phrases
        .slice(0, 20)
        .map((p) => phraseLine(p, names))
        .join("\n  ")}`,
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
    if (reactions?.slurBack)
      console.log(
        `Slur thrown back: ${Math.round(reactions.slurBack.share * 100)}% of ${reactions.slurBack.n} answered slurs`,
      );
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
    const ownTexts = exports
      .flatMap((e) => e.messages)
      .filter((m) => m.author.id === target.id)
      .map(cleanContent);
    const about = args.about
      ? { text: args.about, counts: aboutCounts(args.about, ownTexts), total: ownTexts.length }
      : undefined;
    if (about) {
      console.log(
        `--about items named in ${ownTexts.length} messages: ${about.counts.map((c) => `${c.item} ${c.uses}`).join(", ")}`,
      );
    }
    const drafted = await draftDescription(
      ai,
      draftModel,
      name,
      exchanges,
      {
        stats,
        phrases,
        names,
        pushback: sample(pushback, DESCRIBE_PUSHBACK).sort((a, b) => a.at - b.at),
        reactions,
        insults,
      },
      args.notes,
      about,
      locale,
    );
    // Audit: a quote they barely said is a one-off the model treated as a trait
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
