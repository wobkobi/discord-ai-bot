// scripts/build-persona.ts
// Builds a persona from DiscordChatExporter JSON exports: an example bank of the person's real
// exchanges with embeddings (persona-examples.json), and with --describe a draft persona file
// (persona.draft.json) whose description and caricature the model writes from their messages,
// with measured typing stats, insult reactions and real answers to them, GIF, sticker, reaction
// and emote rates (mediaRates), how often they call someone by name (nameAddress), what they do
// when replied to (followUps) and chased (rePing), how often they answer with a Discord reply
// (replyShare) and how long they answer a picture (pictureReplies), for review before it
// becomes persona.json. --describe-only redrafts the persona file without rebuilding the bank.
// With BOT_LOCALE set in .env, the description is spelt for that locale.
//
//   npx tsx scripts/build-persona.ts --export <folder> --user <id|name> --out <folder>
//     [--describe | --describe-only] [--notes "<caricature notes>"] [--about "<their own notes>"]
//     [--name <display name>] [--max 3000] [--model <provider:model>]
//     [--label-model <provider:model>] [--label-cache <file>] [--seed <text>]
// --notes says what to exaggerate; --about is the person's own word on interests and tastes the
// export under-shows, folded in at the rate the export shows for each item.
//
// The draft is written by --model, as provider:model (see .env.example), else a fixed strong
// model: it does not follow AI_MODEL, which is the bot's own reply model. Insults
// are labelled by --label-model, else a fixed cheap model, and the labels are cached in
// --label-cache (insult-labels.json in --out) so a redraft reports the same shares; the re-ping
// answers are labelled and cached the same way. Every random
// sample is seeded from the user ID, or --seed. Embeddings use EMBEDDING_MODEL and
// EMBEDDING_DIMENSIONS, and the bank records the model and vector length. The run ends with its
// chat tokens and cost per provider.

import { botLocale } from "@/config/locale";
import { type AiClient, createAiClient, modelTraits } from "@/services/ai/client";
import { checkModelConfig } from "@/services/ai/providers";
import { loadPeople } from "@/services/peopleService";
import type { BankSource, ExampleBankFile } from "@/types/exampleBank";
import {
  FOLLOW_UP_DEPTHS,
  INSULT_REACTIONS,
  type InsultReaction,
  type InsultReactions,
  isMediaHabit,
  type MediaRates,
  type Shares,
} from "@/types/persona";
import {
  buildExchanges,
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
import { edgeStats } from "./lib/edgeStats";
import {
  DEFAULT_EMBEDDING_DIMENSIONS,
  DEFAULT_EMBEDDING_MODEL,
  embedAll,
  readExports,
} from "./lib/exportFiles";
import {
  followUpCases,
  measureFollowUps,
  measurePictureReplies,
  measureRePing,
  measureReplyShare,
  RE_PING_MIN_CASES,
  rePingCases,
} from "./lib/followUps";
import {
  DEFAULT_LABEL_MODEL,
  incidentText,
  labelInsults,
  labelRePings,
  passCountsText,
  REACTION_WORDS,
  readLabelCache,
  writeLabelCache,
} from "./lib/insultLabels";
import {
  type InsultIncident,
  insultIncidents,
  insultSamples,
  measureReactions,
  type ReactionShares,
  roundReactions,
  roundShares,
  spreadByShares,
} from "./lib/insultReactions";
import { measureMediaRates, mediaRatesText } from "./lib/mediaRates";
import { countingClient, spendLines, type TokenCount } from "./lib/modelSpend";
import { measureNameAddress, participantNames } from "./lib/nameStats";
import {
  countQuotes,
  type GroupTopic,
  groupTopics,
  type PhraseMessage,
  pushbackExchanges,
  type RepeatedPhrase,
  repeatedPhrases,
} from "./lib/phraseStats";
import { sample, seededRandom } from "./lib/seededRandom";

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
/**
 * Drafts the description when --model is not given. One long careful answer per person, so it
 * is the strongest general model, not the bot's cheap reply model.
 */
const DEFAULT_DRAFT_MODEL = "anthropic:claude-opus-5-5";
/** Per-try timeout for the script's model calls. */
const SCRIPT_TIMEOUT_MS = 10 * 60 * 1000;
/** Label cache file name inside --out when --label-cache is not given. */
const LABEL_CACHE_FILE = "insult-labels.json";
/** Labelled insults shown when drafting, split by the person's reaction shares; a prompt-size cap. */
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
    "label-model": { type: "string" },
    "label-cache": { type: "string" },
    seed: { type: "string" },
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
 * @returns Such as "ma'am (8 days, 1 in 380 messages; to kate 6 of 8)".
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

/** What the draft is written from, beyond the sampled exchanges. */
interface DraftEvidence {
  /** Every reply of theirs, before de-duplication, for the slur and mothering shares. */
  replies: readonly string[];
  /**
   * What they really repeat, only the phrases used on enough days to be a habit; the only
   * source of quoted catchphrases.
   */
  phrases: readonly RepeatedPhrase[];
  /** Words the group keeps using that they almost never do, from {@link groupTopics}. */
  topics: readonly GroupTopic[];
  /** Username by user ID, to say who a phrase goes to. */
  names: ReadonlyMap<string, string>;

  /** Answered exchanges where someone insulted or challenged them, a sample of {@link pushbackExchanges}. */
  pushback: readonly TimedExchange[];
  /** How many such exchanges there are in all. */
  pushbackTotal: number;
  /** Insults aimed at them that they never answered, which no exchange holds. */
  unanswered: number;
  /** Measured reactions to insults, including the ones they never answered. */
  reactions?: InsultReactions;
  /** Labelled insults to show, the unanswered ones too. */
  insults: ReadonlyArray<{ incident: InsultIncident; label: InsultReaction }>;
  /** Measured GIF, sticker, reaction and emote habits; its habit emotes' rates go in the draft. */
  media: MediaRates | null;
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
 * Shares of any outcomes as the log reads them.
 * @param r - Count and shares.
 * @returns "over 40: answered 60%, ..." with each outcome's key.
 */
function keyedSharesText(r: Shares<string>): string {
  return `over ${r.n}: ${Object.entries(r.shares)
    .map(([k, v]) => `${k} ${Math.round(v * 100)}%`)
    .join(", ")}`;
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
 * @param seed - Seeds the sample of exchanges shown.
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
  seed: string,
): Promise<{ baseDescription: string; caricature?: string }> {
  const { replies, phrases, topics, names, pushback, pushbackTotal, unanswered } = evidence;
  const { reactions, insults, media } = evidence;
  const edge = edgeStats(replies);
  // The drafting model sees only a sample, so its own guess at an emote's rate runs high, and
  // an emote named without one turns up in nearly every reply. The rates are the ones saved in
  // mediaRates, so the description and the bot's emote line agree; only habits get one
  const emoteRates = (media?.emotes ?? [])
    .filter((e) => isMediaHabit(e, media!.activeDays))
    .map((e) => ({ emote: `:${e.name}:`, every: Math.round(media!.replies / e.uses) }));
  const substantive = exchanges.filter(
    (ex) => ex.context.length && ex.reply.length >= SUBSTANTIVE_REPLY_CHARS,
  );
  const picked = new Set(
    sample(substantive, DESCRIBE_SUBSTANTIVE, seededRandom(`${seed}:substantive`)),
  );
  const random = seededRandom(`${seed}:random`);
  for (const ex of sample(exchanges, DESCRIBE_RANDOM + DESCRIBE_SUBSTANTIVE, random)) {
    if (picked.size >= DESCRIBE_SUBSTANTIVE + DESCRIBE_RANDOM) break;
    picked.add(ex);
  }
  const shown = [...picked].sort((a, b) => a.at - b.at).map((ex) => exchangeText(ex, name));

  const system = [
    `You write the character sheet for a Discord bot that imitates a real person, ${name}, in their friend group's server. The bot already gets hundreds of their real messages as examples, so it can copy their spelling, slang and message length from those. Your job is the part examples alone don't carry: who ${name} is.`,
    `Read the exchanges (other people's lines, then ${name}'s reply) and write it in the second person ("You are ...", "You always ..."), plain text, no markdown, 300-450 words. Cover:`,
    "- Their role in the group: instigator, hype man, contrarian, the one everyone roasts, the mum friend, the chaos goblin, and so on. Their energy and attitude.",
    "- Their sense of humour: what kind of jokes, bits and running gags they do, and how mean, dark, dry or absurd it gets.",
    "- Hot takes, strong opinions, obsessions and pet hates that come up again and again.",
    '- How they usually treat specific friends, by the usernames in the exchanges: who they roast, back up, flirt with, argue with, or defer to. Name a pairing only when several exchanges show it, and get the direction right (who insults whom); a handful of messages is a moment, not a relationship. A demand or bit they keep making of one friend (to play, to hurry up, to pay up) gets the situation that sets it off and "now and then"; without both, the bot makes it every time that friend speaks.',
    '- How they take an insult, a "shut up" or being told they\'re wrong, from the measured reactions and the labelled insults: who they hit back at, when they shrug it off, go quiet or let it hurt. Say it plainly in words, with no shares, percentages or counts: the bot is given the measured shares separately, and a second set of numbers would contradict them.',
    "- What gets them hyped, annoyed or defensive, and how each sounds. If they have a soft side, say exactly when it shows (with whom, in what situation), so it doesn't leak into ordinary replies.",
    '- Signature phrases and reactions, quoted from the repeated phrases list, which holds only phrases used on enough separate days to be a habit. The bot shows anything named here in nearly every reply, so give each its rate from the list ("about 1 in 300 messages"), and where the list says who a phrase goes to, say it is only for them. Name no other phrase as a catchphrase.',
    "- Custom emotes appear as :name: in the exchanges. Only those on the measured emote list are habits: name each exactly as :name: with its rate from the list, and say who it goes to when that is one person; an emote named without a rate turns up in nearly every reply; never quote an emote's name as if it were a word they type.",
    "- What they stay out of. The topic list holds words the rest of the group uses on many days that they almost never do; most are spelling, slang, swearing or names, which the examples already cover, so ignore those. Pick out only the group's games, shows, hobbies and activities, and say once, plainly, that they don't take part (\"You don't play <game> with the group\"). They still reply when one comes up, but as an outsider: they don't know the details or care much, so they shrug it off, ask what it is or change the subject, and never use its terms, joke about it as an insider or bring it up themselves. This is the one place to write what they don't do. Name nothing that isn't clearly an activity or interest, or that the about counts show they name; if none is, leave this out.",
    'Be specific and plain, and commit: write what they do, not what they sometimes might do. No hedges like "can also be" or "occasionally" unless it is genuinely rare. Apart from what they stay out of and the assistant-reflex rules below, write only what they do, never what they do not do or how they hold back (no "without turning every exchange into a fight", no "not relentlessly crude"): if they are crude, rude, petty or unhinged, say so plainly.',
    `The bot runs on a model whose reflex is a warm, agreeable assistant: it laughs at everything, apologises, concedes, checks on people and tells them to get some rest. Judge from the exchanges and the measured shares how often ${name} does each. Where they rarely or never do one, write it as a plain rule ("You never apologise in an argument", "You rarely laugh in text"). Don't add rules about anything else they don't do, and end with one line saying they never sound like an AI assistant (no polished paragraphs, bullet lists or offers of help).`,
    "If they use slurs, say which and how often from the measured share, plainly, as the real person's floor; a bot never told drifts to none. Never add slurs they don't use.",
    "Only use what the messages show; don't invent facts about their life.",
    'No invented rates: a rate ("1 in N", a percentage, "most of the time") may appear only when it is in the measurements given here, word for word. Never write about typing habits (caps, punctuation, message length, line breaks): the bot is given those measured.',
    `Describe patterns, not moments. The exchanges are a random sample, so a joke, insult or story that appears once in them happened once: describe the kind of thing they say instead of quoting it, and don't name one-off events. The bot sees those moments itself when a chat comes close to one. Quote only phrases from the repeated phrases list, which counts how many days ${name} used each, word for word as listed.`,
    locale
      ? `Write it in ${new Intl.DisplayNames(["en"], { type: "language" }).of(locale) ?? locale} spelling.`
      : "",
    `Also write "caricature": 120-250 words, as short "- " lines: ${name} turned up to 11${notes ? ", merged with the user's notes" : ""}. The bot is meant to be a caricature, not a faithful copy. Their edges go further than the measured person, never more often: crudeness, bluntness, hot takes, starting bits, their quirks and opinions, roasting particular friends (name who gets what), and the slurs they already use. No line is about insults, comebacks or how they take a jab, since the bot gets a measured rule for those, and no line turns a plain question or remark into a roast: the bot answers it in their voice. Turn up how far and how blunt, never how clever: an edge stays in their own short, plain words, and a line describes what they say, never how impressive it is (no theatrical, savage or spectacular). Their catchphrases, named interests and topics, and emotes stay at the rates the description gives: no line may make one appear more often, and a topic the description says they stay out of is one they know nothing about and don't care for. So do message length and how often they ask questions, use emoji or laugh, which the bot is measured on: turn up what they say, never how much they write, and no line may tell them to question, quiz, explain, spell out, keep a debate going or answer with emotes. Write each as a behaviour, never as a sample line: the bot copies any quoted line word for word. Every line starts from its trigger, "when X happens, ...", so it only fires in that situation; never write a line that sets a rate, such as one saying "every", "always", "keep going" or "bring X up". No qualifier that pulls a trait back ("without", "but not"). It sits on top of the description, so do not repeat it; only say what gets turned up and how far.`,
    `Reply with a JSON object: {"baseDescription": "...", "caricature": "..."}.`,
  ]
    .filter(Boolean)
    .join("\n");
  const user = [
    `Of their ${replies.length} replies, ${shareText(edge.slur)} have a slur${edge.slurForms.length ? ` (${edge.slurForms.join(", ")})` : ""} and ${shareText(edge.mother)} tell someone to sleep, rest or take care.`,

    pushback.length
      ? `${name} answered someone who insulted or challenged them ${pushbackTotal} times; ${pushback.length} of those, each ending with ${name}'s reply. These are answered cases only: ${unanswered} more insults aimed at ${name} went unanswered and aren't shown here.\n${pushback.map((ex) => exchangeText(ex, name)).join("\n---\n")}`
      : `No exchange in the export shows ${name} answering someone who insulted or challenged them; ${unanswered} insults aimed at ${name} went unanswered.`,
    reactions
      ? [
          `Measured across the whole export, every insult aimed at ${name} while they were in the chat, answered or not, ${sharesText(reactions)}. These numbers are for you to read, not to repeat.`,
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
    topics.length
      ? `Words the rest of the group uses that ${name} almost never does (days others used it, then ${name}'s own uses), for what they stay out of:\n${topics.map((t) => `${t.word} (${t.otherDays} days, ${t.own})`).join(", ")}`
      : "",
    phrases.length
      ? `Phrases ${name} repeats far more than the rest of the group, each used on enough days to be a habit: days used, how rare per message and, where most uses answered one or two people, who:\n${phrases.map((p) => phraseLine(p, names)).join("\n")}`
      : `No phrase recurs on enough days to quote; describe their voice without quotes.`,
    emoteRates.length
      ? `Custom emotes that are habits in ${name}'s ${media!.replies} replies, as measured rates: ${emoteRates.map((e) => `${e.emote} about 1 in ${e.every}`).join(", ")}. Any other emote is too rare to name.`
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
 * Typing stats as stored in the draft: counts and length cut points as they are, shares to
 * four places.
 * @param stats - Measured stats.
 * @returns The same, rounded.
 */
function roundStats(stats: TypingStats): TypingStats {
  return Object.fromEntries(
    Object.entries(stats).map(([k, v]: [string, number | number[]]) => [
      k,
      Array.isArray(v) || Number.isInteger(v) ? v : Math.round(v * 10000) / 10000,
    ]),
  ) as unknown as TypingStats;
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
      "Usage: npx tsx scripts/build-persona.ts --export <folder> --user <id|name> --out <folder> [--describe | --describe-only] [--notes <text>] [--about <text>] [--name <name>] [--max 3000] [--model <provider:model>] [--label-model <provider:model>] [--label-cache <file>] [--seed <text>]",
    );
    process.exit(1);
  }
  const max = Number(args.max);
  if (!Number.isInteger(max) || max < 1) throw new Error("--max must be a positive whole number");
  if ((args.notes || args.about) && !args.describe && !args["describe-only"]) {
    throw new Error("--notes and --about need --describe or --describe-only");
  }
  const locale = botLocale();

  const describeOnly = args["describe-only"];
  const describing = args.describe || describeOnly;
  // Media rates, follow-ups and picture replies need attachments, stickers and reactions, which
  // only the draft uses
  const exports = await readExports(
    args.export,
    describing ? { keepAttachments: true, keepMedia: true } : {},
  );
  const target = resolveTarget(exports, args.user);
  const name = args.name ?? target.name;
  const ownMessages = exports
    .flatMap((e) => e.messages)
    .filter((m) => m.author.id === target.id).length;
  // Every exchange, newest first; the bank keeps the newest `max`, pushback searches them all
  const allExchanges = collectExchanges(exports, target.id, Infinity);
  const exchanges = allExchanges.slice(0, max);
  if (!exchanges.length) throw new Error(`No usable messages from ${name} in the export`);
  // Typing stats, slur share, name address, reply share and picture replies count every reply,
  // repeats and all:
  // the bank drops repeated replies, and short ones ("lol", "ok") repeat most, so the bank alone
  // reads longer and more multi-line than the person really is
  const everyReply = exports.flatMap((e) => buildExchanges(e, target.id));
  const stats = typingStats(everyReply);
  const seed = args.seed ?? target.id;

  console.log(`\n${name} (${target.id}): ${ownMessages} messages > ${exchanges.length} exchanges`);
  console.log(
    `  every reply: ${everyReply.length}, with context: ${exchanges.filter((e) => e.context.length).length}, median reply ${stats.medianReplyChars} chars`,
  );
  const pct = (share = 0): string => `${(share * 100).toFixed(1)}%`;
  console.log(
    `  length deciles ${stats.lengthDeciles?.join(", ")}; lines per multi-line reply median ${stats.medianLinesPerMulti}, p90 ${stats.p90LinesPerMulti}; all caps ${pct(stats.allCaps)}, stretched ${pct(stats.stretched)}, repeated !? ${pct(stats.repeatedMarks)}`,
  );
  console.log("\nFive random exchanges, to check the grouping:");
  for (const ex of sample(exchanges, 5, seededRandom(`${seed}:preview`))) {
    console.log(`\n${exchangeText(ex, name)}`);
  }
  console.log("");

  const draftModel = args.model ?? DEFAULT_DRAFT_MODEL;
  const labelModel = args["label-model"] ?? DEFAULT_LABEL_MODEL;
  // Fail on a missing key or unknown provider before any paid call
  if (!describeOnly) {
    checkModelConfig(
      getOptional("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
      "EMBEDDING_MODEL",
      "embed",
    );
  }
  if (describing) {
    checkModelConfig(
      labelModel,
      args["label-model"] ? "--label-model" : "the insult labelling model",
    );
    checkModelConfig(draftModel, args.model ? "--model" : "the drafting model");
  }
  // Drafting is one long JSON answer that only arrives when it is finished, which can take
  // minutes, so the bot's one-minute per-try timeout would abort it and pay for each retry
  const spent: Record<string, TokenCount> = {};
  const ai = countingClient(createAiClient({ timeoutMs: SCRIPT_TIMEOUT_MS }), spent);
  mkdirSync(args.out, { recursive: true });

  if (!describeOnly) await writeBank(ai, name, exchanges, args.out, bankSources(exports));

  if (describing) {
    const ownDays = new Set(
      exports
        .flatMap((e) => e.messages.filter((m) => m.author.id === target.id))
        .map((m) => m.timestamp.slice(0, 10)),
    ).size;
    const allPhrases = repeatedPhrases(() => phraseMessages(exports), target.id);
    // The same day-spread bar as the media habits, so a one-week bit never reads as a catchphrase
    const phrases = allPhrases.filter((p) => isMediaHabit(p, ownDays));
    const topics = groupTopics(() => phraseMessages(exports), target.id);
    console.log(`Group words they avoid: ${topics.map((t) => t.word).join(", ")}`);
    const names = new Map(
      exports.flatMap((e) => e.messages).map((m) => [m.author.id, m.author.name]),
    );
    console.log(
      `Repeated phrases, ${phrases.length} of ${allPhrases.length} habits over ${ownDays} active days:\n  ${phrases
        .slice(0, 20)
        .map((p) => phraseLine(p, names))
        .join("\n  ")}`,
    );
    // Context lines carry usernames, so the person's own lines are matched by target.name
    const pushback = pushbackExchanges(allExchanges, target.name);
    console.log(`Pushback exchanges: ${pushback.length}`);
    // Every insult aimed at them, unanswered ones too, which exchanges never hold
    const incidents = exports.flatMap((e) => insultIncidents(e, target.id));
    const labelCacheFile = args["label-cache"] ?? path.join(args.out, LABEL_CACHE_FILE);
    const { cache, note } = readLabelCache(labelCacheFile, labelModel);
    console.log(
      `Insults aimed at ${name}: ${incidents.length}; labelling with ${labelModel} (${note})...`,
    );
    const labelled = await labelInsults(incidents, ai, {
      name: target.name,
      model: labelModel,
      seed: `${seed}:labels`,
      cache,
    });
    writeLabelCache(labelCacheFile, cache);
    const { counts } = labelled;
    console.log(`  ${passCountsText("gate", counts.gate)}`);
    console.log(`  ${passCountsText("reaction", counts.reaction)}`);
    console.log(
      `  ${counts.labelled} labelled (${counts.unanswered} unanswered, no call needed), ${counts.notInsult} not an insult, ${counts.gate.cached + counts.reaction.cached} labels from ${labelCacheFile}`,
    );
    const labelFailure = (failed: number): Error =>
      new Error(
        `Labelling failed: ${failed} batch call(s) threw after retries, so the shares would be incomplete. No draft written; the labels so far are cached in ${labelCacheFile}, so a re-run asks only for the rest.`,
      );
    if (counts.batchesFailed) throw labelFailure(counts.batchesFailed);
    // Chased after leaving someone: labelled before the paid draft, so a failure stops first
    const chased = exports.flatMap((e) => rePingCases(e, target.id));
    console.log(`Chased after leaving someone: ${chased.length}; labelling...`);
    const rePingLabels = await labelRePings(chased, ai, {
      name: target.name,
      model: labelModel,
      seed: `${seed}:labels`,
      cache,
    });
    writeLabelCache(labelCacheFile, cache);
    console.log(`  ${passCountsText("rePing", rePingLabels.counts)}`);
    if (rePingLabels.failed) throw labelFailure(1);
    const { labels } = labelled;
    const measured = measureReactions(incidents, labels);
    const samples = insultSamples(incidents, labels, `${seed}:samples`);
    const reactions = measured && {
      ...measured.reactions,
      ...(samples ? { samples } : {}),
    };
    if (reactions) console.log(`Reactions ${sharesText(reactions)}`);
    for (const [r, s] of Object.entries(samples ?? {})) {
      console.log(
        `  ${r}: ${s.lines.length} real answers kept of ${s.n}${s.deciles ? `, length deciles ${s.deciles.join(", ")}` : ""}`,
      );
    }
    if (measured?.kysRaw) {
      console.log(
        `kys raw ${sharesText(measured.kysRaw)}${measured.kysPrior ? `; prior (the other insults) ${sharesText(measured.kysPrior)} at weight ${measured.kysWeight!.toFixed(1)}` : "; no other insults to lean on"}`,
      );
    }
    if (reactions?.kys) console.log(`kys ${sharesText(reactions.kys)}`);
    if (reactions?.slurBack) {
      console.log(
        `Slur thrown back: ${Math.round(reactions.slurBack.share * reactions.slurBack.n)} of ${reactions.slurBack.n} times they hit back at a slur`,
      );
    }
    const shown = incidents.flatMap((incident, i) => {
      const label = labels[i];
      return label ? [{ incident, label }] : [];
    });
    const unanswered = shown.filter((x) => x.incident.answer === undefined).length;
    // Split by their real shares, at least one of each reaction they showed, then oldest first
    const byLabel = (r: InsultReaction): typeof shown => shown.filter((x) => x.label === r);
    const take = reactions
      ? spreadByShares(
          Object.fromEntries(INSULT_REACTIONS.map((r) => [r, byLabel(r).length])) as Record<
            InsultReaction,
            number
          >,
          reactions.shares,
          DESCRIBE_INSULTS,
        )
      : null;
    const insults = INSULT_REACTIONS.flatMap((r) =>
      take ? sample(byLabel(r), take[r], seededRandom(`${seed}:insults:${r}`)) : [],
    ).sort((a, b) => a.incident.at - b.incident.at);
    const targetNames = new Set<string>();
    for (const m of exports.flatMap((e) => e.messages)) {
      if (m.author.id !== target.id) continue;
      targetNames.add(m.author.name.toLowerCase());
      if (m.author.nickname?.trim()) targetNames.add(m.author.nickname.trim().toLowerCase());
    }
    const followUpsMeasured = measureFollowUps(exports.flatMap((e) => followUpCases(e, target.id)));
    if (followUpsMeasured) {
      const { followUps, weight } = followUpsMeasured;
      console.log(`Replied to while around ${keyedSharesText(followUps)}`);
      for (const bucket of FOLLOW_UP_DEPTHS) {
        const d = followUps.byDepth[bucket];
        if (d) console.log(`  depth ${bucket} ${keyedSharesText(d)}`);
      }
      console.log(`  each depth pulled towards the overall shares at weight ${weight.toFixed(1)}`);
    }
    const rePing = measureRePing(rePingLabels.labels);
    console.log(
      rePing
        ? `Chased after leaving someone ${keyedSharesText(rePing)}`
        : `Chased after leaving someone: under ${RE_PING_MIN_CASES} of ${chased.length} labelled, so none stored`,
    );
    const replyShare = measureReplyShare(everyReply);
    if (replyShare) {
      console.log(`Sent as a Discord reply: ${pct(replyShare.share)} of ${replyShare.n} answers`);
    }
    const pictureReplies = measurePictureReplies(everyReply);
    const pictureCount = everyReply.filter((ex) => ex.answersPicture).length;
    console.log(
      pictureReplies
        ? `Answers to a picture: ${pictureReplies.n}, length deciles ${pictureReplies.deciles.join(", ")}`
        : `Answers to a picture: ${pictureCount}, too few to store`,
    );
    const media = measureMediaRates(exports, target.id, targetNames);
    if (media) console.log(`Media rates:\n  ${mediaRatesText(media).join("\n  ")}`);
    const listed = new Map([...loadPeople()].map(([id, p]) => [id, p.names]));
    const nameAddress = measureNameAddress(
      everyReply,
      participantNames(exports, target.id, listed),
      target.name,
    );
    if (nameAddress) {
      console.log(
        `Call someone by name: ${(nameAddress.share * 100).toFixed(1)}% of ${nameAddress.replies} replies to someone`,
      );
    }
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
        replies: everyReply.map((ex) => ex.reply),
        phrases,
        topics,
        names,
        pushback: sample(pushback, DESCRIBE_PUSHBACK, seededRandom(`${seed}:pushback`)).sort(
          (a, b) => a.at - b.at,
        ),
        pushbackTotal: pushback.length,
        unanswered,
        reactions,
        insults,
        media,
      },
      args.notes,
      about,
      locale,
      seed,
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
    const draft = {
      comment:
        "Review and edit, then save as persona.json beside persona-examples.json." +
        (rare.length ? ` Quotes said fewer than ${QUOTE_MIN_USES} times: ${rareNote}` : ""),
      cloneUserId: target.id,
      name,
      baseDescription: drafted.baseDescription,
      ...(drafted.caricature ? { caricature: drafted.caricature } : {}),
      typingStats: roundStats(stats),
      ...(reactions ? { insultReactions: roundReactions(reactions) } : {}),
      ...(media ? { mediaRates: media } : {}),
      ...(nameAddress
        ? {
            nameAddress: {
              replies: nameAddress.replies,
              share: Math.round(nameAddress.share * 1000) / 1000,
            },
          }
        : {}),
      ...(followUpsMeasured
        ? {
            followUps: {
              ...roundShares(followUpsMeasured.followUps),
              byDepth: Object.fromEntries(
                Object.entries(followUpsMeasured.followUps.byDepth).map(([k, v]) => [
                  k,
                  roundShares(v),
                ]),
              ),
            },
          }
        : {}),
      ...(rePing ? { rePing: roundShares(rePing) } : {}),
      ...(replyShare
        ? { replyShare: { n: replyShare.n, share: Math.round(replyShare.share * 1000) / 1000 } }
        : {}),
      ...(pictureReplies ? { pictureReplies } : {}),
    };
    const draftFile = path.join(args.out, "persona.draft.json");
    writeFileSync(draftFile, `${JSON.stringify(draft, null, 2)}\n`);
    console.log(`Wrote ${draftFile}`);
  }
  const lines = spendLines(spent);
  if (lines.length)
    console.log(`\nChat tokens by provider (embeddings are not counted):\n${lines.join("\n")}`);
})().catch((err: unknown) => {
  console.error(err instanceof Error ? err.message : err);
  process.exit(1);
});
