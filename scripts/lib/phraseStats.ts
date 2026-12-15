// scripts/lib/phraseStats.ts
// Phrase statistics for the persona builder: which phrases a person really repeats, which
// quotes in a drafted description they said only once (or never), and which exchanges show
// them being insulted or challenged.

import { CHAT_TYPES, cleanContent, type DceExport } from "@/utils/dceExchanges";

/** One message reduced to what the counts need. */
export interface PhraseMessage {
  authorId: string;
  /** Cleaned message text. */
  text: string;
  /** Day the message was sent, such as "2026-03-14". */
  day: string;
  /** Who it answers: the author of the message it replies to, or of the one just before it. */
  toId?: string;
}

/** How many of a phrase's uses went to one person. */
export interface PhraseTarget {
  id: string;
  uses: number;
}

/** A phrase the person uses far more than the rest of the group. */
export interface RepeatedPhrase {
  phrase: string;
  /** Distinct days they used it on. */
  days: number;
  /** How many times more often they use it than everyone else, per message. */
  lift: number;
  /** Messages of theirs it appears in. */
  uses: number;
  /** Their message count over the phrase's uses: it turns up in 1 of this many messages. */
  oneIn: number;
  /** The people its uses answered, most first (at most 3). */
  to: PhraseTarget[];
}

/** How recent someone else's message must be for a non-reply to count as answering it. */
const ANSWER_WINDOW_MS = 10 * 60_000;

/**
 * Every human chat message in the exports, reduced for {@link repeatedPhrases}. A generator,
 * so the whole group's messages are never copied into one array. A message answers the author
 * of the message it replies to, else whoever else spoke last within {@link ANSWER_WINDOW_MS}.
 * @param exports - The parsed exports.
 * @yields {PhraseMessage} Author, cleaned text, UTC day and who each message answers.
 */
export function* phraseMessages(exports: readonly DceExport[]): Generator<PhraseMessage> {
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

/** Tuning for {@link repeatedPhrases}. */
export interface PhraseOptions {
  /** Fewest distinct days a phrase needs, so a one-day bit doesn't count as a habit. */
  minDays: number;
  /** Lowest lift kept; common words ("the", "lol") sit near 1. */
  minLift: number;
  /**
   * Lowest lift for a single word. Higher, because everyday words ("yeah", "guys") clear the
   * phrase bar on sheer volume while saying nothing about the person.
   */
  minLiftSingle: number;
  /** Longest phrase, in words. */
  maxWords: number;
  /** Phrases returned. */
  limit: number;
}

export const DEFAULT_PHRASE_OPTIONS: PhraseOptions = {
  minDays: 3,
  minLift: 6,
  minLiftSingle: 8,
  maxWords: 4,
  limit: 50,
};

/**
 * Lowercase words of a message. Links, mentions and custom emotes (":asuza_laugh:") are
 * dropped so a pasted URL, a ping or an emote name never reads as something said; curly
 * apostrophes become straight ones so "don’t" and "don't" count together.
 * @param text - Cleaned message text.
 * @returns The words, in order.
 */
export function phraseWords(text: string): string[] {
  return (
    text
      .toLowerCase()
      .replace(/https?:\/\/\S+|www\.\S+/g, " ")
      .replace(/[@#]\S+/g, " ")
      .replace(/:\w+:/g, " ")
      .replace(/[‘’`]/g, "'")
      .match(/[a-z0-9]+(?:'[a-z]+)?/g) ?? []
  );
}

/**
 * Every phrase of 1 to `maxWords` words in a message, each once, so a word typed five times in
 * one message counts as one use.
 * @param text - Cleaned message text.
 * @param maxWords - Longest phrase.
 * @returns The distinct phrases.
 */
function messagePhrases(text: string, maxWords: number): Set<string> {
  const words = phraseWords(text);
  const out = new Set<string>();
  for (let i = 0; i < words.length; i++) {
    for (let n = 1; n <= maxWords && i + n <= words.length; n++) {
      out.add(words.slice(i, i + n).join(" "));
    }
  }
  return out;
}

/**
 * The phrases a person repeats: used on at least `minDays` distinct days and `minLift` times more
 * often per message than the rest of the group, ranked by days times log of lift. Two passes over
 * `messages()` bound memory: the first counts only the person's phrases, the second everyone's use
 * of those candidates. A shorter phrase is dropped when a longer one containing it was used on at
 * least 80% as many days ("bro what" over "bro").
 * @param messages - Returns a fresh pass over every message in the export, from everyone.
 * @param targetId - The person's user ID.
 * @param options - Thresholds; {@link DEFAULT_PHRASE_OPTIONS} by default.
 * @returns Phrases, best first.
 */
export function repeatedPhrases(
  messages: () => Iterable<PhraseMessage>,
  targetId: string,
  options: PhraseOptions = DEFAULT_PHRASE_OPTIONS,
): RepeatedPhrase[] {
  const own = new Map<string, { days: Set<string>; uses: number; to: Map<string, number> }>();
  let ownTotal = 0;
  let otherTotal = 1;
  for (const m of messages()) {
    if (m.authorId !== targetId) continue;
    ownTotal++;
    for (const p of messagePhrases(m.text, options.maxWords)) {
      const entry = own.get(p) ?? { days: new Set<string>(), uses: 0, to: new Map() };
      entry.days.add(m.day);
      entry.uses++;
      if (m.toId) entry.to.set(m.toId, (entry.to.get(m.toId) ?? 0) + 1);
      own.set(p, entry);
    }
  }
  const candidates = new Map(
    [...own].filter(([, e]) => e.days.size >= options.minDays).map(([p, e]) => [p, e]),
  );
  if (!candidates.size || !ownTotal) return [];

  const otherUses = new Map<string, number>();
  for (const m of messages()) {
    if (m.authorId === targetId) continue;
    // +1 smoothing (otherTotal starts at 1): a phrase nobody else used gets a large, finite lift
    otherTotal++;
    for (const p of messagePhrases(m.text, options.maxWords)) {
      if (candidates.has(p)) otherUses.set(p, (otherUses.get(p) ?? 0) + 1);
    }
  }
  const scored = [...candidates]
    .map(([phrase, e]) => ({
      phrase,
      days: e.days.size,
      lift: e.uses / ownTotal / (((otherUses.get(phrase) ?? 0) + 1) / otherTotal),
      uses: e.uses,
      oneIn: Math.round(ownTotal / e.uses),
      to: [...e.to]
        .map(([id, uses]) => ({ id, uses }))
        .sort((a, b) => b.uses - a.uses)
        .slice(0, 3),
    }))
    .filter((p) => p.lift >= (p.phrase.includes(" ") ? options.minLift : options.minLiftSingle));

  // For each phrase, the most days any longer kept phrase containing it was used on
  const containedIn = new Map<string, number>();
  for (const p of scored) {
    const words = p.phrase.split(" ");
    for (let i = 0; i < words.length; i++) {
      for (let n = 1; i + n <= words.length; n++) {
        if (n === words.length) continue;
        const sub = words.slice(i, i + n).join(" ");
        containedIn.set(sub, Math.max(containedIn.get(sub) ?? 0, p.days));
      }
    }
  }
  const rank = (p: RepeatedPhrase): number => p.days * Math.log(p.lift);
  const ranked = scored
    .filter((p) => (containedIn.get(p.phrase) ?? 0) < p.days * 0.8)
    .sort((a, b) => rank(b) - rank(a))
    .slice(0, options.limit * 3);
  return joinOverlaps(ranked, options.maxWords)
    .sort((a, b) => rank(b) - rank(a))
    .slice(0, options.limit)
    .map((p) => ({ ...p, lift: Math.round(p.lift * 10) / 10 }));
}

/**
 * Tuning for {@link ownTopics}. Looser than the catchphrase bar: a subject someone keeps coming
 * back to (a game, a job, a car) is a word the group uses too, only less.
 */
export const OWN_TOPIC_OPTIONS: PhraseOptions = {
  minDays: 4,
  minLift: 3,
  minLiftSingle: 3,
  maxWords: 2,
  limit: 80,
};

/**
 * The subjects a person brings up more than the rest of the group, one or two words each, by the
 * same count as {@link repeatedPhrases}. Filler words come back with them, so the drafting model
 * picks out the real subjects.
 * @param messages - Returns a fresh pass over every message in the export, from everyone.
 * @param targetId - The person's user ID.
 * @returns Words and pairs, best first.
 */
export function ownTopics(
  messages: () => Iterable<PhraseMessage>,
  targetId: string,
): RepeatedPhrase[] {
  return repeatedPhrases(messages, targetId, OWN_TOPIC_OPTIONS);
}

/** A word the rest of the group uses often that the person all but never does. */
export interface GroupTopic {
  word: string;
  /** Distinct days other people used it. */
  otherDays: number;
  /** Messages from others per use: it turns up in 1 of this many. */
  otherOneIn: number;
  /** Messages of the person's it appears in. */
  own: number;
}

/** Tuning for {@link groupTopics}. */
export interface TopicOptions {
  /** Fewest distinct days others used a word, so a one-week craze doesn't count. */
  minDays: number;
  /** Highest rate of the person's own use, as a share of the group's per-message rate. */
  maxShare: number;
  /** Words returned. */
  limit: number;
}

export const DEFAULT_TOPIC_OPTIONS: TopicOptions = { minDays: 20, maxShare: 0.15, limit: 100 };

/**
 * Single words the rest of the group keeps coming back to (on at least `minDays` days) while the
 * person uses them at under `maxShare` of the group's per-message rate: the group's games, shows
 * and running topics they stay out of, mixed with names and slang of other people's that the
 * drafting model sorts out. Ranked by others' days, weighted by how completely the person
 * avoids the word. Words under 3 letters and plain numbers are skipped, and apostrophes are
 * ignored, so "dont" from the group and "don't" from the person are one word.
 * @param messages - Returns a pass over every message in the export, from everyone.
 * @param targetId - The person's user ID.
 * @param options - Thresholds; {@link DEFAULT_TOPIC_OPTIONS} by default.
 * @returns Words, most avoided group topic first.
 */
export function groupTopics(
  messages: () => Iterable<PhraseMessage>,
  targetId: string,
  options: TopicOptions = DEFAULT_TOPIC_OPTIONS,
): GroupTopic[] {
  const own = new Map<string, number>();
  const other = new Map<string, { uses: number; days: Set<string> }>();
  let ownTotal = 0;
  let otherTotal = 0;
  for (const m of messages()) {
    const words = new Set(
      phraseWords(m.text)
        .map((w) => w.replaceAll("'", ""))
        .filter((w) => w.length >= 3 && !/^\d+$/.test(w)),
    );
    if (m.authorId === targetId) {
      ownTotal++;
      for (const w of words) own.set(w, (own.get(w) ?? 0) + 1);
      continue;
    }
    otherTotal++;
    for (const w of words) {
      const entry = other.get(w) ?? { uses: 0, days: new Set<string>() };
      entry.uses++;
      entry.days.add(m.day);
      other.set(w, entry);
    }
  }
  if (!ownTotal || !otherTotal) return [];
  return [...other]
    .filter(([, e]) => e.days.size >= options.minDays)
    .map(([word, e]) => {
      const ownUses = own.get(word) ?? 0;
      const share = ownUses / ownTotal / (e.uses / otherTotal);
      return {
        word,
        otherDays: e.days.size,
        otherOneIn: Math.round(otherTotal / e.uses),
        own: ownUses,
        share,
      };
    })
    .filter((t) => t.share <= options.maxShare)
    .sort((a, b) => b.otherDays * (1 - b.share) - a.otherDays * (1 - a.share))
    .slice(0, options.limit)
    .map((t) => ({ word: t.word, otherDays: t.otherDays, otherOneIn: t.otherOneIn, own: t.own }));
}

/**
 * Rejoin a catchphrase longer than `maxWords`, which the counts split into overlapping
 * full-length pieces ("bro what are you", "what are you on"). Two pieces join when one ends
 * with the other's first `maxWords - 1` words and their day counts are within 80% of each
 * other; the joined phrase keeps the lower count. Repeats until nothing joins.
 * @param phrases - Ranked phrases.
 * @param maxWords - Piece length the counts used.
 * @returns The phrases with chains joined.
 */
function joinOverlaps(phrases: RepeatedPhrase[], maxWords: number): RepeatedPhrase[] {
  const out = [...phrases];
  const close = (a: number, b: number): boolean => Math.min(a, b) >= Math.max(a, b) * 0.8;
  for (let joined = true; joined;) {
    joined = false;
    for (let i = 0; i < out.length && !joined; i++) {
      const a = out[i]!;
      const aWords = a.phrase.split(" ");
      if (aWords.length < maxWords) continue;
      const tail = aWords.slice(-(maxWords - 1)).join(" ");
      const j = out.findIndex((b, k) => {
        if (k === i || !close(a.days, b.days)) return false;
        const bWords = b.phrase.split(" ");
        return bWords.length >= maxWords && bWords.slice(0, maxWords - 1).join(" ") === tail;
      });
      if (j < 0) continue;
      const b = out[j]!;
      // The rarer piece bounds how often the whole phrase was said, and to whom
      const rarer = a.uses <= b.uses ? a : b;
      const merged: RepeatedPhrase = {
        ...rarer,
        phrase: `${a.phrase} ${b.phrase
          .split(" ")
          .slice(maxWords - 1)
          .join(" ")}`,
        days: Math.min(a.days, b.days),
        lift: Math.min(a.lift, b.lift),
      };
      out.splice(Math.max(i, j), 1);
      out.splice(Math.min(i, j), 1, merged);
      joined = true;
    }
  }
  return out;
}

/** A quote from a drafted description and how many of the person's messages contain it. */
export interface QuoteCount {
  quote: string;
  uses: number;
}

/**
 * Count how often each quote in a description appears in the person's own messages. Quotes are text
 * in curly or straight double quotes; a " / " inside one marks a burst, so each part is counted on
 * its own and the rarest decides. Matching is by containment, ignoring case, apostrophe style and
 * spacing. Custom emotes are removed from the messages first, so a quoted emote name ("lisacat")
 * counts as never said.
 * @param description - Drafted persona text.
 * @param ownTexts - Every message the person sent, cleaned.
 * @returns Each quote with its use count, in the order they appear.
 */
export function countQuotes(description: string, ownTexts: readonly string[]): QuoteCount[] {
  const norm = (s: string): string =>
    s.toLowerCase().replace(/[‘’`]/g, "'").replace(/\s+/g, " ").trim();
  const texts = ownTexts.map((t) => norm(t.replace(/:\w+:/g, " ")));
  return [...description.matchAll(/[“"]([^”"]+)[”"]/g)].map(([, quote = ""]) => {
    const parts = quote.split(" / ").map(norm).filter(Boolean);
    const uses = Math.min(...parts.map((part) => texts.filter((t) => t.includes(part)).length));
    return { quote, uses: Number.isFinite(uses) ? uses : 0 };
  });
}
