// scripts/lib/parrot.ts
// Parroting: how often a reply brings up something the persona sheet names when nobody in the
// chat did. A bot told about a catchphrase or a pet topic works it into unrelated replies, so the
// audit holds its share to the real person's over the same messages. Pure.

import type { TopicNote } from "@/types/persona";
import { countQuotes, phraseWords, type RepeatedPhrase } from "./phraseStats";

/** The parts of a persona file the bot reads as text. */
export interface SheetText {
  baseDescription: string;
  caricature?: string;
  topicNotes?: readonly TopicNote[];
}

/** One message answered, with the bot's and the real reply to it. */
export interface AnsweredPair {
  /** The lines before the reply. */
  ctx: string;
  bot: string;
  real: string;
}

/** How often each side brought up a named term nobody had mentioned. */
export interface ParrotTally {
  /** Share of the bot's replies holding at least one. */
  bot: number;
  /** The same over the real replies to the same messages. */
  real: number;
  n: number;
  /** Replies per term, most used by the bot first; terms neither side used are left out. */
  terms: Array<{ term: string; bot: number; real: number }>;
}

/**
 * Words joined by single spaces with one at each end, so a phrase is found as whole words only.
 * @param text - Any text.
 * @returns Such as " hop on now ".
 */
function spaced(text: string): string {
  return ` ${phraseWords(text).join(" ")} `;
}

/**
 * Names written in a text: runs of capitalised words of 3 letters or more that don't open a
 * sentence or a list line, such as a game or a show. A name that only ever opens one is missed.
 * @param text - The sheet's text.
 * @returns Each run as written.
 */
export function properNames(text: string): string[] {
  const word = "[A-Z][A-Za-z0-9']{2,}";
  return [...text.matchAll(new RegExp(`(?<=[a-z0-9,;)'"][ ]["(]?)${word}(?: ${word})*`, "g"))].map(
    ([name]) => name,
  );
}

/**
 * The terms a sheet names: the words that bring up its topic notes, anything in double quotes,
 * every name in it ({@link properNames}), and every habit phrase or topic of the person's
 * written anywhere in its text. People are left out, as naming a friend has its own column.
 * @param sheet - The persona's text.
 * @param habits - The person's repeated phrases and topics, as the builder counts them.
 * @param people - Usernames and names of the people in the group.
 * @returns Lower-case terms, each once.
 */
export function sheetTerms(
  sheet: SheetText,
  habits: readonly RepeatedPhrase[],
  people: readonly string[] = [],
): string[] {
  const text = `${sheet.baseDescription}\n${sheet.caricature ?? ""}`;
  const words = spaced(text);
  const quotes = countQuotes(text, []).flatMap((q) => q.quote.split(" / "));
  const triggers = (sheet.topicNotes ?? []).flatMap((n) => n.words ?? []);
  const terms = [...quotes, ...triggers, ...properNames(text)].map((t) => phraseWords(t).join(" "));
  const named = habits.map((h) => h.phrase).filter((p) => words.includes(` ${p} `));
  const friends = new Set(people.map((p) => phraseWords(p).join(" ")));
  return [...new Set([...terms, ...named])].filter((t) => t && !friends.has(t));
}

/**
 * The terms a reply brings up on its own: in the reply, in none of the lines before it.
 * @param ctx - The lines before the reply.
 * @param reply - The reply.
 * @param terms - Terms from {@link sheetTerms}.
 * @returns The terms, in the order given.
 */
export function unprompted(ctx: string, reply: string, terms: readonly string[]): string[] {
  const before = spaced(ctx);
  const said = spaced(reply);
  return terms.filter((t) => said.includes(` ${t} `) && !before.includes(` ${t} `));
}

/**
 * Count unprompted named terms on both sides over the messages both answered.
 * @param pairs - The messages with both replies; one with an empty reply is left out.
 * @param terms - Terms from {@link sheetTerms}.
 * @returns The tally.
 */
export function tallyParrot(pairs: readonly AnsweredPair[], terms: readonly string[]): ParrotTally {
  const used = pairs.filter((p) => p.bot.trim() && p.real.trim());
  const counts = new Map<string, { bot: number; real: number }>();
  const hits = { bot: 0, real: 0 };
  for (const p of used) {
    for (const side of ["bot", "real"] as const) {
      const found = unprompted(p.ctx, p[side], terms);
      if (found.length) hits[side]++;
      for (const term of found) {
        const c = counts.get(term) ?? { bot: 0, real: 0 };
        c[side]++;
        counts.set(term, c);
      }
    }
  }
  const n = Math.max(1, used.length);
  return {
    bot: hits.bot / n,
    real: hits.real / n,
    n: used.length,
    terms: [...counts]
      .map(([term, c]) => ({ term, ...c }))
      .sort((a, b) => b.bot - a.bot || a.term.localeCompare(b.term)),
  };
}
