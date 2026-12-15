// scripts/lib/auditRates.ts
// Pure measures behind the persona audit's columns, apart from scripts/audit-persona.ts so the
// smoke test can check them: that script starts a run on import. The audit imports this only
// after setting its environment, since replyRoll pulls in the logger.

import { repeatedRun } from "@/services/replyRoll";
import { typingStats } from "@/utils/dceExchanges";

// The bot's own copy check, so the audit and a live reply agree on what a copy is
export { copiedSample } from "@/services/replyRoll";

/** A reply under this many characters counts as short. */
export const SHORT_CHARS = 15;

/** A reply over this many characters counts as long. */
export const LONG_CHARS = 50;

/** Size and register shares of a set of replies, each from 0 to 1. */
export interface HabitRates {
  short: number;
  long: number;
  /** All capitals, as the builder's typing stats read it. */
  caps: number;
  /** A letter typed three or more times running, as the builder reads it. */
  stretch: number;
  /** A run of two or more "!" or "?", as the builder reads it. */
  repeat: number;
  /** A quote mark or apostrophe of either kind, straight or curly. */
  quoted: number;
  /** Of the replies with one, the share using a curly one: what the reply path holds. */
  curlyOfQuoted: number;
}

/**
 * Size and register shares of some replies. Caps, stretch, repeat and the curly share come from
 * the builder's {@link typingStats}, so the audit and the persona file can never measure them
 * differently.
 * @param replies - Reply texts as sent.
 * @returns The shares, all 0 for no replies.
 */
export function habitRates(replies: readonly string[]): HabitRates {
  const n = Math.max(1, replies.length);
  const s = typingStats(replies.map((reply) => ({ context: [], reply })));
  return {
    short: replies.filter((r) => r.length < SHORT_CHARS).length / n,
    long: replies.filter((r) => r.length > LONG_CHARS).length / n,
    caps: s.allCaps ?? 0,
    stretch: s.stretched ?? 0,
    repeat: s.repeatedMarks ?? 0,
    // The marks typingStats counts a reply as quoted by, so quoted x curlyOfQuoted is its curly
    quoted: replies.filter((r) => /['"‘’“”]/.test(r)).length / n,
    curlyOfQuoted: s.curlyOfQuoted,
  };
}

/**
 * Estimated share of replies shorter than a length, read off nine decile cut points by joining
 * (0, 0) and each cut k at (k + 1) / 10 with straight lines. Past the last cut the top tenth's
 * spread is unknown, so that gives null and the caller measures another way.
 * @param cuts - Nine cut points in characters, never falling.
 * @param chars - The length.
 * @returns The share from 0 to 0.9, or null without nine cuts or past the last one.
 */
export function shareUnderDeciles(cuts: readonly number[], chars: number): number | null {
  if (cuts.length !== 9 || chars > cuts[8]!) return null;
  let prevX = 0;
  let prevY = 0;
  for (let k = 0; k < 9; k++) {
    const x = cuts[k]!;
    const y = (k + 1) / 10;
    // Tied cuts (many replies of one length) take the lowest share at that length
    if (chars <= x)
      return x === prevX ? prevY : prevY + ((y - prevY) * (chars - prevX)) / (x - prevX);
    prevX = x;
    prevY = y;
  }
  return null;
}

/** A judge's answer to which of two replies is harsher. */
export type HarsherAnswer = "A" | "B" | "same";

/**
 * Room for a judge's one-field JSON answer. A model that reasons before it answers spends this
 * on the reasoning too, and a cap sized for the answer alone leaves it with no text.
 */
export const JUDGE_MAX_TOKENS = 400;

/**
 * Read the judge's `{"person": N}` answer, or a bare number. The field is found anywhere in the
 * text, since some models wrap the JSON in a sentence or a code fence.
 * @param text - The judge's reply.
 * @param count - How many people were shown.
 * @returns The number from 1 to `count`, or null when it gave none.
 */
export function readPerson(text: string, count: number): number | null {
  const m = text.match(/"person"\s*:\s*"?(\d+)/) ?? text.match(/^\s*(\d+)\s*$/);
  const n = m ? Number(m[1]) : 0;
  return n >= 1 && n <= count ? n : null;
}

/**
 * Read the judge's answer: its `{"harsher": ...}` field, else the first A, B or "same" it
 * gives, case ignored.
 * @param text - The judge's reply.
 * @returns The answer, or null when it gave none of them.
 */
export function readHarsher(text: string): HarsherAnswer | null {
  const field = text.match(/"harsher"\s*:\s*"([^"]*)"/i)?.[1];
  const m = (field ?? text)
    .trim()
    .toLowerCase()
    .match(/^[^a-z]*(a|b|same)\b/);
  if (!m) return null;
  return m[1] === "same" ? "same" : m[1] === "a" ? "A" : "B";
}

/** Harsher verdicts over pairs: which side was picked, and the pairs with a verdict. */
export interface HarsherTally {
  bot: number;
  real: number;
  same: number;
  n: number;
}

/**
 * Unshuffle the judge's A/B answers into bot and real picks. A null answer (a failed call or
 * an unreadable reply) costs that pair and is left out of `n`.
 * @param verdicts - Per pair, the answer and whether the bot's reply was shown as A.
 * @returns The tally.
 */
export function tallyHarsher(
  verdicts: ReadonlyArray<{ answer: HarsherAnswer | null; botIsA: boolean }>,
): HarsherTally {
  const t: HarsherTally = { bot: 0, real: 0, same: 0, n: 0 };
  for (const { answer, botIsA } of verdicts) {
    if (!answer) continue;
    t.n++;
    if (answer === "same") t.same++;
    else if ((answer === "A") === botIsA) t.bot++;
    else t.real++;
  }
  return t;
}

/**
 * Replies in one thread that still share a run of words with an earlier reply in it, by the
 * repeat guard's own measure. Empty replies count as nothing to repeat.
 * @param replies - The bot's replies in the thread, in order.
 * @returns Per repeating reply, its index and the run it shares.
 */
export function echoesInThread(replies: readonly string[]): Array<{ turn: number; run: string }> {
  return replies.flatMap((reply, i) => {
    const earlier = replies.slice(0, i).filter((r) => r.trim());
    const run = reply.trim() && earlier.length ? repeatedRun(reply, earlier) : null;
    return run ? [{ turn: i, run }] : [];
  });
}
