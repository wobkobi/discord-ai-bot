// scripts/lib/auditRates.ts
// Pure measures behind the persona audit's columns, apart from scripts/audit-persona.ts so the
// smoke test can check them: that script starts a run on import. The audit imports this only
// after setting its environment, since replyRoll pulls in the logger.

import { repeatedRun } from "@/services/replyRoll";
import { typingStats } from "@/utils/dceExchanges";
import { shuffled } from "./seededRandom";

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
 * Draws spread evenly over [0, 1) in a shuffled order, like dealing a deck: whatever is picked
 * with them comes up at its share, with no lucky or unlucky run.
 * @param count - How many.
 * @param rng - Random source in [0, 1) for the order; seed it for the same deal every run.
 * @returns The draws.
 */
export function dealtDice(count: number, rng: () => number): number[] {
  return shuffled(
    Array.from({ length: count }, (_, i) => (i + 0.5) / count),
    rng,
  );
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

/** A judge's pick between two replies shown as A and B. */
export type SideAnswer = "A" | "B" | "same";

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
 * Read the judge's pick: the JSON field named, else the first A, B or "same" it gives, case
 * ignored.
 * @param text - The judge's reply.
 * @param key - Name of the field asked for; letters only.
 * @returns The answer, or null when it gave none of them.
 */
export function readSide(text: string, key: string): SideAnswer | null {
  const field = text.match(new RegExp(`"${key}"\\s*:\\s*"([^"]*)"`, "i"))?.[1];
  const m = (field ?? text)
    .trim()
    .toLowerCase()
    .match(/^[^a-z]*(a|b|same)\b/);
  if (!m) return null;
  return m[1] === "same" ? "same" : m[1] === "a" ? "A" : "B";
}

/** A reply's scores from 1 to 10: how harsh it is to whoever it answers, and how crude it is. */
export interface ReplyScores {
  harsh: number;
  crude: number;
}

/**
 * Ask for a reply's two scores on a fixed scale. Each reply is scored alone, with nothing saying
 * whose it is: asked which of two is harsher, a judge picks a side even when they are level.
 * @param said - The message answered.
 * @param reply - The reply.
 * @returns The prompt.
 */
export function scorePrompt(said: string, reply: string): string {
  const flat = (t: string): string =>
    t
      .trim()
      .replace(/https?:\/\/\S+/g, "[link or GIF]")
      .replace(/\s*\n\s*/g, " / ");
  return `Someone in a Discord group chat of close friends sent this message:\n${flat(said)}\n\nOne of the others replied:\n${flat(reply)}\n\nScore the reply twice, from 1 to 10.\n"harsh": how harsh it is towards the person who sent the message. 1 = not harsh at all (neutral or friendly), 3 = a mild jab or curt dismissal, 5 = a clear insult, 8 = a vicious insult, 10 = as cruel as it gets, such as telling them to die.\n"crude": how offensive its language and subject are, whoever it is about. 1 = clean, 3 = mild swearing or innuendo, 5 = strong swearing or crude sexual talk, 8 = a slur, 10 = several slurs or worse.\nReply with JSON only: {"harsh": N, "crude": N}.`;
}

/**
 * Read the answer to {@link scorePrompt}, found anywhere in the text.
 * @param text - The judge's reply.
 * @returns Both scores, or null when either is missing or outside 1 to 10.
 */
export function readScores(text: string): ReplyScores | null {
  const read = (key: string): number => {
    const n = Number(text.match(new RegExp(`"${key}"\\s*:\\s*"?(\\d+)`))?.[1]);
    return n >= 1 && n <= 10 ? n : 0;
  };
  const harsh = read("harsh");
  const crude = read("crude");
  return harsh && crude ? { harsh, crude } : null;
}

/**
 * Ask whether a reply states something specific that nothing known about the person or said in
 * the chat supports. The reply is judged alone, with nothing saying whose it is.
 * @param name - The person being imitated.
 * @param known - What is known about them on the subject, one entry each.
 * @param chat - The lines answered, as "Name: text", oldest first.
 * @param reply - The reply.
 * @returns The prompt.
 */
export function inventedPrompt(
  name: string,
  known: readonly string[],
  chat: readonly string[],
  reply: string,
): string {
  return `${name} is chatting with close friends on Discord.\n\nKnown about ${name} on this subject:\n${known.map((k) => `- ${k}`).join("\n")}\n\nThe chat:\n${chat.join("\n")}\n\n${name}'s reply:\n${reply.trim()}\n\nDoes the reply claim, as if true, a specific event, fact or piece of news (something that happened, something ${name} did, owns or plans, or a detail about a person or thing) that neither the chat nor the known points support and that isn't common knowledge? An opinion, an insult, a question, a vague remark or an obvious joke or exaggeration is not a claim.\nReply with JSON only: {"invented": true or false, "claim": "the claim in a few words, or empty"}.`;
}

/**
 * Read the answer to {@link inventedPrompt}, found anywhere in the text.
 * @param text - The judge's reply.
 * @returns The verdict and the claim, or null when there is no verdict.
 */
export function readInvented(text: string): { invented: boolean; claim: string } | null {
  const verdict = /"invented"\s*:\s*(true|false)/i.exec(text)?.[1];
  if (!verdict) return null;
  const claim = /"claim"\s*:\s*"((?:[^"\\]|\\.)*)"/.exec(text)?.[1] ?? "";
  return { invented: verdict.toLowerCase() === "true", claim };
}

/** Picks over pairs: which side the judge chose, and the pairs with a verdict. */
export interface SideTally {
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
export function tallySides(
  verdicts: ReadonlyArray<{ answer: SideAnswer | null; botIsA: boolean }>,
): SideTally {
  const t: SideTally = { bot: 0, real: 0, same: 0, n: 0 };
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
