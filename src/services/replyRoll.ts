// src/services/replyRoll.ts
// Persona-mode checks around one reply that never reach the model: whether an answer goes out as
// a plain message at the person's rate, whether an interjection is a reaction instead, and
// whether a reply repeats the bot's own recent words, says back a chat line or copies one of the
// real examples shown, which earns it one re-ask. Pure, with a swappable rng.

import type { CountedShare, MediaRates } from "@/types/persona";

/**
 * Whether one answer goes out as a plain channel message instead of a Discord reply, at the
 * person's measured share of answers sent as replies.
 * @param replyShare - Their share of answers sent as a Discord reply; none always replies.
 * @param rng - Random source in [0, 1), swappable for tests.
 * @returns True for a plain message, with chance one minus the share.
 */
export function rollPlainMessage(
  replyShare: CountedShare | undefined,
  rng: () => number = Math.random,
): boolean {
  return !!replyShare && rng() >= replyShare.share;
}

/**
 * Whether joining in unprompted is a reaction rather than a message, and which: reactions come
 * at the person's share of reactions among everything they did (replies plus reactions), and
 * the emoji is drawn by how often they used each. For a model that can't choose a reaction
 * itself, as a fine-tune never saw one.
 * @param rates - Their measured media rates; none never reacts.
 * @param rng - Random source in [0, 1), swappable for tests.
 * @returns The emoji as their rates name it (":name:" or a standard emoji), or undefined.
 */
export function rollReaction(
  rates: MediaRates | undefined,
  rng: () => number = Math.random,
): string | undefined {
  const used = rates?.reactionEmoji.filter((e) => e.uses > 0) ?? [];
  const reactions = rates?.reactions.uses ?? 0;
  if (!rates || !used.length || rng() >= reactions / (reactions + rates.replies)) return undefined;
  let pick = rng() * used.reduce((sum, e) => sum + e.uses, 0);
  for (const e of used) {
    pick -= e.uses;
    if (pick < 0) return e.name;
  }
  return used.at(-1)!.name;
}

/** Words in a row a reply may share with one of the bot's recent messages before it is a repeat. */
export const REPEAT_RUN_WORDS = 4;

/** The bot's own sent messages kept per channel for {@link repeatedRun}, live and in the audit. */
export const RECENT_OWN_KEEP = 10;

/**
 * A message as words for spotting a repeat: links and tags out, lower case, punctuation gone.
 * @param text - Message text.
 * @returns The words.
 */
function repeatWords(text: string): string[] {
  return text
    .replace(/https?:\/\/\S+|<[^<>\s]+>|\[[^\]\n]*\]/g, " ")
    .toLowerCase()
    .replace(/['’]/g, "")
    .replace(/[^\p{L}\p{N}]+/gu, " ")
    .trim()
    .split(" ")
    .filter(Boolean);
}

/**
 * The longest run of words in a row a reply shares with any of the bot's recent messages, when
 * it is {@link REPEAT_RUN_WORDS} or more, or is the whole of both however short: the bot
 * repeating its own bit. The two people checked gave the same answer twice within ten minutes
 * under 0.5% of the time. Words are compared lower case with punctuation stripped.
 * @param reply - The new reply.
 * @param recent - The bot's recent sent messages in this channel.
 * @param fewest - Words in a row that count as a repeat.
 * @returns The repeated run, or null when there is none.
 */
export function repeatedRun(
  reply: string,
  recent: readonly string[],
  fewest = REPEAT_RUN_WORDS,
): string | null {
  const words = repeatWords(reply);
  const whole = words.join(" ");
  let best: string[] = [];
  for (const earlier of recent) {
    const old = repeatWords(earlier);
    if (whole && old.join(" ") === whole) return whole;
    // Longest common run of words: run[j] is the run ending at words[i] and old[j]
    let prev = new Array<number>(old.length + 1).fill(0);
    for (let i = 1; i <= words.length; i++) {
      const row = new Array<number>(old.length + 1).fill(0);
      for (let j = 1; j <= old.length; j++) {
        if (words[i - 1] !== old[j - 1]) continue;
        row[j] = prev[j - 1]! + 1;
        if (row[j]! > best.length) best = words.slice(i - row[j]!, i);
      }
      prev = row;
    }
  }
  return best.length >= fewest ? best.join(" ") : null;
}

/**
 * The recent chat line a whole reply only says again, compared as {@link repeatedRun} does. The
 * two people checked sent a line someone else had just said in about 0.4% of messages, where the
 * model picks up a stray "right" from the chat and keeps answering with it.
 * @param reply - The new reply.
 * @param heard - What others just said, the message being answered included.
 * @returns The line, or null when the reply says anything else.
 */
export function echoedLine(reply: string, heard: readonly string[]): string | null {
  const whole = repeatWords(reply).join(" ");
  return (whole && heard.find((line) => repeatWords(line).join(" ") === whole)) || null;
}

/** Shortest shown real line whose word-for-word appearance in a reply is a copy. */
export const COPY_MIN_CHARS = 20;

/**
 * The real line a reply reproduces: the whole reply equals one, or it holds one of
 * {@link COPY_MIN_CHARS} or more word for word. Both sides are trimmed and compared lower case.
 * @param reply - The reply.
 * @param samples - The person's real lines shown to the model.
 * @returns The line copied, or null.
 */
export function copiedSample(reply: string, samples: readonly string[]): string | null {
  const r = reply.trim().toLowerCase();
  if (!r) return null;
  for (const sample of samples) {
    const s = sample.trim().toLowerCase();
    if (s && (r === s || (s.length >= COPY_MIN_CHARS && r.includes(s)))) return sample;
  }
  return null;
}

/** Why a reply gets its one re-ask, from {@link reAskFor}. */
export type ReAsk =
  | { repeated: string; echoed?: never; copied?: never }
  | { echoed: string; repeated?: never; copied?: never }
  | { copied: string; repeated?: never; echoed?: never };

/**
 * Whether a persona reply is asked for once more, and why. A run of words shared with one of the
 * bot's recent messages ({@link repeatedRun}) is checked first, then a line from the chat said
 * back ({@link echoedLine}), then an example reply reused ({@link copiedSample}). Only examples of
 * {@link COPY_MIN_CHARS} or more count: a short "lol" is everyone's, not a copy. One reason at
 * most, so a reply is asked again once.
 * @param reply - The reply as it would be sent.
 * @param recentOwn - The bot's recent sent messages in this channel.
 * @param heard - What others just said in the chat.
 * @param shown - The real replies in the examples the model was shown.
 * @returns The reason, or null for none.
 */
export function reAskFor(
  reply: string,
  recentOwn: readonly string[],
  heard: readonly string[] = [],
  shown: readonly string[] = [],
): ReAsk | null {
  const repeated = recentOwn.length ? repeatedRun(reply, recentOwn) : null;
  if (repeated) return { repeated };
  const echoed = echoedLine(reply, heard);
  if (echoed) return { echoed };
  const long = shown.filter((s) => s.trim().length >= COPY_MIN_CHARS);
  const copied = long.length ? copiedSample(reply, long) : null;
  return copied ? { copied } : null;
}
