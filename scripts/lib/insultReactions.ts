// scripts/lib/insultReactions.ts
// How a person really reacts when someone insults them, found across a whole export. Exchanges
// only hold messages the person answered, so an insult they ignored never shows up there; this
// walks each channel in order and records what they did next, a reply or nothing. Pure, so the
// smoke test runs it on a fixture.

import type { ExampleLine } from "@/types/exampleBank";
import { INSULT_REACTIONS, type InsultReaction } from "@/types/persona";
import { CHAT_TYPES, cleanContent, type DceExport, type DceMessage } from "@/utils/dceExchanges";

import { isPushback } from "./phraseStats";

/** Death wishes, the harshest pushback; measured on their own as well as with the rest. */
export const KYS_RE = /\b(?:kys|kill (?:your|ur) ?self|go die|neck (?:your|ur) ?self)\b/i;

/** How long after an insult their next message still counts as the answer to it. */
const ANSWER_WINDOW_MS = 5 * 60_000;

/** How recently they must have posted in the channel to count as present for the insult. */
const PRESENT_WINDOW_MS = 5 * 60_000;

/** Gap below which their consecutive messages are one answer. */
const BURST_GAP_MS = 60_000;

/** Lines kept before the insult, for the classifier to read. */
const CONTEXT_LINES = 3;

const MAX_TEXT = 300;

/** One time someone insulted the person while they were around. */
export interface InsultIncident {
  at: number;
  /** Up to {@link CONTEXT_LINES} lines before the insult, oldest first. */
  context: ExampleLine[];
  insult: ExampleLine;
  /** Whether the insult is a death wish ({@link KYS_RE}). */
  kys: boolean;
  /** Their next burst in the channel within the answer window; undefined when they said nothing. */
  answer?: string;
}

/** Shares of each reaction over some incidents, from {@link reactionShares}. */
export interface ReactionShares {
  n: number;
  shares: Record<InsultReaction, number>;
}

/**
 * Whether a message is aimed at the target: a Discord reply to one of their messages, a message
 * that mentions them, or the next line straight after theirs when it replies to and mentions
 * nobody else.
 * @param m - The possible insult.
 * @param prev - The message just before it in the channel.
 * @param byId - Messages by ID, to resolve a Discord reply.
 * @param targetId - The person's user ID.
 * @returns True when it is aimed at them.
 */
function aimedAt(
  m: DceMessage,
  prev: DceMessage | undefined,
  byId: ReadonlyMap<string, DceMessage>,
  targetId: string,
): boolean {
  const refId = m.reference?.messageId;
  const ref = refId ? byId.get(refId) : undefined;
  if (ref) return ref.author.id === targetId;
  const mentions = m.mentions ?? [];
  if (mentions.length) return mentions.some((x) => x.id === targetId);
  return prev?.author.id === targetId;
}

/**
 * Every insult aimed at the person while they were present (posted in the channel within the
 * last few minutes), with their next burst in the channel or nothing. A run of insults before
 * they answer is one incident, keyed on the last, so spam doesn't count as many ignores.
 * @param exp - One exported channel.
 * @param targetId - The person's user ID.
 * @returns The incidents, oldest first.
 */
export function insultIncidents(exp: DceExport, targetId: string): InsultIncident[] {
  const msgs = exp.messages
    .filter((m) => !m.author.isBot && CHAT_TYPES.has(m.type))
    .map((m) => ({ m, at: Date.parse(m.timestamp), text: cleanContent(m) }))
    .filter((x) => x.text && Number.isFinite(x.at));
  const byId = new Map(msgs.map((x) => [x.m.id, x.m]));
  const line = (x: (typeof msgs)[number]): ExampleLine => ({
    name: x.m.author.name,
    text: x.text.slice(0, MAX_TEXT).replace(/[\uD800-\uDBFF]$/, ""),
  });

  const out: InsultIncident[] = [];
  // Index of the message that answered the last incident; insults before it share that answer
  let lastAnswerAt = -1;
  let lastOwnAt = -Infinity;
  for (let i = 0; i < msgs.length; i++) {
    const cur = msgs[i]!;
    if (cur.m.author.id === targetId) {
      lastOwnAt = cur.at;
      continue;
    }
    if (cur.at - lastOwnAt > PRESENT_WINDOW_MS) continue;
    if (!isPushback(cur.text)) continue;
    // A follow-up insult from the same person, before any answer, is aimed where the first was
    const prev = out.at(-1);
    const followUp =
      prev !== undefined &&
      (prev.answer === undefined || i < lastAnswerAt) &&
      prev.insult.name === cur.m.author.name &&
      cur.at - prev.at <= ANSWER_WINDOW_MS;
    if (!followUp && !aimedAt(cur.m, msgs[i - 1]?.m, byId, targetId)) continue;

    // Their answer: the first own message within the window, extended to its burst
    let answer: string | undefined;
    let answerAt = -1;
    for (let j = i + 1; j < msgs.length && msgs[j]!.at - cur.at <= ANSWER_WINDOW_MS; j++) {
      if (msgs[j]!.m.author.id !== targetId) continue;
      const parts = [msgs[j]!.text];
      for (let k = j + 1; k < msgs.length; k++) {
        const next = msgs[k]!;
        if (next.m.author.id !== targetId || next.at - msgs[k - 1]!.at > BURST_GAP_MS) break;
        parts.push(next.text);
      }
      answer = parts
        .join("\n")
        .slice(0, MAX_TEXT * 2)
        .replace(/[\uD800-\uDBFF]$/, "");
      answerAt = j;
      break;
    }

    const incident: InsultIncident = {
      at: cur.at,
      context: msgs.slice(Math.max(0, i - CONTEXT_LINES), i).map(line),
      insult: line(cur),
      kys: KYS_RE.test(cur.text),
      answer,
    };
    // A later insult in the same unanswered run replaces the earlier one
    if (followUp) {
      incident.kys ||= prev.kys;
      out[out.length - 1] = incident;
    } else {
      out.push(incident);
    }
    lastAnswerAt = answerAt;
  }
  return out;
}

/**
 * Share of each reaction among labelled incidents; labels of null (not really an insult) are
 * left out.
 * @param labels - One label per incident, or null.
 * @returns The count and shares, or undefined when none are labelled.
 */
export function reactionShares(
  labels: ReadonlyArray<InsultReaction | null>,
): ReactionShares | undefined {
  const kept = labels.filter((l): l is InsultReaction => l !== null);
  if (!kept.length) return undefined;
  const shares = Object.fromEntries(
    INSULT_REACTIONS.map((r) => [r, kept.filter((l) => l === r).length / kept.length]),
  ) as Record<InsultReaction, number>;
  return { n: kept.length, shares };
}
