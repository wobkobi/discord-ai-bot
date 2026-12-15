// scripts/lib/replyMoves.ts
// The person's ordinary replies, for the move pass: what they answered when a line was aimed at
// them and wasn't an insult. Picked from a seeded shuffle, so a gate that later marks one more
// line an insult drops that reply and keeps the rest of the pick. Pure, so the smoke test runs
// it on a fixture.

import type { ExampleLine } from "@/types/exampleBank";
import { REPLY_MOVES, type ReplyMove, type ReplyMoves } from "@/types/persona";
import type { DceExport } from "@/utils/dceExchanges";
import {
  aimedAt,
  answerAfter,
  CONTEXT_LINES,
  countShares,
  exampleLine,
  gateLines,
  labelSamples,
  roundShares,
  swearShares,
  timedLines,
} from "./insultReactions";
import { seededRandom, shuffled } from "./seededRandom";

/** Exchanges, newest first, the move items are drawn from. */
export const MOVE_POOL = 3000;

/** Ordinary replies labelled per person. */
export const MOVE_ITEMS = 600;

/** Replies labelled twice by the agreement check. */
export const MOVE_CHECK_ITEMS = 100;

/** One ordinary reply: a line aimed at the person and what they said next. */
export interface MoveItem {
  /** When their reply started. */
  at: number;
  /** Up to {@link CONTEXT_LINES} lines before the line answered, oldest first. */
  context: ExampleLine[];
  /** The line aimed at them. */
  said: ExampleLine;
  /** Their reply. */
  answer: string;
  /** The line answered with the lines before it, as the gate pass reads it, to skip an insult. */
  gate: string;
}

/**
 * Every line aimed at the person ({@link aimedAt}) that they answered, with the answer. A reply
 * that is a Discord reply to some other message isn't an answer to it. Lines before one answer
 * share it, so the last of them is kept, as an insult incident keeps its last insult.
 * @param exp - One exported channel.
 * @param targetId - The person's user ID.
 * @returns The replies, in channel order, insults included.
 */
export function moveItems(exp: DceExport, targetId: string): MoveItem[] {
  const msgs = timedLines(exp);
  const byId = new Map(msgs.map((x) => [x.m.id, x.m]));
  const byAnswer = new Map<number, MoveItem>();
  for (let i = 0; i < msgs.length; i++) {
    const cur = msgs[i]!;
    if (cur.m.author.id === targetId) continue;
    if (!aimedAt(cur.m, msgs[i - 1]?.m, byId, targetId)) continue;
    const { answer, answerAt } = answerAfter(msgs, i, targetId);
    if (answer === undefined) continue;
    const ref = msgs[answerAt]!.m.reference?.messageId;
    if (ref && ref !== cur.m.id) continue;
    byAnswer.set(answerAt, {
      at: msgs[answerAt]!.at,
      context: msgs.slice(Math.max(0, i - CONTEXT_LINES), i).map(exampleLine),
      said: exampleLine(cur),
      answer,
      gate: gateLines(msgs, i),
    });
  }
  return [...byAnswer.values()];
}

/**
 * The replies to label: every channel's {@link moveItems} from `since` on, in a seeded shuffle
 * of all of them, the first `count` once the lines `isInsult` passes are out. Insults are taken
 * out after the shuffle, so a reply keeps its place when the gate later marks another line.
 * @param exports - The parsed exports.
 * @param targetId - The person's user ID.
 * @param isInsult - Whether the last of some gate lines insults the person.
 * @param since - Earliest reply time kept, the start of the newest {@link MOVE_POOL} exchanges.
 * @param count - Replies wanted.
 * @param seed - Seeds the shuffle.
 * @returns Up to `count` replies.
 */
export function pickMoveItems(
  exports: readonly DceExport[],
  targetId: string,
  isInsult: (lines: string) => boolean,
  since: number,
  count: number,
  seed: string,
): MoveItem[] {
  const all = exports
    .flatMap((e) => moveItems(e, targetId))
    .filter((it) => it.at >= since)
    .sort((a, b) => a.at - b.at);
  return shuffled(all, seededRandom(seed))
    .filter((it) => !isInsult(it.gate))
    .slice(0, count);
}

/**
 * Measured moves over labelled replies, with up to 30 real replies of each.
 * @param items - The replies.
 * @param labels - One move per reply, null where it had no majority.
 * @param seed - Seeds the pick of real replies per move.
 * @returns The moves rounded for the draft, or undefined when none were labelled.
 */
export function measureMoves(
  items: readonly MoveItem[],
  labels: ReadonlyArray<ReplyMove | null>,
  seed: string,
): ReplyMoves | undefined {
  const shares = countShares(labels, REPLY_MOVES);
  if (!shares) return undefined;
  const samples: NonNullable<ReplyMoves["samples"]> = {};
  for (const m of REPLY_MOVES) {
    const entry = labelSamples(
      items.flatMap((it, i) => (labels[i] === m ? [it.answer] : [])),
      `${seed}:${m}`,
    );
    if (entry) samples[m] = entry;
  }
  const swear = swearShares(
    items.map((it, i) => ({ label: labels[i] ?? null, answer: it.answer })),
    REPLY_MOVES,
  );
  return { ...roundShares(shares), swear, ...(Object.keys(samples).length ? { samples } : {}) };
}
