// scripts/lib/followUps.ts
// How a person answers, measured from structure alone (who replied to whom, timing, reactions):
// what they do when someone replies to them while they are around (answer, react only or leave
// it) by how deep the back-and-forth runs, the times they were chased after leaving someone (for
// the re-ping labelling pass), how often they answer with a Discord reply, and how long they
// answer a picture. Pure, so the smoke test runs it on a fixture.

import type { ExampleLine } from "@/types/exampleBank";
import {
  type CountedShare,
  FOLLOW_UP_DEPTHS,
  FOLLOW_UP_OUTCOMES,
  FOLLOW_UP_RUN_GAP_MS,
  followUpDepth,
  type FollowUpOutcome,
  type FollowUps,
  type PictureReplies,
  RE_PING_REACTIONS,
  RE_PING_WINDOW_MS,
  type RePingReaction,
  type Shares,
} from "@/types/persona";
import {
  CHAT_TYPES,
  cleanContent,
  type DceExport,
  type DceMessage,
  deciles,
  type TimedExchange,
} from "@/utils/dceExchanges";

import {
  aimedAt,
  ANSWER_WINDOW_MS,
  answerAfter,
  blendShares,
  countShares,
  exampleLine,
  priorWeight,
  type TimedLine,
} from "./insultReactions";

/**
 * Longest gap since the person's last message for a reply to them to count as seen. The left
 * share climbs steeply with this gap, which is the person having gone and not a choice to leave
 * it; the bot is always there, so only replies that land seconds after they posted compare.
 */
export const FOLLOW_UP_PRESENT_MS = 20_000;

/** Fewest labelled re-pings before their shares are stored. */
export const RE_PING_MIN_CASES = 5;

/** Fewest answers to a picture before their length spread is stored. */
export const PICTURE_REPLIES_MIN = 20;

/** One time someone replied to the person while they were around. */
export interface FollowUpCase {
  at: number;
  /** User ID of whoever replied. */
  speakerId: string;
  outcome: FollowUpOutcome;
  /** Times the person had already answered this speaker in a row (gaps under 10 minutes), plus one. */
  depth: number;
}

/** One time the person was chased after leaving someone, then answered. */
export interface RePingCase {
  /** When they were chased. */
  at: number;
  /** Time from the reply they left to the chase. */
  gapMs: number;
  /** Their message that was replied to, when it is in the export, then the reply they left. */
  before: ExampleLine[];
  /** The chasing message. */
  ping: ExampleLine;
  /** Their answer to it, the whole burst. */
  answer: string;
}

/** A follow-up case with where it sits in the channel's lines. */
interface IndexedCase extends FollowUpCase {
  index: number;
}

/**
 * Whether the person reacted to a message; needs the export read with `keepMedia`.
 * @param m - The message.
 * @param targetId - The person's user ID.
 * @returns True when one of the reactions is theirs.
 */
function reactedBy(m: DceMessage, targetId: string): boolean {
  return (m.reactions ?? []).some((r) => r.users.some((u) => u.id === targetId));
}

/**
 * Walk one channel for follow-up cases. A run of replies from one speaker before the person's
 * next message is one case, keyed on the last, so two quick replies don't count as one left and
 * one answered; a reaction on an earlier one still counts. Messages with no text (a picture or
 * sticker alone) count, as they still reply or answer.
 * @param exp - One exported channel.
 * @param targetId - The person's user ID.
 * @returns The channel's lines and the cases, oldest first.
 */
function walkFollowUps(
  exp: DceExport,
  targetId: string,
): { msgs: TimedLine[]; byId: Map<string, DceMessage>; cases: IndexedCase[] } {
  const msgs = exp.messages
    .filter((m) => !m.author.isBot && CHAT_TYPES.has(m.type))
    .map((m) => ({ m, at: Date.parse(m.timestamp), text: cleanContent(m) }))
    .filter((x) => Number.isFinite(x.at));
  const byId = new Map(msgs.map((x) => [x.m.id, x.m]));
  const own = (k: number): boolean => msgs[k]!.m.author.id === targetId;
  const repliesToThem = (k: number): boolean => {
    const refId = msgs[k]!.m.reference?.messageId;
    return refId ? byId.get(refId)?.author.id === targetId : false;
  };
  // Index of the person's first message after each line; msgs.length when there is none
  const nextOwn = new Array<number>(msgs.length);
  for (let k = msgs.length - 1, next = msgs.length; k >= 0; k--) {
    nextOwn[k] = next;
    if (own(k)) next = k;
  }

  const cases: IndexedCase[] = [];
  const runs = new Map<string, { count: number; lastAt: number }>();
  // Speakers whose earlier reply in a merged run got a reaction from the person
  const carried = new Set<string>();
  let lastOwnAt = -Infinity;
  for (let i = 0; i < msgs.length; i++) {
    const cur = msgs[i]!;
    if (own(i)) {
      lastOwnAt = cur.at;
      continue;
    }
    if (!repliesToThem(i) || cur.at - lastOwnAt > FOLLOW_UP_PRESENT_MS) continue;
    const speakerId = cur.m.author.id;
    const reacted = carried.has(speakerId) || reactedBy(cur.m, targetId);
    let later = false;
    for (let k = i + 1; k < nextOwn[i]! && msgs[k]!.at - cur.at <= ANSWER_WINDOW_MS; k++) {
      const next = msgs[k]!;
      if (
        next.m.author.id === speakerId &&
        repliesToThem(k) &&
        next.at - lastOwnAt <= FOLLOW_UP_PRESENT_MS
      ) {
        later = true;
        break;
      }
    }
    if (later) {
      if (reacted) carried.add(speakerId);
      continue;
    }
    carried.delete(speakerId);
    const j = nextOwn[i]!;
    const answered = j < msgs.length && msgs[j]!.at - cur.at <= ANSWER_WINDOW_MS;
    const outcome: FollowUpOutcome = answered ? "answered" : reacted ? "reacted" : "left";
    const run = runs.get(speakerId);
    const depth = run && cur.at - run.lastAt < FOLLOW_UP_RUN_GAP_MS ? run.count + 1 : 1;
    if (answered) runs.set(speakerId, { count: depth, lastAt: msgs[j]!.at });
    else runs.delete(speakerId);
    cases.push({ at: cur.at, speakerId, outcome, depth, index: i });
  }
  return { msgs, byId, cases };
}

/**
 * Every time someone else answered one of the person's messages with a Discord reply while they
 * were around (posted in the channel in the previous {@link FOLLOW_UP_PRESENT_MS}), with what they
 * did: posted within {@link ANSWER_WINDOW_MS} (answered), else reacted to it, else left it.
 * @param exp - One exported channel, read with `keepMedia` so reactions are seen.
 * @param targetId - The person's user ID.
 * @returns The cases, oldest first.
 */
export function followUpCases(exp: DceExport, targetId: string): FollowUpCase[] {
  return walkFollowUps(exp, targetId).cases.map((c) => ({
    at: c.at,
    speakerId: c.speakerId,
    outcome: c.outcome,
    depth: c.depth,
  }));
}

/**
 * Every time the person left a follow-up, the same speaker came back at them ({@link aimedAt})
 * within {@link RE_PING_WINDOW_MS}, and they answered that. One chase answers one left reply.
 * @param exp - One exported channel, read with `keepMedia`.
 * @param targetId - The person's user ID.
 * @returns The cases, oldest first.
 */
export function rePingCases(exp: DceExport, targetId: string): RePingCase[] {
  const { msgs, byId, cases } = walkFollowUps(exp, targetId);
  const lineById = new Map(msgs.map((x) => [x.m.id, x]));
  const out: RePingCase[] = [];
  const used = new Set<number>();
  for (const c of cases) {
    if (c.outcome !== "left") continue;
    let ping = -1;
    for (let k = c.index + 1; k < msgs.length && msgs[k]!.at - c.at <= RE_PING_WINDOW_MS; k++) {
      const m = msgs[k]!.m;
      if (m.author.id === c.speakerId && aimedAt(m, msgs[k - 1]?.m, byId, targetId)) {
        ping = k;
        break;
      }
    }
    if (ping < 0 || used.has(ping)) continue;
    const { answer } = answerAfter(msgs, ping, targetId);
    if (!answer?.trim()) continue;
    used.add(ping);
    const left = msgs[c.index]!;
    const refId = left.m.reference?.messageId;
    const theirs = refId ? lineById.get(refId) : undefined;
    out.push({
      at: msgs[ping]!.at,
      gapMs: msgs[ping]!.at - c.at,
      before: [...(theirs?.text ? [exampleLine(theirs)] : []), exampleLine(left)],
      ping: exampleLine(msgs[ping]!),
      answer: answer.trim(),
    });
  }
  return out;
}

/** {@link measureFollowUps}' result, with what the log reports beside it. */
export interface MeasuredFollowUps {
  followUps: FollowUps;
  /** Weight of the overall shares in each depth's blend, from {@link priorWeight}. */
  weight: number;
}

/**
 * Shares of each outcome overall and per depth bucket. Each bucket's shares are pulled towards
 * the overall ones by a weight from {@link priorWeight}, measured from how much the person's
 * outcomes differ between speakers, so a thin bucket leans on the rest.
 * @param cases - Every follow-up case.
 * @returns The shares, or undefined when there are no cases.
 */
export function measureFollowUps(cases: readonly FollowUpCase[]): MeasuredFollowUps | undefined {
  const overall = countShares(
    cases.map((c) => c.outcome),
    FOLLOW_UP_OUTCOMES,
  );
  if (!overall) return undefined;
  const bySpeaker = new Map<string, FollowUpOutcome[]>();
  for (const c of cases)
    bySpeaker.set(c.speakerId, [...(bySpeaker.get(c.speakerId) ?? []), c.outcome]);
  const weight = priorWeight([...bySpeaker.values()], overall);
  const byDepth: FollowUps["byDepth"] = {};
  for (const bucket of FOLLOW_UP_DEPTHS) {
    const raw = countShares(
      cases.filter((c) => followUpDepth(c.depth) === bucket).map((c) => c.outcome),
      FOLLOW_UP_OUTCOMES,
    );
    if (raw) byDepth[bucket] = blendShares(raw, overall, weight);
  }
  return { followUps: { ...overall, byDepth }, weight };
}

/**
 * Shares of each re-ping label, from {@link RE_PING_MIN_CASES} labelled cases up.
 * @param labels - One label per case, null where it had none.
 * @returns The shares, or undefined under the minimum.
 */
export function measureRePing(
  labels: ReadonlyArray<RePingReaction | null>,
): Shares<RePingReaction> | undefined {
  const shares = countShares(labels, RE_PING_REACTIONS);
  return shares && shares.n >= RE_PING_MIN_CASES ? shares : undefined;
}

/**
 * Whether an exchange answers someone: it replies to their message, has their lines before it,
 * or follows their picture.
 * @param ex - The exchange.
 * @returns True when it answers someone.
 */
function isAnswer(ex: TimedExchange): boolean {
  return ex.viaReply === true || ex.context.length > 0 || ex.answersPicture === true;
}

/**
 * Share of the person's answers sent as a Discord reply rather than a plain message.
 * @param exchanges - Every reply of theirs, from buildExchanges.
 * @returns The count of answers and the share, or undefined when none answers anyone.
 */
export function measureReplyShare(exchanges: readonly TimedExchange[]): CountedShare | undefined {
  const answers = exchanges.filter(isAnswer);
  if (!answers.length) return undefined;
  return { n: answers.length, share: answers.filter((ex) => ex.viaReply).length / answers.length };
}

/**
 * Length spread of the person's answers to a message holding a picture, from
 * {@link PICTURE_REPLIES_MIN} answers up.
 * @param exchanges - Every reply of theirs, built from exports read with `keepAttachments`.
 * @returns The count and length deciles, or undefined under the minimum.
 */
export function measurePictureReplies(
  exchanges: readonly TimedExchange[],
): PictureReplies | undefined {
  const lengths = exchanges.filter((ex) => ex.answersPicture).map((ex) => ex.reply.length);
  return lengths.length >= PICTURE_REPLIES_MIN
    ? { n: lengths.length, deciles: deciles(lengths) }
    : undefined;
}
