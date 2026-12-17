// scripts/lib/followUps.ts
// How a person answers, measured from structure alone (who replied to whom, timing, reactions):
// what they do when someone replies to them while they are around (answer, react only or leave
// it) by how deep the back-and-forth runs, and how often they answer with a Discord reply. Pure,
// so the smoke test runs it on a fixture.

import {
  type CountedShare,
  FOLLOW_UP_DEPTHS,
  FOLLOW_UP_OUTCOMES,
  FOLLOW_UP_RUN_GAP_MS,
  followUpDepth,
  type FollowUpOutcome,
  type FollowUps,
} from "@/types/persona";
import {
  CHAT_TYPES,
  cleanContent,
  type DceExport,
  type DceMessage,
  type TimedExchange,
} from "@/utils/dceExchanges";

import {
  ANSWER_WINDOW_MS,
  blendShares,
  countShares,
  priorWeight,
  type TimedLine,
} from "./insultReactions";

/**
 * Longest gap since the person's last message for a reply to them to count as seen. The left
 * share climbs steeply with this gap, which is the person having gone and not a choice to leave
 * it; the bot is always there, so only replies that land seconds after they posted compare.
 */
export const FOLLOW_UP_PRESENT_MS = 20_000;

/** One time someone replied to the person while they were around. */
export interface FollowUpCase {
  at: number;
  /** User ID of whoever replied. */
  speakerId: string;
  outcome: FollowUpOutcome;
  /** Times the person had already answered this speaker in a row (gaps under 10 minutes), plus one. */
  depth: number;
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
 * Every time someone else answered one of the person's messages with a Discord reply while they
 * were around (posted in the channel in the previous {@link FOLLOW_UP_PRESENT_MS}), with what they
 * did: posted within {@link ANSWER_WINDOW_MS} (answered), else reacted to it, else left it. A run
 * of replies from one speaker before the person's next message is one case, keyed on the last, so
 * two quick replies don't count as one left and one answered; a reaction on an earlier one still
 * counts. Messages with no text (a picture or sticker alone) count, as they still reply or answer.
 * @param exp - One exported channel, read with `keepMedia` so reactions are seen.
 * @param targetId - The person's user ID.
 * @returns The cases, oldest first.
 */
export function followUpCases(exp: DceExport, targetId: string): FollowUpCase[] {
  const msgs: TimedLine[] = exp.messages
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

  const cases: FollowUpCase[] = [];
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
    cases.push({ at: cur.at, speakerId, outcome, depth });
  }
  return cases;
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
