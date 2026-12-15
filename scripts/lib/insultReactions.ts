// scripts/lib/insultReactions.ts
// How a person really reacts when someone insults them, found across a whole export. Exchanges
// only hold messages the person answered, so an insult they ignored never shows up there; this
// walks each channel in order and records what they did next, a reply or nothing. Pure, so the
// smoke test runs it on a fixture.

import type { ExampleLine } from "@/types/exampleBank";
import { INSULT_REACTIONS, type InsultReaction, type InsultReactions } from "@/types/persona";
import { CHAT_TYPES, cleanContent, type DceExport, type DceMessage } from "@/utils/dceExchanges";

import { SLUR_RE } from "./edgeStats";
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
 * they answer is one incident, keyed on the last, so spam doesn't count as many ignores; so are
 * insults from two people that one answer follows, so that answer counts once. The earlier
 * insult stays in the context either way.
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
  // Index of the last incident's insult, to keep it in a merged incident's context
  let lastInsultAt = -1;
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

    // Someone else's insult before the answer the last incident already has: one answer to both
    const sameAnswer = prev !== undefined && prev.answer !== undefined && i < lastAnswerAt;
    const merge = followUp || sameAnswer;
    const start = Math.max(0, i - CONTEXT_LINES);
    const context = msgs.slice(start, i).map(line);
    if (merge && lastInsultAt < start) context.unshift(prev.insult);
    const incident: InsultIncident = {
      at: cur.at,
      context,
      insult: line(cur),
      kys: KYS_RE.test(cur.text),
      answer,
    };
    // A later insult before the same answer, or in the same unanswered run, replaces the earlier
    if (merge) {
      incident.kys ||= prev.kys;
      out[out.length - 1] = incident;
    } else {
      out.push(incident);
    }
    lastAnswerAt = answerAt;
    lastInsultAt = i;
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

/**
 * How many insults the person's overall shares are worth as a prior for a subset of their
 * insults, estimated from their own data (empirical Bayes). Their labelled insults are grouped
 * by who threw them, and the method of moments for a Dirichlet-multinomial finds the weight `m`
 * at which the groups stray from the overall shares by as much as they really do: a group of n
 * has its chi-square inflated by (n + m) / (1 + m) over pure sampling noise.
 * @param groups - Labels per group (one group per insulter); groups under two say nothing of spread.
 * @param overall - Shares over every labelled insult.
 * @returns The weight: 0 when groups differ wildly, capped at the overall count when they differ
 *   no more than noise, as the prior rests on that many insults and can't count for more.
 */
export function priorWeight(
  groups: ReadonlyArray<readonly InsultReaction[]>,
  overall: ReactionShares,
): number {
  const used = groups.filter((g) => g.length >= 2);
  const total = used.reduce((sum, g) => sum + g.length, 0);
  const seen = INSULT_REACTIONS.filter((r) => overall.shares[r] > 0);
  if (used.length < 2 || seen.length < 2) return overall.n;
  // Pearson chi-square of each group against the overall shares
  let chi = 0;
  for (const g of used) {
    for (const r of seen) {
      const share = g.filter((l) => l === r).length / g.length;
      chi += (g.length * (share - overall.shares[r]) ** 2) / overall.shares[r];
    }
  }
  // Expected chi-square at weight m; (1 - n/N) corrects for the shares being estimated
  const expected = (m: number): number =>
    used.reduce(
      (sum, g) => sum + (1 - g.length / total) * (seen.length - 1) * ((g.length + m) / (1 + m)),
      0,
    );
  if (chi >= expected(0)) return 0;
  if (chi <= expected(overall.n)) return overall.n;
  // expected() falls as m grows, so bisect between 0 and the cap
  let lo = 0;
  let hi = overall.n;
  for (let i = 0; i < 60; i++) {
    const mid = (lo + hi) / 2;
    if (expected(mid) > chi) lo = mid;
    else hi = mid;
  }
  return (lo + hi) / 2;
}

/**
 * Pull a subset's shares towards the overall ones: (count + m * overall) / (n + m) per reaction.
 * @param subset - The subset's raw count and shares.
 * @param overall - Shares over every labelled insult.
 * @param weight - Prior weight from {@link priorWeight}.
 * @returns The raw count with blended shares.
 */
export function blendShares(
  subset: ReactionShares,
  overall: ReactionShares,
  weight: number,
): ReactionShares {
  const shares = Object.fromEntries(
    INSULT_REACTIONS.map((r) => [
      r,
      (subset.shares[r] * subset.n + weight * overall.shares[r]) / (subset.n + weight),
    ]),
  ) as Record<InsultReaction, number>;
  return { n: subset.n, shares };
}

/**
 * Split a number of examples across reactions in proportion to their shares, by largest
 * shortfall, never more than a reaction has, and at least one for each reaction that has any.
 * @param available - Examples on hand per reaction.
 * @param shares - The person's measured share of each reaction.
 * @param total - Examples wanted in all.
 * @returns How many to take of each.
 */
export function spreadByShares(
  available: Readonly<Record<InsultReaction, number>>,
  shares: Readonly<Record<InsultReaction, number>>,
  total: number,
): Record<InsultReaction, number> {
  const take = Object.fromEntries(
    INSULT_REACTIONS.map((r) => [r, available[r] > 0 ? 1 : 0]),
  ) as Record<InsultReaction, number>;
  let left = total - INSULT_REACTIONS.reduce((sum, r) => sum + take[r], 0);
  while (left > 0) {
    const open = INSULT_REACTIONS.filter((r) => take[r] < available[r]);
    if (!open.length) break;
    const next = open.reduce((best, r) =>
      shares[r] * total - take[r] > shares[best] * total - take[best] ? r : best,
    );
    take[next]++;
    left--;
  }
  return take;
}

/** {@link measureReactions}' result, with what the log reports beside it. */
export interface MeasuredReactions {
  reactions: InsultReactions;
  /** Death wishes' own shares before the blend, when any were labelled. */
  kysRaw?: ReactionShares;
  /** The prior the kys shares are pulled towards: the shares of every other insult. */
  kysPrior?: ReactionShares;
  /** Weight of that prior, from {@link priorWeight}. */
  kysWeight?: number;
}

/**
 * Measured reactions over the labelled insults, with death wishes on their own whenever any were
 * labelled. Their shares are pulled towards those of the person's other insults by a weight
 * from {@link priorWeight}, so a handful of death wishes leans on the rest and many stand alone.
 * Slur-back counts the times they hit back at an insult holding a slur, and how many of those
 * answers held one too.
 * @param incidents - The insults.
 * @param labels - One label per incident, null where it was left out.
 * @returns The reactions and the kys working, or undefined when none were labelled.
 */
export function measureReactions(
  incidents: readonly InsultIncident[],
  labels: ReadonlyArray<InsultReaction | null>,
): MeasuredReactions | undefined {
  const all = reactionShares(labels);
  if (!all) return undefined;
  const rest = labels.map((l, i) => (incidents[i]!.kys ? null : l));
  const kysRaw = reactionShares(labels.map((l, i) => (incidents[i]!.kys ? l : null)));
  const kysPrior = reactionShares(rest);
  let kys: ReactionShares | undefined;
  let kysWeight: number | undefined;
  if (kysRaw && kysPrior) {
    const byInsulter = new Map<string, InsultReaction[]>();
    incidents.forEach((inc, i) => {
      const label = rest[i];
      if (!label) return;
      const group = byInsulter.get(inc.insult.name) ?? [];
      group.push(label);
      byInsulter.set(inc.insult.name, group);
    });
    kysWeight = priorWeight([...byInsulter.values()], kysPrior);
    kys = blendShares(kysRaw, kysPrior, kysWeight);
  } else {
    // Every labelled insult was a death wish, so there is nothing else to lean on
    kys = kysRaw;
  }
  // search, not test: SLUR_RE is global, and test would carry lastIndex between calls
  const slurHits = incidents.filter(
    (inc, i) =>
      labels[i] === "hitBack" && inc.answer !== undefined && inc.insult.text.search(SLUR_RE) >= 0,
  );
  const slurBack = slurHits.length
    ? {
        n: slurHits.length,
        share: slurHits.filter((inc) => inc.answer!.search(SLUR_RE) >= 0).length / slurHits.length,
      }
    : undefined;
  return {
    reactions: { ...all, ...(kys ? { kys } : {}), ...(slurBack ? { slurBack } : {}) },
    ...(kysRaw ? { kysRaw } : {}),
    ...(kysPrior && kysRaw ? { kysPrior } : {}),
    ...(kysWeight !== undefined ? { kysWeight } : {}),
  };
}

/**
 * Round shares to three places so the draft stays readable. The slur-back share keeps four, as
 * the bot states it as a count (share times n, rounded), which must come back exact.
 * @param r - Measured reactions.
 * @returns The same, rounded.
 */
export function roundReactions(r: InsultReactions): InsultReactions {
  const round = (x: ReactionShares): ReactionShares => ({
    n: x.n,
    shares: Object.fromEntries(
      INSULT_REACTIONS.map((k) => [k, Math.round(x.shares[k] * 1000) / 1000]),
    ) as Record<InsultReaction, number>,
  });
  return {
    ...round(r),
    ...(r.kys ? { kys: round(r.kys) } : {}),
    ...(r.slurBack
      ? { slurBack: { n: r.slurBack.n, share: Math.round(r.slurBack.share * 10000) / 10000 } }
      : {}),
  };
}
