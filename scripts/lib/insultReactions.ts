// scripts/lib/insultReactions.ts
// How a person really reacts when someone insults them, found across a whole export. Exchanges
// only hold messages the person answered, so an insult they ignored never shows up there; this
// walks each channel in order and records what they did next, a reply or nothing. Pure, so the
// smoke test runs it on a fixture.

import type { ExampleLine } from "@/types/exampleBank";
import {
  INSULT_REACTIONS,
  type InsultReaction,
  type InsultReactions,
  type ReactionSamples,
  SAMPLED_REACTIONS,
  type Shares,
} from "@/types/persona";
import {
  CHAT_TYPES,
  cleanContent,
  type DceExport,
  type DceMessage,
  deciles,
  replyHas,
} from "@/utils/dceExchanges";

import { SLUR_RE } from "./edgeStats";
import { sample, seededRandom } from "./seededRandom";

/** Death wishes, the harshest pushback; measured on their own as well as with the rest. */
export const KYS_RE = /\b(?:kys|kill (?:your|ur) ?self|go die|neck (?:your|ur) ?self)\b/i;

/** How long after an insult their next message still counts as the answer to it. */
export const ANSWER_WINDOW_MS = 5 * 60_000;

/** How recently they must have posted in the channel to count as present for the insult. */
const PRESENT_WINDOW_MS = 5 * 60_000;

/** Gap below which their consecutive messages are one answer. */
const BURST_GAP_MS = 60_000;

/** Lines kept before the insult, for the classifier to read. */
export const CONTEXT_LINES = 3;

/** Longest line kept, and the cut for each real answer kept as a sample. */
export const MAX_TEXT = 300;

/** Most real answers kept per sampled reaction. */
const MAX_SAMPLES = 30;

/** Fewest answers of a reaction before their length deciles are stored. */
const SAMPLE_DECILES_MIN = 10;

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
export type ReactionShares = Shares<InsultReaction>;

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
export function aimedAt(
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

/** A channel message with its time and cleaned text, as the incident finders walk them. */
export interface TimedLine {
  m: DceMessage;
  at: number;
  text: string;
}

/**
 * A channel's human chat messages with their times and cleaned text, in export order; empty and
 * undated ones are dropped.
 * @param exp - One exported channel.
 * @returns The lines.
 */
export function timedLines(exp: DceExport): TimedLine[] {
  return exp.messages
    .filter((m) => !m.author.isBot && CHAT_TYPES.has(m.type))
    .map((m) => ({ m, at: Date.parse(m.timestamp), text: cleanContent(m) }))
    .filter((x) => x.text && Number.isFinite(x.at));
}

/**
 * The person's answer to line `i`: their first message with text within
 * {@link ANSWER_WINDOW_MS}, extended to its burst (their messages under {@link BURST_GAP_MS}
 * apart). A picture or sticker alone before it is passed over, as it has nothing to read.
 * @param msgs - The channel's lines.
 * @param i - Index of the line answered.
 * @param targetId - The person's user ID.
 * @returns The answer text and the index it starts at, or no answer and -1.
 */
export function answerAfter(
  msgs: readonly TimedLine[],
  i: number,
  targetId: string,
): { answer: string | undefined; answerAt: number } {
  const from = msgs[i]!.at;
  for (let j = i + 1; j < msgs.length && msgs[j]!.at - from <= ANSWER_WINDOW_MS; j++) {
    if (msgs[j]!.m.author.id !== targetId || !msgs[j]!.text.trim()) continue;
    const parts = [msgs[j]!.text];
    for (let k = j + 1; k < msgs.length; k++) {
      const next = msgs[k]!;
      if (next.m.author.id !== targetId || next.at - msgs[k - 1]!.at > BURST_GAP_MS) break;
      if (next.text.trim()) parts.push(next.text);
    }
    const answer = parts
      .join("\n")
      .slice(0, MAX_TEXT * 2)
      .replace(/[\uD800-\uDBFF]$/, "");
    return { answer, answerAt: j };
  }
  return { answer: undefined, answerAt: -1 };
}

/**
 * A line with the {@link CONTEXT_LINES} lines before it, as "name: text" lines: what the gate
 * pass reads to decide whether the last line insults the person.
 * @param msgs - The channel's lines.
 * @param i - Index of the line.
 * @returns The lines, the one judged last.
 */
export function gateLines(msgs: readonly TimedLine[], i: number): string {
  return msgs
    .slice(Math.max(0, i - CONTEXT_LINES), i + 1)
    .map(exampleLine)
    .map((l) => `${l.name}: ${l.text}`)
    .join("\n");
}

/**
 * Every insult aimed at the person while they were present (posted in the channel within the
 * last few minutes), with their next burst in the channel or nothing. Whether a line is an
 * insult is `isInsult`'s call, made on {@link gateLines}; only lines aimed at the person, or
 * following one of their insulter's insults, are asked. A run of insults before they answer is
 * one incident, keyed on the last, so spam doesn't count as many ignores; so are insults from
 * two people that one answer follows, so that answer counts once. The earlier insult stays in
 * the context either way.
 * @param exp - One exported channel.
 * @param targetId - The person's user ID.
 * @param isInsult - Whether the last of some gate lines insults the person.
 * @param presentMs - How recently they must have posted to count as present.
 * @returns The incidents, oldest first.
 */
export function insultIncidents(
  exp: DceExport,
  targetId: string,
  isInsult: (lines: string) => boolean,
  presentMs = PRESENT_WINDOW_MS,
): InsultIncident[] {
  const msgs = timedLines(exp);
  const byId = new Map(msgs.map((x) => [x.m.id, x.m]));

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
    if (cur.at - lastOwnAt > presentMs) continue;
    // A follow-up insult from the same person, before any answer, is aimed where the first was
    const prev = out.at(-1);
    const followUp =
      prev !== undefined &&
      (prev.answer === undefined || i < lastAnswerAt) &&
      prev.insult.name === cur.m.author.name &&
      cur.at - prev.at <= ANSWER_WINDOW_MS;
    if (!followUp && !aimedAt(cur.m, msgs[i - 1]?.m, byId, targetId)) continue;
    if (!isInsult(gateLines(msgs, i))) continue;

    const { answer, answerAt } = answerAfter(msgs, i, targetId);

    // Someone else's insult before the answer the last incident already has: one answer to both
    const sameAnswer = prev !== undefined && prev.answer !== undefined && i < lastAnswerAt;
    const merge = followUp || sameAnswer;
    const start = Math.max(0, i - CONTEXT_LINES);
    const context = msgs.slice(start, i).map(exampleLine);
    if (merge && lastInsultAt < start) context.unshift(prev.insult);
    const incident: InsultIncident = {
      at: cur.at,
      context,
      insult: exampleLine(cur),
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
 * The gate lines {@link insultIncidents} would ask about that are not decided yet, as gate lines.
 * An undecided line counts as no insult, so a follow-up from the same speaker is only reached
 * once the line before it is known to be one: gate these, then call again until none are left.
 * @param exp - One exported channel.
 * @param targetId - The person's user ID.
 * @param known - Whether a gate line is an insult, or undefined when it has not been decided.
 * @param presentMs - How recently they must have posted to count as present.
 * @returns The undecided gate lines, in channel order.
 */
export function insultCandidates(
  exp: DceExport,
  targetId: string,
  known: (lines: string) => boolean | undefined,
  presentMs = PRESENT_WINDOW_MS,
): string[] {
  const asked: string[] = [];
  insultIncidents(
    exp,
    targetId,
    (lines) => {
      const decided = known(lines);
      if (decided === undefined) asked.push(lines);
      return decided === true;
    },
    presentMs,
  );
  return asked;
}

/**
 * One line as an example line: author's username and the text cut to {@link MAX_TEXT}, a split
 * surrogate pair losing its stray half.
 * @param x - The line.
 * @returns The example line.
 */
export function exampleLine(x: TimedLine): ExampleLine {
  return { name: x.m.author.name, text: x.text.slice(0, MAX_TEXT).replace(/[\uD800-\uDBFF]$/, "") };
}

/**
 * Share of each outcome among some labels; nulls (left out) are skipped.
 * @param labels - One label per case, or null.
 * @param keys - Every outcome, so one never seen still gets a share of 0.
 * @returns The count and shares, or undefined when none are labelled.
 */
export function countShares<K extends string>(
  labels: ReadonlyArray<K | null>,
  keys: readonly K[],
): Shares<K> | undefined {
  const kept = labels.filter((l): l is K => l !== null);
  if (!kept.length) return undefined;
  const shares = Object.fromEntries(
    keys.map((r) => [r, kept.filter((l) => l === r).length / kept.length]),
  ) as Record<K, number>;
  return { n: kept.length, shares };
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
  return countShares(labels, INSULT_REACTIONS);
}

/**
 * How many cases the person's overall shares are worth as a prior for a subset of them (death
 * wishes among insults, one depth of follow-ups), estimated from their own data (empirical
 * Bayes). Their labelled cases are grouped by who sent them, and the method of moments for a Dirichlet-multinomial finds the weight `m`
 * at which the groups stray from the overall shares by as much as they really do: a group of n
 * has its chi-square inflated by (n + m) / (1 + m) over pure sampling noise.
 * @param groups - Labels per group (one group per insulter); groups under two say nothing of spread.
 * @param overall - Shares over every labelled insult.
 * @returns The weight: 0 when groups differ wildly, capped at the overall count when they differ
 *   no more than noise, as the prior rests on that many insults and can't count for more.
 */
export function priorWeight<K extends string>(
  groups: ReadonlyArray<readonly K[]>,
  overall: Shares<K>,
): number {
  const used = groups.filter((g) => g.length >= 2);
  const total = used.reduce((sum, g) => sum + g.length, 0);
  const seen = (Object.keys(overall.shares) as K[]).filter((r) => overall.shares[r] > 0);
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
export function blendShares<K extends string>(
  subset: Shares<K>,
  overall: Shares<K>,
  weight: number,
): Shares<K> {
  const shares = Object.fromEntries(
    (Object.keys(overall.shares) as K[]).map((r) => [
      r,
      (subset.shares[r] * subset.n + weight * overall.shares[r]) / (subset.n + weight),
    ]),
  ) as Record<K, number>;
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
 * Per label, the share of its answers that swear, as {@link replyHas} reads it.
 * @param answers - Each answer with its label; a label of null is skipped.
 * @param keys - Every label, in stored order.
 * @returns The shares rounded to three places, holding only the labels with an answer.
 */
export function swearShares<K extends string>(
  answers: ReadonlyArray<{ label: K | null; answer: string }>,
  keys: readonly K[],
): Partial<Record<K, number>> {
  const out: Partial<Record<K, number>> = {};
  for (const k of keys) {
    const own = answers.filter((a) => a.label === k);
    if (!own.length) continue;
    const share = own.filter((a) => replyHas(a.answer, "swear")).length / own.length;
    out[k] = Math.round(share * 1000) / 1000;
  }
  return out;
}

/**
 * Measured reactions over the labelled insults the person answered, with death wishes on their
 * own whenever any were labelled. One met with silence is left out, as the bot only rolls a
 * reaction when it is replying. Their shares are pulled towards those of the person's other insults by a weight
 * from {@link priorWeight}, so a handful of death wishes leans on the rest and many stand alone.
 * Slur-back counts the times they hit back at an insult holding a slur, and how many of those
 * answers held one too.
 * @param incidents - The insults.
 * @param allLabels - One label per incident, null where it was left out.
 * @returns The reactions and the kys working, or undefined when no answered one was labelled.
 */
export function measureReactions(
  incidents: readonly InsultIncident[],
  allLabels: ReadonlyArray<InsultReaction | null>,
): MeasuredReactions | undefined {
  const labels = allLabels.map((l, i) => (incidents[i]!.answer === undefined ? null : l));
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
  const swear = swearShares(
    incidents.map((inc, i) => ({ label: labels[i]!, answer: inc.answer ?? "" })),
    INSULT_REACTIONS,
  );
  return {
    reactions: { ...all, ...(kys ? { kys } : {}), ...(slurBack ? { slurBack } : {}), swear },
    ...(kysRaw ? { kysRaw } : {}),
    ...(kysPrior && kysRaw ? { kysPrior } : {}),
    ...(kysWeight !== undefined ? { kysWeight } : {}),
  };
}

/**
 * Round a count-and-shares record to three places, for the draft.
 * @param x - The record.
 * @returns The same, rounded.
 */
export function roundShares<K extends string>(x: Shares<K>): Shares<K> {
  return {
    n: x.n,
    shares: Object.fromEntries(
      (Object.keys(x.shares) as K[]).map((k) => [k, Math.round(x.shares[k] * 1000) / 1000]),
    ) as Record<K, number>,
  };
}

/**
 * Round shares to three places so the draft stays readable. The slur-back share keeps four, as
 * the bot states it as a count (share times n, rounded), which must come back exact.
 * @param r - Measured reactions.
 * @returns The same, rounded.
 */
export function roundReactions(r: InsultReactions): InsultReactions {
  const round = roundShares<InsultReaction>;
  return {
    ...round(r),
    ...(r.swear ? { swear: r.swear } : {}),
    ...(r.samples ? { samples: r.samples } : {}),
    ...(r.kys ? { kys: round(r.kys) } : {}),
    ...(r.slurBack
      ? { slurBack: { n: r.slurBack.n, share: Math.round(r.slurBack.share * 10000) / 10000 } }
      : {}),
  };
}

/**
 * Real answers of one label: up to {@link MAX_SAMPLES} distinct ones, each cut to
 * {@link MAX_TEXT}, picked with a seeded sample so a rerun keeps the same set, plus their length
 * deciles from {@link SAMPLE_DECILES_MIN} answers up.
 * @param answers - Every answer with that label, repeats included.
 * @param seed - Seeds the pick.
 * @returns The samples, or undefined with no answers.
 */
export function labelSamples(
  answers: readonly string[],
  seed: string,
): ReactionSamples | undefined {
  if (!answers.length) return undefined;
  // Dedupe on the cut text, case and spacing ignored, keeping the first spelling met
  const distinct = new Map<string, string>();
  for (const a of answers) {
    const cut = a
      .slice(0, MAX_TEXT)
      .replace(/[\uD800-\uDBFF]$/, "")
      .trim();
    const key = cut.toLowerCase().replace(/\s+/g, " ");
    if (cut && !distinct.has(key)) distinct.set(key, cut);
  }
  const entry: ReactionSamples = {
    n: answers.length,
    lines: sample([...distinct.values()], MAX_SAMPLES, seededRandom(seed)),
  };
  if (answers.length >= SAMPLE_DECILES_MIN) entry.deciles = deciles(answers.map((a) => a.length));
  return entry;
}

/**
 * Real answers for each sampled reaction ({@link SAMPLED_REACTIONS}), from {@link labelSamples}.
 * @param incidents - The insults.
 * @param labels - One label per incident, null where it was left out.
 * @param seed - Seeds the pick per reaction.
 * @returns Samples per reaction that has any answers, or undefined when none has.
 */
export function insultSamples(
  incidents: readonly InsultIncident[],
  labels: ReadonlyArray<InsultReaction | null>,
  seed: string,
): InsultReactions["samples"] {
  const out: NonNullable<InsultReactions["samples"]> = {};
  for (const r of SAMPLED_REACTIONS) {
    const answers = incidents.flatMap((inc, i) =>
      labels[i] === r && inc.answer !== undefined ? [inc.answer] : [],
    );
    const entry = labelSamples(answers, `${seed}:${r}`);
    if (entry) out[r] = entry;
  }
  return Object.keys(out).length ? out : undefined;
}
