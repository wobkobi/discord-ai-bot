// scripts/lib/insultLabels.ts
// Labels how a person reacted to each insult found in an export, in two model passes. The gate
// pass decides from the lines before and the insult alone whether it really is one, since a
// relaxed answer makes the line look harmless; the reaction pass then reads the answer. A third
// pass labels how they answered when chased after leaving someone on read, and a fourth what kind
// of reply they gave to an ordinary message (the move). Each pass votes three times with the
// items shuffled, keeps the majority, and caches what it decided; the gate over every candidate
// line votes once first and asks three times only about the lines it passes.

import type { AiClient } from "@/services/ai/client";
import { INSULT_TEST } from "@/services/insultCheck";
import {
  INSULT_REACTIONS,
  type InsultReaction,
  RE_PING_REACTIONS,
  type RePingReaction,
  REPLY_MOVES,
  type ReplyMove,
} from "@/types/persona";
import type { JSONSchema7 } from "ai";
import { createHash } from "crypto";
import { existsSync, readFileSync, writeFileSync } from "fs";
import type { RePingCase } from "./followUps";
import type { InsultIncident } from "./insultReactions";
import { closedObject, listOf, oneOf } from "./jsonShape";
import type { MoveItem } from "./replyMoves";
import { seededRandom, shuffled } from "./seededRandom";

/** Labels insults unless --label-model names another; the chat model's setting never applies. */
export const DEFAULT_LABEL_MODEL = "anthropic:claude-sonnet-5-5";
/**
 * Bump when the gate or re-ping prompt changes, so their cached labels from the old wording are
 * thrown away. The reaction and move passes have their own, so a change to one of those never
 * pays for the gate again.
 */
export const LABEL_PROMPT_VERSION = 2;
/** Bump when the reaction prompt or its labels change; empties only the reaction labels. */
export const REACTION_PROMPT_VERSION = 1;
/** Bump when the move prompt or its labels change; empties only the move labels. */
export const MOVE_PROMPT_VERSION = 1;
/** Items per labelling request. */
export const LABEL_BATCH = 40;
/** Votes per pass; an odd count so two of three settle it. */
const VOTES = 3;
const MAX_TOKENS = 4000;

/** How each reaction reads to the models, in labels and in the draft evidence. */
export const REACTION_WORDS: Record<InsultReaction, string> = {
  hitBack: "hit back (insulted, roasted or threatened them back)",
  brushOff: "brushed it off (flat, dismissive or deadpan)",
  laughOff: "laughed it off (laughed, played along, agreed as a joke or turned it on themselves)",
  argue:
    "argued the point (pushed back, corrected them or defended themselves, without insulting them)",
  hurt: "was hurt (offended, sulky, upset, put out)",
  concede: "backed down (apologised, agreed they were wrong, gave in)",
  ignore: "ignored it (said nothing, or carried on with something else)",
};

/**
 * The lines before an insult and the insult itself, as the gate pass reads them.
 * @param incident - The insult.
 * @returns "name: text" lines, the insult last.
 */
export function incidentLines(incident: InsultIncident): string {
  return [...incident.context, incident.insult].map((l) => `${l.name}: ${l.text}`).join("\n");
}

/**
 * One insult as the reaction pass and the drafting model read it.
 * @param incident - The insult.
 * @param name - The person's username.
 * @returns The lines, ending with their answer or that they said nothing.
 */
export function incidentText(incident: InsultIncident, name: string): string {
  const answer =
    incident.answer === undefined
      ? `(${name} said nothing in the next 5 minutes)`
      : `${name}: ${incident.answer}`;
  return `${incidentLines(incident)}\n${answer}`;
}

/**
 * Instructions for the gate pass. The same for every batch, and sent first, so the provider's
 * prompt cache serves it.
 * @param name - The person's username.
 * @returns The system prompt.
 */
export function gateSystem(name: string): string {
  return [
    `Each item is a moment from a Discord chat: a few lines, the last of which may insult ${name}. Each item starts with its id.`,
    `For each, decide from those lines alone whether the last line really insults or attacks ${name}. ${INSULT_TEST}`,
    `Reply with a JSON object: {"items": [{"id": "<id>", "insult": true or false}, ...]}, one entry for every item, each with its id.`,
  ].join("\n");
}

/**
 * Instructions for the reaction pass, the same for every batch.
 * @param name - The person's username.
 * @returns The system prompt.
 */
export function reactionSystem(name: string): string {
  return [
    `Each item is a moment from a Discord chat: a few lines, then a line that insults ${name}, then what ${name} said next. Each item starts with its id.`,
    `Label how ${name} reacted to that insult:`,
    ...INSULT_REACTIONS.map((r) => `- ${r}: ${REACTION_WORDS[r]}`),
    `A death wish ("kys") answered with a flat "yea" or "ok" is brushOff, not concede.`,
    `A GIF, sticker or picture link sent straight back is an answer, not ignore: judge it by what its link names, and when the link says nothing call it brushOff.`,
    `Reply with a JSON object: {"items": [{"id": "<id>", "label": "<label>"}, ...]}, one entry for every item, each with its id and one of: ${INSULT_REACTIONS.join(", ")}.`,
  ].join("\n");
}

/** How each re-ping reaction reads to the labelling model. */
export const RE_PING_WORDS: Record<RePingReaction, string> = {
  carryOn: "carried on as if nothing happened, with no mention of the gap",
  annoyed: "was annoyed at being chased (told them to wait, calm down or stop pinging)",
  explain: "explained or apologised for the gap (was busy, didn't see it)",
};

/**
 * Instructions for the re-ping pass, the same for every batch.
 * @param name - The person's username.
 * @returns The system prompt.
 */
export function rePingSystem(name: string): string {
  return [
    `Each item is a moment from a Discord chat: someone replied to ${name}, ${name} left it unanswered, the same person came back at ${name}, and then ${name} answered. Each item starts with its id.`,
    `Label how ${name} answered once chased:`,
    ...RE_PING_REACTIONS.map((r) => `- ${r}: ${RE_PING_WORDS[r]}`),
    `Reply with a JSON object: {"items": [{"id": "<id>", "label": "<label>"}, ...]}, one entry for every item, each with its id and one of: ${RE_PING_REACTIONS.join(", ")}.`,
  ].join("\n");
}

/**
 * One re-ping as the labelling model reads it.
 * @param c - The case.
 * @param name - The person's username.
 * @returns The lines, the silence marked, ending with their answer.
 */
export function rePingText(c: RePingCase, name: string): string {
  const silence = `(${name} said nothing to this for ${Math.max(1, Math.round(c.gapMs / 60_000))} minutes)`;
  return [
    ...c.before.map((l) => `${l.name}: ${l.text}`),
    silence,
    `${c.ping.name}: ${c.ping.text}`,
    `${name}: ${c.answer}`,
  ].join("\n");
}

/** How each move reads to the labelling model, and in the draft evidence. */
export const MOVE_WORDS: Record<ReplyMove, string> = {
  straight: 'just answered or reacted to it (a bare "lol", an emoji or "true" counts here)',
  joke: "joked (absurd, dark or silly, not at the speaker's expense)",
  tease: "teased the speaker (a jab at them)",
  opinion: "gave an opinion (a take, a complaint or a disagreement)",
  warm: "was warm (hyped, kind or backing them up)",
  dodge: "dodged (ignored the point and said their own thing)",
};

/**
 * Instructions for the move pass, the same for every batch.
 * @param name - The person's username.
 * @returns The system prompt.
 */
export function moveSystem(name: string): string {
  return [
    `Each item is a moment from a Discord chat: a few lines, the last of them said to ${name}, then what ${name} said next. Each item starts with its id.`,
    `Label the main thing ${name}'s reply does:`,
    ...REPLY_MOVES.map((m) => `- ${m}: ${MOVE_WORDS[m]}`),
    `When a reply does two things, pick the one it does most. A GIF, sticker or picture link is judged by what its link names; when the link says nothing, call it straight.`,
    `Reply with a JSON object: {"items": [{"id": "<id>", "label": "<label>"}, ...]}, one entry for every item, each with its id and one of: ${REPLY_MOVES.join(", ")}.`,
  ].join("\n");
}

/**
 * One ordinary reply as the move pass reads it.
 * @param item - The reply and the lines before it.
 * @param name - The person's username.
 * @returns "name: text" lines, their reply last.
 */
export function moveText(item: MoveItem, name: string): string {
  return [...item.context, item.said, { name, text: item.answer }]
    .map((l) => `${l.name}: ${l.text}`)
    .join("\n");
}

/** Which question a pass asks. */
export type LabelPass = "gate" | "reaction" | "rePing" | "move";

/** What each pass answers about one item, beside its id. */
const PASS_ANSWERS: Record<LabelPass, Record<string, JSONSchema7>> = {
  gate: { insult: { type: "boolean" } },
  reaction: { label: oneOf(INSULT_REACTIONS) },
  rePing: { label: oneOf(RE_PING_REACTIONS) },
  move: { label: oneOf(REPLY_MOVES) },
};

/**
 * Shape of one vote's answer, read by {@link parseVotes}.
 * @param pass - The pass.
 * @returns The schema.
 */
export function votesSchema(pass: LabelPass): JSONSchema7 {
  return closedObject({
    items: listOf(closedObject({ id: { type: "string" }, ...PASS_ANSWERS[pass] })),
  });
}

/**
 * Cache key for one item: a hash of the pass, the person and exactly the text the model is
 * shown, so any change to what it reads makes a new key.
 * @param pass - The pass.
 * @param name - The person's username, which the instructions name.
 * @param text - The item's text.
 * @returns A hex key.
 */
export function itemKey(pass: LabelPass, name: string, text: string): string {
  return createHash("sha256").update(`${pass}\n${name}\n${text}`).digest("hex").slice(0, 32);
}

/**
 * insult-labels.json: what each pass decided per item key. null marks an item whose votes had
 * no majority, so a redraft leaves it out again rather than asking anew.
 */
export interface InsultLabelCache {
  version: 1;
  /** Model that wrote the labels; another model starts a new cache. */
  model: string;
  /** {@link LABEL_PROMPT_VERSION} the gate and re-ping labels were written under. */
  promptVersion: number;
  /** {@link REACTION_PROMPT_VERSION} the reaction labels were written under; absent reads as stale. */
  reactionPromptVersion: number;
  /** {@link MOVE_PROMPT_VERSION} the move labels were written under; absent reads as stale. */
  movePromptVersion: number;
  /** Gate results: true for an insult, false for not one. */
  gate: Record<string, boolean | null>;
  /** Reaction labels of answered insults. */
  reaction: Record<string, InsultReaction | null>;
  /** How they answered when chased; a cache file without it reads as empty. */
  rePing: Record<string, RePingReaction | null>;
  /** Moves of ordinary replies; a cache file without it reads as empty. */
  move: Record<string, ReplyMove | null>;
}

/**
 * An empty cache.
 * @param model - Model the labels will come from.
 * @returns The cache.
 */
export function emptyLabelCache(model: string): InsultLabelCache {
  return {
    version: 1,
    model,
    promptVersion: LABEL_PROMPT_VERSION,
    reactionPromptVersion: REACTION_PROMPT_VERSION,
    movePromptVersion: MOVE_PROMPT_VERSION,
    gate: {},
    reaction: {},
    rePing: {},
    move: {},
  };
}

/**
 * The passes whose labels a cache's stored versions no longer match: all of them for another
 * model, else each pass whose own prompt version differs.
 * @param data - The cache's model and versions.
 * @param model - Labelling model of this run.
 * @returns The stale passes; the gate and re-ping share one version.
 */
function stalePasses(
  data: Partial<
    Pick<
      InsultLabelCache,
      "model" | "promptVersion" | "reactionPromptVersion" | "movePromptVersion"
    >
  >,
  model: string,
): LabelPass[] {
  if (data.model !== model) return ["gate", "reaction", "rePing", "move"];
  return [
    ...(data.promptVersion !== LABEL_PROMPT_VERSION ? (["gate", "rePing"] as const) : []),
    ...(data.reactionPromptVersion !== REACTION_PROMPT_VERSION ? (["reaction"] as const) : []),
    ...(data.movePromptVersion !== MOVE_PROMPT_VERSION ? (["move"] as const) : []),
  ];
}

/**
 * Read the label cache, or start an empty one when there is none or it was written by another
 * model. A pass whose prompt version differs starts empty and the others are kept. Entries with
 * an unknown value are skipped and asked again.
 * @param file - Path of the cache.
 * @param model - Labelling model of this run.
 * @returns The cache, and a line saying what was read.
 * @throws {Error} When the file exists but is not a label cache, so it is never overwritten.
 */
export function readLabelCache(
  file: string,
  model: string,
): { cache: InsultLabelCache; note: string } {
  if (!existsSync(file)) return { cache: emptyLabelCache(model), note: "no label cache yet" };
  let data: Partial<InsultLabelCache>;
  try {
    data = JSON.parse(readFileSync(file, "utf-8")) as Partial<InsultLabelCache>;
  } catch (err) {
    throw new Error(`${file} is not an insult label cache; move it aside to start a new one`, {
      cause: err,
    });
  }
  const { gate, reaction, rePing, move } = data;
  if (
    data.version !== 1 ||
    typeof gate !== "object" ||
    !gate ||
    typeof reaction !== "object" ||
    !reaction
  ) {
    throw new Error(`${file} is not an insult label cache; move it aside to start a new one`);
  }
  if (data.model !== model) {
    return {
      cache: emptyLabelCache(model),
      note: `label cache was written by ${String(data.model)}; it is ignored and rewritten`,
    };
  }
  const stale = stalePasses(data, model);
  const cache = emptyLabelCache(model);
  if (!stale.includes("gate")) {
    for (const [key, value] of Object.entries(gate)) {
      if (typeof value === "boolean" || value === null) cache.gate[key] = value;
    }
  }
  if (!stale.includes("reaction")) {
    for (const [key, value] of Object.entries(reaction)) {
      if (value === null || INSULT_REACTIONS.includes(value)) cache.reaction[key] = value;
    }
  }
  if (!stale.includes("rePing") && typeof rePing === "object" && rePing) {
    for (const [key, value] of Object.entries(rePing)) {
      if (value === null || RE_PING_REACTIONS.includes(value)) cache.rePing[key] = value;
    }
  }
  if (!stale.includes("move") && typeof move === "object" && move) {
    for (const [key, value] of Object.entries(move)) {
      if (value === null || REPLY_MOVES.includes(value)) cache.move[key] = value;
    }
  }
  const size =
    Object.keys(cache.gate).length +
    Object.keys(cache.reaction).length +
    Object.keys(cache.rePing).length +
    Object.keys(cache.move).length;
  const lost = stale.filter((pass) => Object.keys(data[pass] ?? {}).length > 0);
  const dropped = lost.length ? `; ${lost.join(", ")} labels from an older prompt dropped` : "";
  return { cache, note: `${size} cached labels${dropped}` };
}

/**
 * Save the label cache.
 * @param file - Path of the cache.
 * @param cache - The cache.
 */
export function writeLabelCache(file: string, cache: InsultLabelCache): void {
  writeFileSync(file, `${JSON.stringify(cache, null, 2)}\n`);
}

/**
 * Read one vote's answers by id. An entry with an id not asked about, or with an unusable answer,
 * is skipped; an id answered twice with different answers counts as unanswered.
 * @param text - The model's reply.
 * @param ids - The ids sent.
 * @param read - Turns one entry into a value, or undefined when unusable.
 * @returns The usable answers by id.
 */
export function parseVotes<T>(
  text: string,
  ids: ReadonlySet<string>,
  read: (entry: Record<string, unknown>) => T | undefined,
): Map<string, T> {
  // Models with no JSON mode sometimes put a sentence or a fence round the object, so a reply
  // that doesn't parse whole is read again from its first "{" to its last "}"
  const parse = (s: string): unknown => {
    try {
      return (JSON.parse(s || "null") as { items?: unknown } | null)?.items;
    } catch {
      return undefined;
    }
  };
  const list = parse(text) ?? parse(text.slice(text.indexOf("{"), text.lastIndexOf("}") + 1));
  const out = new Map<string, T>();
  if (!Array.isArray(list)) return out;
  const clashing = new Set<string>();
  for (const entry of list) {
    if (typeof entry !== "object" || entry === null) continue;
    const record = entry as Record<string, unknown>;
    const id =
      typeof record.id === "number" || typeof record.id === "string" ? String(record.id) : "";
    if (!ids.has(id)) continue;
    const value = read(record);
    if (value === undefined) continue;
    if (out.has(id) && out.get(id) !== value) clashing.add(id);
    out.set(id, value);
  }
  for (const id of clashing) out.delete(id);
  return out;
}

/**
 * The answer more than half the votes gave.
 * @param votes - One answer per vote, undefined where a vote gave none.
 * @returns The majority answer (undefined when there is none), and whether every vote gave it.
 */
export function majority<T>(votes: ReadonlyArray<T | undefined>): {
  value: T | undefined;
  unanimous: boolean;
} {
  const counts = new Map<T, number>();
  for (const v of votes) if (v !== undefined) counts.set(v, (counts.get(v) ?? 0) + 1);
  const best = [...counts].find(([, n]) => n * 2 > votes.length);
  return { value: best?.[0], unanimous: best?.[1] === votes.length };
}

/** What one pass did. */
export interface PassCounts {
  /** Distinct items the pass was asked about. */
  items: number;
  /** Of those, how many the cache answered. */
  cached: number;
  /** Model calls made. */
  calls: number;
  /** Votes that came back missing, with an unknown id or with an answer outside the choices. */
  invalidVotes: number;
  /** Items without a majority, left out. */
  noMajority: number;
  /** Of the items voted on this run, the share where every vote agreed; null when none were. */
  agreement: number | null;
}

/** What {@link gateCandidates} decided, and what each of its two passes did. */
export interface GateResult {
  /** True for an insult, false for not one, null for no majority; absent when never asked. */
  results: Map<string, boolean | null>;
  first: PassCounts;
  confirm: PassCounts;
  /** Whether a call threw after the client's own retries, leaving lines undecided. */
  failed: boolean;
}

/**
 * Ask the gate about every line that could be an insult, keyed as {@link labelInsults} keys an
 * incident with no merged insult, so its gate pass finds them cached. Nearly every candidate is
 * ordinary chat, so each new line gets one vote; only a "yes", or a vote that came back
 * unusable, is asked again with {@link VOTES} votes, and that majority is what is kept.
 * @param lines - Gate lines, as insultCandidates in insultReactions.ts gives them.
 * @param ai - Client.
 * @param options - Person, model, seed and cache.
 * @returns The decision per gate key, and the counts of both passes.
 */
export async function gateCandidates(
  lines: readonly string[],
  ai: AiClient,
  options: InsultLabelOptions,
): Promise<GateResult> {
  const { name, model, seed, cache } = options;
  if (cache) resetStaleCache(cache, model);
  const items = new Map(lines.map((text) => [itemKey("gate", name, text), text]));
  const store = cache?.gate;
  const known = new Set([...items.keys()].filter((k) => store?.[k] !== undefined));
  const base = {
    ai,
    model,
    pass: "gate" as const,
    system: gateSystem(name),
    batch: options.batch ?? LABEL_BATCH,
    read: (e: Record<string, unknown>) => (typeof e.insult === "boolean" ? e.insult : undefined),
    ...(store ? { cache: store } : {}),
  };
  const first = await runPass({ ...base, seed, votes: 1 }, items);
  const recheck = new Map(
    [...items].filter(
      ([k]) => !known.has(k) && first.results.has(k) && first.results.get(k) !== false,
    ),
  );
  for (const k of recheck.keys()) if (store) delete store[k];
  const confirm = first.failed
    ? { results: new Map<string, boolean | null>(), counts: emptyPassCounts(), failed: false }
    : await runPass({ ...base, seed: `${seed}:confirm` }, recheck);
  const results = new Map(first.results);
  for (const k of recheck.keys()) {
    const decided = confirm.results.get(k);
    if (decided === undefined) results.delete(k);
    else results.set(k, decided);
  }
  return {
    results,
    first: first.counts,
    confirm: confirm.counts,
    failed: first.failed || confirm.failed,
  };
}

/** Totals for one {@link labelInsults} run. */
export interface InsultLabelCounts {
  incidents: number;
  gate: PassCounts;
  reaction: PassCounts;
  /** Lines the gate judged not to be an insult at them. */
  notInsult: number;
  /** Insults they never answered: labelled ignore, with no model call. */
  unanswered: number;
  /** Incidents that got a reaction label. */
  labelled: number;
  /** Calls that threw after the client's own retries; any at all leaves the labels incomplete. */
  batchesFailed: number;
}

/** How one incident came out. */
export type InsultLabelStatus = "labelled" | "notInsult" | "noMajority" | "failed";

/** {@link labelInsults}' result. */
export interface InsultLabelResult {
  /** One per incident, in order: the reaction, or null when it was left out. */
  labels: Array<InsultReaction | null>;
  /** Why each incident has its label or none. */
  status: InsultLabelStatus[];
  counts: InsultLabelCounts;
}

/** Settings for {@link labelInsults}. */
export interface InsultLabelOptions {
  /** The person's username, as their lines are written. */
  name: string;
  /** Labelling model, as provider:model. */
  model: string;
  /** Seeds the order each vote shows the items in. */
  seed: string;
  /**
   * Labels to reuse; new ones are written into it. One for another model or prompt version is
   * emptied first.
   */
  cache?: InsultLabelCache;
  /** Items per request; {@link LABEL_BATCH} by default. */
  batch?: number;
}

/** One pass's settings. */
interface PassJob<T> {
  ai: AiClient;
  model: string;
  pass: LabelPass;
  system: string;
  seed: string;
  batch: number;
  read: (entry: Record<string, unknown>) => T | undefined;
  cache?: Record<string, T | null>;
  /** Votes per batch; {@link VOTES} by default. */
  votes?: number;
}

/**
 * Run one pass: cached items first, then the rest in batches, three votes per batch with the
 * items shuffled each time. Items carry short ids, assigned before the shuffle, so a skipped or
 * reordered item can't shift the rest. Stops at the first call that throws.
 * @param job - The pass.
 * @param items - Text by item key, in the order they were found.
 * @returns The decision per key (null for no majority; absent when never decided), the counts,
 *   and whether a call failed.
 */
async function runPass<T>(
  job: PassJob<T>,
  items: ReadonlyMap<string, string>,
): Promise<{ results: Map<string, T | null>; counts: PassCounts; failed: boolean }> {
  const results = new Map<string, T | null>();
  const counts: PassCounts = {
    items: items.size,
    cached: 0,
    calls: 0,
    invalidVotes: 0,
    noMajority: 0,
    agreement: null,
  };
  const pending: Array<{ key: string; text: string }> = [];
  for (const [key, text] of items) {
    const hit = job.cache?.[key];
    if (hit !== undefined) {
      results.set(key, hit);
      counts.cached++;
      if (hit === null) counts.noMajority++;
    } else {
      pending.push({ key, text });
    }
  }
  let voted = 0;
  let unanimous = 0;
  for (let start = 0; start < pending.length; start += job.batch) {
    const chunk = pending
      .slice(start, start + job.batch)
      .map((it, j) => ({ ...it, id: String(j + 1) }));
    const ids = new Set(chunk.map((it) => it.id));
    const votes = chunk.map(() => [] as Array<T | undefined>);
    for (let v = 0; v < (job.votes ?? VOTES); v++) {
      // Seeded by the batch's first item, not its position, which shifts as the cache fills
      const random = seededRandom(`${job.seed}:${job.pass}:${chunk[0]!.key}:${v}`);
      const user = shuffled(chunk, random)
        .map((it) => `id ${it.id}\n${it.text}`)
        .join("\n\n");
      let text: string;
      try {
        const res = await job.ai.complete({
          model: job.model,
          messages: [
            { role: "system", content: job.system },
            { role: "user", content: user },
          ],
          json: votesSchema(job.pass),
          effort: "low",
          maxTokens: MAX_TOKENS,
          // Every batch shares the system prompt
          cachePrefix: true,
        });
        counts.calls++;
        text = res.text;
        // A refusal comes back as text with a content-filter finish, so the text says why
        if (res.finish !== "stop") {
          const said = res.finish === "content-filter" ? `: ${res.text.slice(0, 200)}` : "";
          console.warn(
            `  ${job.pass} batch at ${start}, vote ${v + 1}: finish ${res.finish}${said}`,
          );
        }
      } catch (err) {
        counts.calls++;
        console.warn(
          `  ${job.pass} batch at ${start}, vote ${v + 1} failed: ${(err as Error).message}`,
        );
        return { results, counts, failed: true };
      }
      const got = parseVotes(text, ids, job.read);
      // Shown per vote, so a reply format the parser misses can be seen and fixed
      if (got.size < chunk.length / 2) {
        console.warn(
          `  ${job.pass} batch at ${start}: ${got.size} of ${chunk.length} answers readable; reply starts ${JSON.stringify(text.slice(0, 160))}`,
        );
      }
      chunk.forEach((it, j) => {
        const value = got.get(it.id);
        if (value === undefined) counts.invalidVotes++;
        votes[j]!.push(value);
      });
    }
    chunk.forEach((it, j) => {
      const { value, unanimous: all } = majority(votes[j]!);
      const decided = value === undefined ? null : value;
      results.set(it.key, decided);
      // A split with a vote missing (a cut-off or refused answer) is left uncached, so the
      // next run asks again; only three real votes that disagree are remembered as a split
      const allVoted = votes[j]!.every((vote) => vote !== undefined);
      if (job.cache && (decided !== null || allVoted)) job.cache[it.key] = decided;
      if (decided === null) counts.noMajority++;
      voted++;
      if (all) unanimous++;
    });
  }
  counts.agreement = voted ? unanimous / voted : null;
  return { results, counts, failed: false };
}

/**
 * Empty in place each pass of a cache whose labels are stale: every pass for another model, else
 * each pass whose prompt version differs, the others kept as they are.
 * @param cache - The cache.
 * @param model - Labelling model of this run.
 */
function resetStaleCache(cache: InsultLabelCache, model: string): void {
  const stale = stalePasses(cache, model);
  if (!stale.length) return;
  const fresh = emptyLabelCache(model);
  cache.model = model;
  for (const pass of stale) Object.assign(cache, { [pass]: fresh[pass] });
  cache.promptVersion = fresh.promptVersion;
  cache.reactionPromptVersion = fresh.reactionPromptVersion;
  cache.movePromptVersion = fresh.movePromptVersion;
}

/**
 * Label how the person reacted to each insult. The gate pass asks of every distinct line
 * whether it really insults them, without their answer; the reaction pass labels the answered
 * ones that passed, and one they never answered is ignore with no call. A cache for another
 * model or prompt version is emptied first. When a call fails, no further calls are made and
 * the incidents still open come back "failed".
 * @param incidents - The person's {@link InsultIncident} list, in order.
 * @param ai - Client.
 * @param options - Person, model, seed and cache.
 * @returns A label and status per incident, and the counts to log.
 */
export async function labelInsults(
  incidents: readonly InsultIncident[],
  ai: AiClient,
  options: InsultLabelOptions,
): Promise<InsultLabelResult> {
  const { name, model, seed, cache } = options;
  const batch = options.batch ?? LABEL_BATCH;
  if (cache) resetStaleCache(cache, model);

  // Gate: one item per distinct line, so two incidents with the same lines are asked once
  const gateKeys = incidents.map((inc) => itemKey("gate", name, incidentLines(inc)));
  const gateItems = new Map<string, string>();
  incidents.forEach((inc, i) => gateItems.set(gateKeys[i]!, incidentLines(inc)));
  const gate = await runPass(
    {
      ai,
      model,
      pass: "gate",
      system: gateSystem(name),
      seed,
      batch,
      read: (e) => (typeof e.insult === "boolean" ? e.insult : undefined),
      ...(cache ? { cache: cache.gate } : {}),
    },
    gateItems,
  );

  // Reaction: only answered insults the gate passed
  const reactionKeys = incidents.map((inc, i) =>
    gate.results.get(gateKeys[i]!) === true && inc.answer !== undefined
      ? itemKey("reaction", name, incidentText(inc, name))
      : undefined,
  );
  const reactionItems = new Map<string, string>();
  incidents.forEach((inc, i) => {
    const key = reactionKeys[i];
    if (key) reactionItems.set(key, incidentText(inc, name));
  });
  const reaction = gate.failed
    ? {
        results: new Map<string, InsultReaction | null>(),
        counts: { ...emptyPassCounts(), items: reactionItems.size },
        failed: false,
      }
    : await runPass(
        {
          ai,
          model,
          pass: "reaction",
          system: reactionSystem(name),
          seed,
          batch,
          read: (e) =>
            INSULT_REACTIONS.includes(e.label as InsultReaction)
              ? (e.label as InsultReaction)
              : undefined,
          ...(cache ? { cache: cache.reaction } : {}),
        },
        reactionItems,
      );

  const counts: InsultLabelCounts = {
    incidents: incidents.length,
    gate: gate.counts,
    reaction: reaction.counts,
    notInsult: 0,
    unanswered: 0,
    labelled: 0,
    batchesFailed: (gate.failed ? 1 : 0) + (reaction.failed ? 1 : 0),
  };
  const labels: Array<InsultReaction | null> = [];
  const status: InsultLabelStatus[] = [];
  const settle = (label: InsultReaction | null, why: InsultLabelStatus): void => {
    labels.push(label);
    status.push(why);
  };
  incidents.forEach((inc, i) => {
    const isInsult = gate.results.get(gateKeys[i]!);
    if (isInsult === undefined) return settle(null, "failed");
    if (isInsult === null) return settle(null, "noMajority");
    if (!isInsult) {
      counts.notInsult++;
      return settle(null, "notInsult");
    }
    if (inc.answer === undefined) {
      counts.unanswered++;
      counts.labelled++;
      return settle("ignore", "labelled");
    }
    const label = reaction.results.get(reactionKeys[i]!);
    if (label === undefined) return settle(null, "failed");
    if (label === null) return settle(null, "noMajority");
    counts.labelled++;
    return settle(label, "labelled");
  });
  return { labels, status, counts };
}

/** {@link labelRePings}' result. */
export interface RePingLabelResult {
  /** One per case, in order: the label, or null when it had no majority or a call failed. */
  labels: Array<RePingReaction | null>;
  counts: PassCounts;
  /** Whether a call threw after the client's own retries, leaving labels missing. */
  failed: boolean;
}

/**
 * Label how the person answered each time they were chased after leaving someone, with the
 * same voting and cache as {@link labelInsults}; the key holds the pass name, so these entries
 * never meet the insult ones.
 * @param cases - The person's {@link RePingCase} list, in order.
 * @param ai - Client.
 * @param options - Person, model, seed and cache.
 * @returns A label per case, the counts to log, and whether a call failed.
 */
export async function labelRePings(
  cases: readonly RePingCase[],
  ai: AiClient,
  options: InsultLabelOptions,
): Promise<RePingLabelResult> {
  const { name, model, seed, cache } = options;
  if (cache) resetStaleCache(cache, model);
  const keys = cases.map((c) => itemKey("rePing", name, rePingText(c, name)));
  const items = new Map<string, string>();
  cases.forEach((c, i) => items.set(keys[i]!, rePingText(c, name)));
  const pass = await runPass(
    {
      ai,
      model,
      pass: "rePing",
      system: rePingSystem(name),
      seed,
      batch: options.batch ?? LABEL_BATCH,
      read: (e) =>
        RE_PING_REACTIONS.includes(e.label as RePingReaction)
          ? (e.label as RePingReaction)
          : undefined,
      ...(cache ? { cache: cache.rePing } : {}),
    },
    items,
  );
  return {
    labels: keys.map((k) => pass.results.get(k) ?? null),
    counts: pass.counts,
    failed: pass.failed,
  };
}

/** {@link labelMoves}' result. */
export interface MoveLabelResult {
  /** One per item, in order: the move, or null when it had no majority or a call failed. */
  labels: Array<ReplyMove | null>;
  counts: PassCounts;
  /** Whether a call threw after the client's own retries, leaving labels missing. */
  failed: boolean;
}

/**
 * Label the move of each ordinary reply, with the same voting and cache as {@link labelInsults}.
 * @param items - The replies, as {@link MoveItem}s.
 * @param ai - Client.
 * @param options - Person, model, seed and cache.
 * @returns A label per item, the counts to log, and whether a call failed.
 */
export async function labelMoves(
  items: readonly MoveItem[],
  ai: AiClient,
  options: InsultLabelOptions,
): Promise<MoveLabelResult> {
  const { name, model, seed, cache } = options;
  if (cache) resetStaleCache(cache, model);
  const keys = items.map((it) => itemKey("move", name, moveText(it, name)));
  const texts = new Map<string, string>();
  items.forEach((it, i) => texts.set(keys[i]!, moveText(it, name)));
  const pass = await runPass(
    {
      ai,
      model,
      pass: "move",
      system: moveSystem(name),
      seed,
      batch: options.batch ?? LABEL_BATCH,
      read: (e) =>
        REPLY_MOVES.includes(e.label as ReplyMove) ? (e.label as ReplyMove) : undefined,
      ...(cache ? { cache: cache.move } : {}),
    },
    texts,
  );
  return {
    labels: keys.map((k) => pass.results.get(k) ?? null),
    counts: pass.counts,
    failed: pass.failed,
  };
}

/** {@link moveAgreement}'s result. */
export interface MoveAgreement {
  /** Items both runs labelled. */
  n: number;
  /** Share of those the two runs labelled differently. */
  disagree: number;
  /** Pairs of moves the runs swapped, either way round, most often first. */
  pairs: Array<{ a: ReplyMove; b: ReplyMove; count: number }>;
  /** Counts of both runs together, to price the check. */
  calls: number;
  /** Whether a call threw, leaving the comparison partial. */
  failed: boolean;
}

/**
 * Label the same replies twice under different seeds, each run with its own empty cache so
 * nothing is read from or written to the real one, and compare the two: a high disagreement
 * says the labels can't be told apart reliably and two of them should merge.
 * @param items - The replies.
 * @param ai - Client.
 * @param options - Person, model and seed; any cache given is ignored.
 * @returns The share that disagreed and the most-confused pairs.
 */
export async function moveAgreement(
  items: readonly MoveItem[],
  ai: AiClient,
  options: InsultLabelOptions,
): Promise<MoveAgreement> {
  const run = (tag: string): Promise<MoveLabelResult> =>
    labelMoves(items, ai, {
      ...options,
      seed: `${options.seed}:${tag}`,
      cache: emptyLabelCache(options.model),
    });
  const first = await run("a");
  const second = first.failed ? undefined : await run("b");
  const pairs = new Map<string, { a: ReplyMove; b: ReplyMove; count: number }>();
  let n = 0;
  let differ = 0;
  first.labels.forEach((a, i) => {
    const b = second?.labels[i];
    if (!a || !b) return;
    n++;
    if (a === b) return;
    differ++;
    const [x, y] = REPLY_MOVES.filter((m) => m === a || m === b) as [ReplyMove, ReplyMove];
    const pair = pairs.get(`${x}/${y}`) ?? { a: x, b: y, count: 0 };
    pair.count++;
    pairs.set(`${x}/${y}`, pair);
  });
  return {
    n,
    disagree: n ? differ / n : 0,
    pairs: [...pairs.values()].sort((p, q) => q.count - p.count),
    calls: first.counts.calls + (second?.counts.calls ?? 0),
    failed: first.failed || !!second?.failed,
  };
}

/**
 * Counts for a pass that never ran.
 * @returns Zeroed counts.
 */
function emptyPassCounts(): PassCounts {
  return { items: 0, cached: 0, calls: 0, invalidVotes: 0, noMajority: 0, agreement: null };
}

/**
 * One pass's counts as the builder logs them.
 * @param pass - The pass.
 * @param c - Its counts.
 * @returns A line such as "gate: 120 items, 80 cached, 6 calls, 2 invalid votes, ...".
 */
export function passCountsText(pass: LabelPass, c: PassCounts): string {
  const agreement =
    c.agreement === null ? "none voted" : `${Math.round(c.agreement * 100)}% all three agreed`;
  return `${pass}: ${c.items} items, ${c.cached} from the cache, ${c.calls} calls, ${c.invalidVotes} invalid votes, ${c.noMajority} without a majority, ${agreement}`;
}
