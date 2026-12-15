// src/services/conversationState.ts
// Left on read, in persona mode. Per channel and person, in memory: how many times in a row the
// bot has answered them and whether it left their last message unanswered. From that and the
// person's measured follow-ups, rollFollowUp decides whether a reply ping or a DM is answered in
// words or left with nothing at all. A typed @ is always answered.

import type { ChatMessage } from "@/types/chat";
import {
  FOLLOW_UP_RUN_GAP_MS,
  followUpDepth,
  type FollowUpDepth,
  type FollowUpOutcome,
  type FollowUps,
  RE_PING_REACTIONS,
  RE_PING_WINDOW_MS,
  type RePingReaction,
  type Shares,
} from "@/types/persona";

/**
 * What the bot does with a message aimed at it. A reaction never stands in for words here, so
 * the builder's measured "reacted" share counts as answered.
 */
export type FollowUpAction = Exclude<FollowUpOutcome, "reacted">;

/** How a message reached the bot: a typed @, a Discord reply to the bot with no typed @, or a DM. */
export type PingKind = "typed" | "replyPing" | "dm";

/** What {@link pingKind} reads from a message. */
export interface PingShape {
  /** Raw message text, mention tags included. */
  content: string;
  /** Whether it was sent in a server rather than a DM. */
  inGuild: boolean;
  /** User ID of the author of the message it replies to, if it is a Discord reply. */
  repliedUserId?: string | null;
}

/**
 * Tell how a message that pinged the bot reached it. Discord puts a reply ping in the same
 * mentions as a typed @, so only the text tells them apart: a typed @ is the bot's `<@id>` or
 * `<@!id>` tag in the content. A ping that is neither is taken as typed, so it is always answered.
 * @param message - The message's text, where it was sent, and whom it replies to.
 * @param botId - The bot's user ID.
 * @returns The kind.
 */
export function pingKind(message: PingShape, botId: string): PingKind {
  if (!message.inGuild) return "dm";
  if (message.content.includes(`<@${botId}>`) || message.content.includes(`<@!${botId}>`)) {
    return "typed";
  }
  return message.repliedUserId === botId ? "replyPing" : "typed";
}

/** One person's back-and-forth with the bot in one channel. */
interface Entry {
  /** Times in a row the bot has answered them. */
  run: number;
  lastAnsweredAt: number;
  /** Their last message, when the bot left it unanswered. */
  left?: { at: number; messageId: string };
  touchedAt: number;
}

/**
 * An entry untouched this long is dropped: the run has long expired, and someone coming back
 * after it is not chasing a message left on read.
 */
const STALE_MS = Math.max(FOLLOW_UP_RUN_GAP_MS, RE_PING_WINDOW_MS);

/**
 * Least time between a left message and the next for the next to read as a chase. Quicker, it
 * is a double-text, which the builder merges into the left message instead of measuring.
 */
export const RE_PING_MIN_GAP_MS = 30_000;

/** Most entries kept; past it the least recently touched go first. */
const MAX_ENTRIES = 5000;

/** Entries by channel and person, least recently touched first. */
const entries = new Map<string, Entry>();

/**
 * Key for one person in one channel.
 * @param channelId - The channel.
 * @param userId - The person.
 * @returns The key.
 */
function keyOf(channelId: string, userId: string): string {
  return `${channelId}:${userId}`;
}

/**
 * Drop stale entries from the oldest end, then the oldest past {@link MAX_ENTRIES}.
 * @param now - Current time in ms.
 */
function prune(now: number): void {
  for (const [key, entry] of entries) {
    if (now - entry.touchedAt <= STALE_MS && entries.size <= MAX_ENTRIES) break;
    entries.delete(key);
  }
}

/** Where a person stands with the bot in a channel, as {@link followUpState} reads it. */
export interface FollowUpState {
  /** Times in a row the bot has answered them; 0 once a gap over the run gap has passed. */
  run: number;
  /** The message of theirs the bot left unanswered last, if their last one was. */
  left: { at: number; messageId: string } | null;
}

/**
 * Where a person stands with the bot in a channel.
 * @param channelId - The channel.
 * @param userId - The person.
 * @param now - Current time in ms.
 * @returns The run and any message left.
 */
export function followUpState(channelId: string, userId: string, now = Date.now()): FollowUpState {
  const entry = entries.get(keyOf(channelId, userId));
  if (!entry || now - entry.touchedAt > STALE_MS) return { run: 0, left: null };
  return {
    run: now - entry.lastAnsweredAt < FOLLOW_UP_RUN_GAP_MS ? entry.run : 0,
    left: entry.left ?? null,
  };
}

/**
 * Record what the bot did with a person's message. An answer extends the run; leaving it ends
 * the run, as the builder counts it.
 * @param channelId - The channel.
 * @param userId - The person.
 * @param outcome - What the bot did.
 * @param messageId - Their message.
 * @param now - Current time in ms.
 */
export function noteFollowUp(
  channelId: string,
  userId: string,
  outcome: FollowUpAction,
  messageId: string,
  now = Date.now(),
): void {
  const key = keyOf(channelId, userId);
  const { run } = followUpState(channelId, userId, now);
  const entry: Entry =
    outcome === "answered"
      ? { run: run + 1, lastAnsweredAt: now, touchedAt: now }
      : { run: 0, lastAnsweredAt: 0, touchedAt: now, left: { at: now, messageId } };
  // Deleted first so the entry moves to the newest end
  entries.delete(key);
  entries.set(key, entry);
  prune(now);
}

/**
 * Record what came of a message the follow-up roll answered, once it is known: answered only
 * when a reply went out. A reply ping or DM that got nothing (a cooldown notice, a failure or an
 * empty reply) is recorded as left, so their next message is always answered; a typed @ is never
 * left on purpose, so one that got nothing leaves the record as it was. A left decision was
 * recorded when it was made, so it is skipped here.
 * @param message - Where the message was, who sent it, its ID and when it was sent.
 * @param message.channelId - The channel.
 * @param message.userId - The person.
 * @param message.id - Their message.
 * @param message.at - When it was sent, in ms.
 * @param decision - What the roll decided and how the message reached the bot.
 * @param decision.outcome - Answered or left.
 * @param decision.kind - A typed @, a reply ping or a DM.
 * @param sent - Whether the bot's reply went out.
 * @param now - Current time in ms.
 */
export function settleFollowUp(
  message: { channelId: string; userId: string; id: string; at: number },
  decision: { outcome: FollowUpAction; kind: PingKind },
  sent: boolean,
  now = Date.now(),
): void {
  if (decision.outcome === "left") return;
  if (sent) noteFollowUp(message.channelId, message.userId, "answered", message.id, now);
  else if (decision.kind !== "typed") {
    noteFollowUp(message.channelId, message.userId, "left", message.id, message.at);
  }
}

/**
 * Drop the mark that the bot left a person's last message, once it has spoken to them since.
 * @param channelId - The channel.
 * @param userId - The person.
 */
export function clearLeft(channelId: string, userId: string): void {
  delete entries.get(keyOf(channelId, userId))?.left;
}

/** Forget every back-and-forth, as a restart does; for the smoke test. */
export function resetConversationState(): void {
  entries.clear();
}

/**
 * Draw one key at its share. Shares that fall short of 1 leave the rest to the last key.
 * @param shares - Share of each key.
 * @param keys - The keys, in a fixed order so a seeded draw repeats.
 * @param rng - Random source in [0, 1).
 * @returns The key drawn.
 */
function drawShare<K extends string>(
  shares: Record<K, number>,
  keys: readonly K[],
  rng: () => number,
): K {
  let roll = rng();
  for (const key of keys) {
    roll -= shares[key];
    if (roll < 0) return key;
  }
  return keys.at(-1)!;
}

/** What {@link rollFollowUp} draws from. */
export interface FollowUpInput {
  kind: PingKind;
  /** The person's measured follow-ups; none answers everything. */
  followUps?: FollowUps;
  /** How they answer a chase; none carries on. */
  rePing?: Shares<RePingReaction>;
  /** Times in a row the bot has already answered this person. */
  run: number;
  /** Whether the bot left this person's last message unanswered. */
  left: boolean;
  /** Time from the left message to this one; none counts as long enough to be a chase. */
  sinceLeftMs?: number;
}

/** What the bot does with one message. */
export interface FollowUpDecision {
  outcome: FollowUpAction;
  /** The depth bucket the message falls in. */
  depth: FollowUpDepth;
  /** How to answer, when the message chases one the bot left. */
  rePing?: RePingReaction;
}

/**
 * Decide whether the bot answers a message or leaves it, at the person's measured rates. A reply
 * ping or a DM is left at the "left" share for its depth (the overall one when that bucket has
 * none); a typed @ is always answered. A message straight after a left one is always answered,
 * so nobody is left twice running, with a re-ping drawn from their shares once it comes
 * {@link RE_PING_MIN_GAP_MS} or more after the left one.
 * @param input - The message kind, the measured rates and where the person stands.
 * @param rng - Random source in [0, 1), swappable for tests.
 * @returns The outcome, its depth and any re-ping.
 */
export function rollFollowUp(
  input: FollowUpInput,
  rng: () => number = Math.random,
): FollowUpDecision {
  const depth = followUpDepth(input.run + 1);
  if (!input.followUps) return { outcome: "answered", depth };
  if (input.left) {
    if ((input.sinceLeftMs ?? Infinity) < RE_PING_MIN_GAP_MS) return { outcome: "answered", depth };
    const rePing = input.rePing
      ? drawShare(input.rePing.shares, RE_PING_REACTIONS, rng)
      : "carryOn";
    return { outcome: "answered", depth, rePing };
  }
  if (input.kind === "typed") return { outcome: "answered", depth };
  const shares = input.followUps.byDepth[depth]?.shares ?? input.followUps.shares;
  return { outcome: rng() < shares.left ? "left" : "answered", depth };
}

/**
 * Point a message that chases a left one at it, so the reply chain runs through what the bot
 * missed. Only when both reply to the same message: a reply straight to the left one already
 * chains through it, and a message with no reply starts a thread that reads the channel.
 * @param thread - The thread's turns by message ID.
 * @param turn - The new message's turn, changed in place.
 * @param leftId - ID of the message the bot left, if any.
 */
export function chainThroughLeft(
  thread: ReadonlyMap<string, ChatMessage>,
  turn: ChatMessage,
  leftId: string | undefined,
): void {
  if (!leftId || leftId === turn.id) return;
  const left = thread.get(leftId);
  if (left?.role === "user" && left.replyToId === turn.replyToId) turn.replyToId = leftId;
}
