// src/types/persona.ts
// Shape of persona configuration loaded from JSON

import type { TypingStats } from "@/utils/dceExchanges";

/** Post-processing applied to persona-mode replies, outside code, to match the clone's typing. */
export interface StyleRules {
  /** Lowercase all prose; URLs and Discord tokens are left alone. */
  lowercase?: boolean;
  /** Drop a single full stop at the end of each line ("..." is kept). */
  stripTrailingPeriod?: boolean;
  /** Turn em and en dashes into ", ". */
  stripDashes?: boolean;
  /** Drop commas (not those between digits, as in "1,000"). */
  stripCommas?: boolean;
  /** Turn curly quotes and apostrophes into straight ones. */
  straightQuotes?: boolean;
}

/** A count and the share of each outcome over it, summing to 1. */
export interface Shares<K extends string> {
  n: number;
  shares: Record<K, number>;
}

/**
 * Where the person stands on one subject, shown to the model only when the chat brings it up.
 * Anything the static persona names turns up in unrelated replies, so specifics live here.
 */
export interface TopicNote {
  /** Words or short phrases that bring the note up when one is in the chat. */
  words: string[];
  /** One line on where the person stands. */
  note: string;
}

/** What the person did when someone answered them with a Discord reply while they were around. */
export type FollowUpOutcome = "answered" | "reacted" | "left";

/** Every follow-up outcome, in stored order. */
export const FOLLOW_UP_OUTCOMES: readonly FollowUpOutcome[] = ["answered", "reacted", "left"];

/** Depth buckets: which message this is in an unbroken back-and-forth with one person. */
export type FollowUpDepth = "1" | "2" | "3-4" | "5+";

/** Every depth bucket, shallowest first. */
export const FOLLOW_UP_DEPTHS: readonly FollowUpDepth[] = ["1", "2", "3-4", "5+"];

/** Longest gap between two answers to one person that still continues the back-and-forth. */
export const FOLLOW_UP_RUN_GAP_MS = 10 * 60_000;

/** How long a message left on read is held, so the person coming back within it is answered. */
export const LEFT_WINDOW_MS = 30 * 60_000;

/**
 * The bucket for a depth: 1 when the person has not yet answered that speaker in a row, 2 after
 * one answer, and so on.
 * @param depth - Answers already given in a row, plus one.
 * @returns The bucket.
 */
export function followUpDepth(depth: number): FollowUpDepth {
  if (depth <= 1) return "1";
  if (depth === 2) return "2";
  return depth <= 4 ? "3-4" : "5+";
}

/**
 * What the person does when someone replies to them: answer, react only, or leave it. `byDepth`
 * holds each bucket's raw count with shares pulled towards the overall ones, the way the kys
 * shares are; a bucket with no cases is absent.
 */
export interface FollowUps extends Shares<FollowUpOutcome> {
  byDepth: Partial<Record<FollowUpDepth, Shares<FollowUpOutcome>>>;
}

/** A count and a share from 0 to 1 over it. */
export interface CountedShare {
  n: number;
  share: number;
}

/** How often something was used, and on how many distinct days. */
export interface MediaCount {
  uses: number;
  /** Distinct days (by the export's local date) with at least one use. */
  days: number;
}

/** One sticker, emote or reaction emoji with how often it was used. */
export interface MediaUse extends MediaCount {
  /** Sticker name, emote name without colons, or a reaction: a unicode emoji or ":name:". */
  name: string;
}

/**
 * Fewest distinct days that make something a habit rather than a burst: the square root of the
 * person's active days, and two or more. The bar grows slower than their activity, so a steady
 * weekly habit passes once it has run seven weeks (w days against at most 7w active days), while
 * one night of spamming never does.
 * @param activeDays - Days the person posted anything.
 * @returns The days needed.
 */
export function habitMinDays(activeDays: number): number {
  return Math.max(2, Math.ceil(Math.sqrt(activeDays)));
}

/**
 * Whether something passes {@link habitMinDays}; anything that fails reads as "rarely or never".
 * @param count - Uses and days used.
 * @param activeDays - Days the person posted anything.
 * @returns True when it gets a rate of its own.
 */
export function isMediaHabit(count: MediaCount, activeDays: number): boolean {
  return count.uses > 0 && count.days >= habitMinDays(activeDays);
}

/** Fewest distinct days for an item that isn't a habit to stay listed: more than one burst. */
export const OCCASIONAL_MIN_DAYS = 2;

/**
 * Whether an item is one they reach for now and then: used on {@link OCCASIONAL_MIN_DAYS} or
 * more days but short of {@link isMediaHabit}. It gets no rate, only a place in the list.
 * @param count - Uses and days used.
 * @param activeDays - Days the person posted anything.
 * @returns True for an occasional item.
 */
export function isMediaOccasional(count: MediaCount, activeDays: number): boolean {
  return count.days >= OCCASIONAL_MIN_DAYS && !isMediaHabit(count, activeDays);
}

/**
 * GIFs, stickers, reactions and emotes, measured by the builder over every reply in the export.
 * Counts rather than shares, so the bot words each as "about 1 in N replies"; one that fails
 * {@link isMediaHabit} reads as rarely or never.
 */
export interface MediaRates {
  /** Replies counted: their messages under a minute apart count as one, as in the example bank. */
  replies: number;
  /** Messages they sent, for the reactions-per-message rate. */
  messages: number;
  /** Days they posted anything, the base of {@link isMediaHabit}. */
  activeDays: number;
  /** Replies with a GIF link, a GIF attachment or a shared tweet's GIF. */
  gif: MediaCount;
  /** Replies with a sticker. */
  sticker: MediaCount;
  /** Replies with a non-GIF image attachment; recorded only, as signed CDN links expire. */
  image: MediaCount;
  /** Reactions they added to other people's messages, dated by the message reacted to. */
  reactions: MediaCount;
  /** Their stickers by replies holding each, most used first: habits and occasional ones. */
  stickers: MediaUse[];
  /** Their reactions by times added, most used first: habits and occasional ones. */
  reactionEmoji: MediaUse[];
  /** Their custom emotes in text by replies holding each, most used first: habits and occasional ones. */
  emotes: MediaUse[];
}

export interface PersonaConfig {
  cloneUserId: string;
  baseDescription: string;
  /** Display name of the cloned user, used in the prompt; the bot's name when absent. */
  name?: string;
  /** Example bank path, relative to the persona file; persona-examples.json beside it when absent. */
  examplesFile?: string;
  /** Reply post-processing; none when absent. */
  styleRules?: StyleRules;
  /** Where they stand on particular subjects, each sent only when the chat is on it. */
  topicNotes?: TopicNote[];
  /** How often they send GIFs, stickers, reactions and emotes, measured; unrated when absent. */
  mediaRates?: MediaRates;
  /**
   * Typing habits measured over every reply in the export, repeats included; the bot measures
   * its example bank instead when absent, which drops repeats and so reads long.
   */
  typingStats?: TypingStats;
  /** What they do when someone replies to them, by how deep the back-and-forth runs. */
  followUps?: FollowUps;
  /** Share of their answers sent as a Discord reply rather than a plain message. */
  replyShare?: CountedShare;
  /** How long they take to answer and between the messages of a burst. */
  pacing?: Pacing;
}

/** Nine cut points (deciles) of some measured seconds, and how many were measured. */
export interface MeasuredSeconds {
  n: number;
  deciles: number[];
}

/** One band of {@link Pacing.gaps}: messages up to `upTo` characters, or longer ones for null. */
export interface PacingBand extends MeasuredSeconds {
  upTo: number | null;
}

/** How a person paces their messages, measured from their export. */
export interface Pacing {
  /** Seconds before each message that carries on a burst, by its length, shortest band first. */
  gaps: PacingBand[];
  /** Seconds from someone else's line to their message straight after it. */
  answer: MeasuredSeconds;
}
