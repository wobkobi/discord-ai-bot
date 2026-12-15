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

/**
 * What the person did when insulted: insulted them back, shrugged it off, showed it hurt,
 * apologised or agreed, or said nothing.
 */
export type InsultReaction = "hitBack" | "brushOff" | "hurt" | "concede" | "ignore";

/** Every reaction, in the order they are listed to the models. */
export const INSULT_REACTIONS: readonly InsultReaction[] = [
  "hitBack",
  "brushOff",
  "hurt",
  "concede",
  "ignore",
];

/** Measured insult reactions, from the builder's pass over the whole export. */
export interface InsultReactions {
  /** Insults counted. */
  n: number;
  /** Share of each reaction, summing to 1. */
  shares: Record<InsultReaction, number>;
  /**
   * The same for death wishes ("kys") alone: `n` is the raw count, and the shares are pulled
   * towards the overall ones by as much as the person's own data says a subset strays.
   */
  kys?: { n: number; shares: Record<InsultReaction, number> };
  /**
   * Of the times they hit back at an insult holding a slur, the share whose answer held a slur
   * too; `share * n` rounds to the count.
   */
  slurBack?: { n: number; share: number };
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
  /** Display name of the cloned user, used in style samples; the bot's name when absent. */
  name?: string;
  /** Example bank path, relative to the persona file; persona-examples.json beside it when absent. */
  examplesFile?: string;
  /** Reply post-processing; none when absent. */
  styleRules?: StyleRules;
  /** Free text naming what to exaggerate on top of the real voice; a faithful clone when absent. */
  caricature?: string;
  /** How they react to an insult, measured; the bot rolls a reaction at these rates. */
  insultReactions?: InsultReactions;
  /** How often they send GIFs, stickers, reactions and emotes, measured; unrated when absent. */
  mediaRates?: MediaRates;
  /** How often they call someone by name, measured; unchecked when absent. */
  nameAddress?: NameAddress;
  /**
   * Typing habits measured over every reply in the export, repeats included; the bot measures
   * its example bank instead when absent, which drops repeats and so reads long.
   */
  typingStats?: TypingStats;
}

/** Share of the person's replies that address someone by name ("john you...", "...john"). */
export interface NameAddress {
  /** Replies counted: those with someone else's line just before them, someone to name. */
  replies: number;
  /** Share of them that address someone by name. */
  share: number;
}
