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
 * What the person did when insulted: insulted them back, shrugged it off flat, laughed it off or
 * played along, argued the point without insulting them, showed it hurt, apologised or agreed,
 * or ignored it (said nothing, or carried on with something else).
 */
export type InsultReaction =
  "hitBack" | "brushOff" | "laughOff" | "argue" | "hurt" | "concede" | "ignore";

/** Every reaction, in the order they are listed to the models. */
export const INSULT_REACTIONS: readonly InsultReaction[] = [
  "hitBack",
  "brushOff",
  "laughOff",
  "argue",
  "hurt",
  "concede",
  "ignore",
];

/** A count and the share of each outcome over it, summing to 1. */
export interface Shares<K extends string> {
  n: number;
  shares: Record<K, number>;
}

/** Reactions the builder keeps real answers for, to show beside the insult rule. */
export const SAMPLED_REACTIONS = ["hitBack", "brushOff", "laughOff", "argue"] as const;
export type SampledReaction = (typeof SAMPLED_REACTIONS)[number];

/** The person's real answers for one labelled kind of reply: an insult reaction or a move. */
export interface ReactionSamples {
  /** Answers labelled with this kind, before deduplication and sampling. */
  n: number;
  /** Up to 30 of them, deduplicated, each cut to 300 characters. */
  lines: string[];
  /** Nine cut points of the answers' lengths in characters; absent under 10 answers. */
  deciles?: number[];
}

/**
 * Measured insult reactions, from the builder's pass over the whole export. Only insults the
 * person answered count: the bot rolls a reaction only when it is replying, so one they met with
 * silence would come out as a reply that lets it slide.
 */
export interface InsultReactions {
  /** Answered insults counted. */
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
  /** Per reaction, the share of its answers that swear; one never seen is absent. */
  swear?: Partial<Record<InsultReaction, number>>;
  /** Real answers per reaction, for the bot to show as the way theirs go. */
  samples?: Partial<Record<SampledReaction, ReactionSamples>>;
}

/**
 * The main kind of an ordinary reply to someone: just answered or reacted, joked (not at the
 * speaker), teased the speaker, gave a take, was warm or hyped, or ignored the point and said
 * their own thing.
 */
export type ReplyMove = "straight" | "joke" | "tease" | "opinion" | "warm" | "dodge";

/** Every move, in the order they are listed to the labelling model. */
export const REPLY_MOVES: readonly ReplyMove[] = [
  "straight",
  "joke",
  "tease",
  "opinion",
  "warm",
  "dodge",
];

/** Measured moves over a sample of ordinary replies, with real replies of each. */
export interface ReplyMoves extends Shares<ReplyMove> {
  /** Per move, the share of its replies that swear; one never seen is absent. */
  swear?: Partial<Record<ReplyMove, number>>;
  samples?: Partial<Record<ReplyMove, ReactionSamples>>;
}

/**
 * Where the person stands on one subject or friend, shown to the model only when the chat brings
 * it up. Anything the static persona names turns up in unrelated replies, so specifics live here.
 */
export interface TopicNote {
  /** Words or short phrases that bring the note up when one is in the chat. */
  words?: string[];
  /** User ID of a friend whose own messages bring the note up. */
  from?: string;
  /** One line on where the person stands. */
  note: string;
}

/** How a server has the persona played: the person as measured, or their outlook pushed further. */
export type PersonaStyle = "real" | "turned-up";

/** Every persona style, the default first. */
export const PERSONA_STYLES: readonly PersonaStyle[] = ["real", "turned-up"];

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

/** How long after being left someone may come back at the person and count as chasing them. */
export const RE_PING_WINDOW_MS = 30 * 60_000;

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

/**
 * How the person answered when chased after leaving someone on read: carried on as if nothing
 * happened, was annoyed at being chased, or explained the gap.
 */
export type RePingReaction = "carryOn" | "annoyed" | "explain";

/** Every re-ping reaction, in the order they are listed to the labelling model. */
export const RE_PING_REACTIONS: readonly RePingReaction[] = ["carryOn", "annoyed", "explain"];

/** A count and a share from 0 to 1 over it. */
export interface CountedShare {
  n: number;
  share: number;
}

/** Length spread of the person's answers to a message holding a picture. */
export interface PictureReplies {
  /** Answers counted. */
  n: number;
  /** Nine cut points of the answers' lengths in characters. */
  deciles: number[];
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
  /**
   * Attitudes pushed past the real person, sent only where a server's style is turned up; with
   * none, both styles are the real person.
   */
  caricature?: string;
  /** Where they stand on particular subjects and friends, each sent only when the chat is on it. */
  topicNotes?: TopicNote[];
  /** How they react to an insult, measured; the bot rolls a reaction at these rates. */
  insultReactions?: InsultReactions;
  /** What kind of reply they give to an ordinary message, measured; no move is rolled when absent. */
  moves?: ReplyMoves;
  /** How often they send GIFs, stickers, reactions and emotes, measured; unrated when absent. */
  mediaRates?: MediaRates;
  /** How often they call someone by name, measured; unchecked when absent. */
  nameAddress?: NameAddress;
  /**
   * Typing habits measured over every reply in the export, repeats included; the bot measures
   * its example bank instead when absent, which drops repeats and so reads long.
   */
  typingStats?: TypingStats;
  /** What they do when someone replies to them, by how deep the back-and-forth runs. */
  followUps?: FollowUps;
  /** How they answer when chased after leaving someone; absent under 5 cases. */
  rePing?: Shares<RePingReaction>;
  /** Share of their answers sent as a Discord reply rather than a plain message. */
  replyShare?: CountedShare;
  /** How long their answer runs when the message answered holds a picture. */
  pictureReplies?: PictureReplies;
}

/** Share of the person's replies that address someone by name ("john you...", "...john"). */
export interface NameAddress {
  /** Replies counted: those with someone else's line just before them, someone to name. */
  replies: number;
  /** Share of them that address someone by name. */
  share: number;
}
