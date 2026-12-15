// scripts/lib/mediaRates.ts
// How often a person sends GIFs, stickers, images, custom emotes and reactions, counted over
// every reply of theirs in the exports. Pure, so the smoke test runs it on a tiny export.

import {
  habitMinDays,
  isMediaHabit,
  OCCASIONAL_MIN_DAYS,
  type MediaCount,
  type MediaRates,
  type MediaUse,
} from "@/types/persona";
import {
  CHAT_TYPES,
  cleanContent,
  DEFAULT_EXCHANGE_OPTIONS,
  RELAY_RE,
  type DceExport,
  type DceMessage,
} from "@/utils/dceExchanges";
import { gifLinkKind, isGifAttachment, linksIn } from "./gifLinks";
import { tweetGifs } from "./gifUses";

/**
 * A custom emote in Discord's raw form; group 1 is the name, group 2 the ID. The export
 * writes emotes as ":name:" and lists them in `inlineEmojis`, but a message carrying the raw
 * form still counts.
 */
const RAW_EMOTE_RE = /<a?:(\w+):(\d+)>/g;

/**
 * The custom emotes in one message, by ID.
 * @param m - The message, read with `keepMedia`.
 * @returns Name by emote ID.
 */
function messageEmotes(m: DceMessage): Map<string, string> {
  const out = new Map<string, string>();
  for (const e of m.inlineEmojis ?? []) out.set(e.id, e.name);
  for (const e of m.content.matchAll(RAW_EMOTE_RE)) out.set(e[2]!, e[1]!);
  return out;
}
/** Attachments that are pictures; GIFs among them are told apart by {@link isGifAttachment}. */
const IMAGE_FILE_RE = /\.(?:png|jpe?g|webp|gif|heic|avif|bmp)$/i;

/** Most of each list kept: their habits and the ones they reach for now and then, not every one-off. */
export interface MediaListLimits {
  stickers: number;
  reactions: number;
  emotes: number;
}

const DEFAULT_LIMITS: MediaListLimits = { stickers: 10, reactions: 10, emotes: 10 };

/** Uses and the distinct days they fell on, while counting. */
interface Tally {
  uses: number;
  days: Set<string>;
}

/**
 * The local date of a message: the export writes timestamps with the exporter's UTC offset, so
 * the first ten characters are the day as the people in the chat lived it.
 * @param m - The message.
 * @returns "YYYY-MM-DD".
 */
function dayOf(m: DceMessage): string {
  return m.timestamp.slice(0, 10);
}

/**
 * A finished tally as stored.
 * @param t - The tally.
 * @returns Uses and days used.
 */
function countOf(t: Tally): MediaCount {
  return { uses: t.uses, days: t.days.size };
}

/**
 * Count up one list, keeping names used on {@link OCCASIONAL_MIN_DAYS} or more days, so one
 * night's spam drops out. Habits ({@link isMediaHabit}) come first, then the rest by uses.
 * @param counts - Tally per name.
 * @param activeDays - Days the person posted anything.
 * @param limit - Most entries kept.
 * @returns The list, habits first, most used first within each.
 */
function topUses(
  counts: ReadonlyMap<string, Tally>,
  activeDays: number,
  limit: number,
): MediaUse[] {
  const rank = (u: MediaUse): number => (isMediaHabit(u, activeDays) ? 0 : 1);
  return [...counts]
    .map(([name, t]) => ({ name, ...countOf(t) }))
    .filter((u) => u.days >= OCCASIONAL_MIN_DAYS)
    .sort((a, b) => rank(a) - rank(b) || b.uses - a.uses)
    .slice(0, limit);
}

/**
 * Measure media habits over every reply in the exports. A GIF is a GIF link, a GIF attachment or
 * a shared tweet's GIF, as the GIF library counts them. Replies are grouped the way the example
 * bank groups them (their messages under a minute apart are one), but none is dropped for being
 * only a link or a sticker, since those are the replies counted here. A link bot's repost marked
 * `from @Name` with one of their names counts as theirs, its text only: its files are the bot's.
 * Reactions count only on other people's messages, as the bot only reacts to what it answers.
 * @param exports - Parsed exports, read with `keepAttachments` and `keepMedia`.
 * @param targetId - The person's user ID.
 * @param targetNames - Their usernames and nicknames, lower-cased, to credit relays.
 * @param limits - Most entries in each list.
 * @returns The counts, or null when they sent nothing.
 */
export function measureMediaRates(
  exports: readonly DceExport[],
  targetId: string,
  targetNames: ReadonlySet<string>,
  limits: MediaListLimits = DEFAULT_LIMITS,
): MediaRates | null {
  let replies = 0;
  let messages = 0;
  const activeDays = new Set<string>();
  const tally = (): Tally => ({ uses: 0, days: new Set<string>() });
  const totals = { gif: tally(), sticker: tally(), image: tally(), reactions: tally() };
  const stickerUses = new Map<string, Tally>();
  const reactionUses = new Map<string, Tally>();
  const emoteUses = new Map<string, Tally>();
  const bump = (t: Tally, day: string): void => {
    t.uses++;
    t.days.add(day);
  };
  const add = (counts: Map<string, Tally>, name: string, day: string): void => {
    const t = counts.get(name) ?? tally();
    bump(t, day);
    counts.set(name, t);
  };

  for (const channel of exports) {
    const lines = channel.messages
      .filter((m) => CHAT_TYPES.has(m.type))
      .map((m) => {
        const relay = m.author.isBot ? RELAY_RE.exec(cleanContent(m)) : null;
        const relayed = relay !== null && targetNames.has(relay[1]!.trim().toLowerCase());
        const own = relayed || (m.author.id === targetId && !m.author.isBot);
        return { m, own, relayed, at: Date.parse(m.timestamp) };
      })
      .sort((a, b) => a.at - b.at);

    for (const { m, own } of lines) {
      if (own) {
        activeDays.add(dayOf(m));
        continue;
      }
      // The export doesn't date a reaction, so it counts on the day of the message it's on
      for (const r of m.reactions ?? []) {
        if (!r.users.some((u) => u.id === targetId)) continue;
        bump(totals.reactions, dayOf(m));
        add(reactionUses, r.emoji.id ? `:${r.emoji.name}:` : r.emoji.name, dayOf(m));
      }
    }

    let i = 0;
    while (i < lines.length) {
      if (!lines[i]!.own) {
        i++;
        continue;
      }
      const burst = [lines[i]!];
      while (
        i + burst.length < lines.length &&
        lines[i + burst.length]!.own &&
        lines[i + burst.length]!.at - burst.at(-1)!.at < DEFAULT_EXCHANGE_OPTIONS.burstGapMs
      ) {
        burst.push(lines[i + burst.length]!);
      }
      i += burst.length;
      replies++;
      messages += burst.length;
      const day = dayOf(burst[0]!.m);

      const files = burst.flatMap(({ m, relayed }) => (relayed ? [] : (m.attachments ?? [])));
      // A shared tweet's GIF sits only in its embed, as the build-gifs library finds it too
      const gif =
        files.some(isGifAttachment) ||
        burst.some(({ m }) => {
          const links = linksIn(m.content);
          return (
            links.some((url) => gifLinkKind(url) !== null) || tweetGifs(m, links, "").length > 0
          );
        });
      if (gif) bump(totals.gif, day);
      if (files.some((a) => IMAGE_FILE_RE.test(a.fileName) && !isGifAttachment(a))) {
        bump(totals.image, day);
      }

      const stickers = new Set(
        burst.flatMap(({ m, relayed }) => (relayed ? [] : (m.stickers ?? []).map((s) => s.name))),
      );
      if (stickers.size) bump(totals.sticker, day);
      for (const name of stickers) add(stickerUses, name, day);
      const emotes = new Set(burst.flatMap(({ m }) => [...messageEmotes(m).values()]));
      for (const name of emotes) add(emoteUses, name, day);
    }
  }
  if (!replies) return null;
  const active = activeDays.size;
  return {
    replies,
    messages,
    activeDays: active,
    gif: countOf(totals.gif),
    sticker: countOf(totals.sticker),
    image: countOf(totals.image),
    reactions: countOf(totals.reactions),
    stickers: topUses(stickerUses, active, limits.stickers),
    reactionEmoji: topUses(reactionUses, active, limits.reactions),
    emotes: topUses(emoteUses, active, limits.emotes),
  };
}

/**
 * One rate as the builder logs it.
 * @param uses - Times used.
 * @param of - What it is counted over.
 * @returns "1 in N", or "none".
 */
export function oneIn(uses: number, of: number): string {
  return uses ? `1 in ${Math.round(of / uses)}` : "none";
}

/**
 * Every rate on one line per kind, for the builder's log and the report.
 * @param rates - Measured rates.
 * @returns The lines.
 */
export function mediaRatesText(rates: MediaRates): string[] {
  const list = (items: readonly MediaUse[], of: number): string =>
    items.map((u) => `${u.name} ${oneIn(u.uses, of)} (${u.days}d)`).join(", ") || "none listed";
  const total = (c: MediaCount, of: number): string =>
    `${oneIn(c.uses, of)} (${c.uses} on ${c.days}d${isMediaHabit(c, rates.activeDays) ? "" : ", not a habit"})`;
  return [
    `${rates.replies} replies, ${rates.messages} messages, ${rates.activeDays} active days (habit bar ${habitMinDays(rates.activeDays)} days)`,
    `GIF ${total(rates.gif, rates.replies)}`,
    `sticker ${total(rates.sticker, rates.replies)}: ${list(rates.stickers, rates.replies)}`,
    `image ${total(rates.image, rates.replies)}`,
    `reactions ${oneIn(rates.reactions.uses, rates.messages)} messages, ${total(rates.reactions, rates.replies)} replies: ${list(rates.reactionEmoji, rates.replies)}`,
    `emotes: ${list(rates.emotes, rates.replies)}`,
  ];
}

/** One custom emote or sticker seen in the exports, for the label builder. */
export interface MediaItem {
  id: string;
  kind: "emote" | "sticker";
  /** Name as last seen. */
  name: string;
  /** Messages and reactions it appeared in, across everyone. */
  uses: number;
  /** Sticker format from the export ("PNG", "APNG", "GIF", "Lottie"); none for an emote. */
  format?: string;
}

/**
 * Every custom emote (in text or as a reaction) and sticker anyone used in the exports.
 * @param exports - Parsed exports, read with `keepMedia`.
 * @returns The items, most used first.
 */
export function mediaItems(exports: readonly DceExport[]): MediaItem[] {
  const items = new Map<string, MediaItem>();
  const see = (id: string, kind: MediaItem["kind"], name: string, format?: string): void => {
    const item = items.get(id) ?? { id, kind, name, uses: 0, ...(format ? { format } : {}) };
    item.name = name;
    item.uses++;
    items.set(id, item);
  };
  for (const channel of exports) {
    for (const m of channel.messages) {
      for (const [id, name] of messageEmotes(m)) see(id, "emote", name);
      for (const r of m.reactions ?? []) if (r.emoji.id) see(r.emoji.id, "emote", r.emoji.name);
      for (const s of m.stickers ?? []) see(s.id, "sticker", s.name, s.format);
    }
  }
  return [...items.values()].sort((a, b) => b.uses - a.uses);
}
