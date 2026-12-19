// src/services/promptFormat.ts
// Pure text helpers for prompt assembly: long-term memory rendering (current and legacy
// entry formats), channel history lines, mention resolution, truncation and the current-time
// line. Nothing here touches Discord or a model API, so the smoke test exercises it directly.

import { GeneralMemoryEntry } from "@/types/memory";
import type { StyleRules } from "@/types/persona";
import { INLINE_SENTENCE_BREAK_RE, type TypingStats } from "@/utils/dceExchanges";
import { mapOutsideCode } from "@/utils/discordHelpers";
import { DateTime } from "luxon";

/** Longest user message kept in long-term memory, in characters. */
export const MEMORY_USER_MAX_CHARS = 500;

/** Longest bot reply kept in long-term memory, in characters. */
export const MEMORY_REPLY_MAX_CHARS = 300;

/** Longest channel history line, in characters of message text. */
const CHANNEL_LINE_MAX_CHARS = 200;

/** Total channel history budget: characters, then lines, whichever runs out first. */
const CHANNEL_HISTORY_MAX_CHARS = 1500;
const CHANNEL_HISTORY_MAX_LINES = 15;

/** Discord epoch (2015-01-01T00:00:00Z) in ms; snowflake timestamps count from here. */
const DISCORD_EPOCH = 1420070400000n;

/**
 * Matches a fenced code block. An unclosed fence runs to the end of the text, which is how
 * Discord renders a reply cut off mid-block.
 */
const FENCED_BLOCK_RE = /```([\s\S]*?)(?:```|$)/g;

/** Matches a custom emote tag, static or animated; group 1 is the name. */
const EMOTE_TAG_RE = /<a?:(\w+):\d+>/g;

/**
 * Matches any Tenor, Giphy or Klipy link: page links and media CDN hosts alike
 * (media.tenor.com, media1.giphy.com, i.giphy.com, static.klipy.com). The URL stops at
 * whitespace or at a closing bracket so markdown such as `[x](url)` keeps its bracket.
 */
const GIF_URL_RE = /https?:\/\/(?:[\w-]+\.)*(?:tenor|giphy|klipy)\.com(?:\/[^\s<>)\]]*)?/gi;

/** User and role mention tags; whatever was resolvable has been resolved upstream. */
const MENTION_TAG_RE = /<@[!&]?\d+>/g;

/** Display names for the mention IDs a message carries. */
export interface MentionNames {
  /** User ID to display name. */
  users: ReadonlyMap<string, string>;
  /** Role ID to role name. */
  roles: ReadonlyMap<string, string>;
  /** Channel ID to channel name. */
  channels: ReadonlyMap<string, string>;
}

/** Options for {@link renderMemory}. */
export interface MemoryRenderOptions {
  /** Display name of the user the memory belongs to; labels every user line. */
  userName: string;
  /** Scope of the current reply: a guild ID, "dm" or "ask". */
  scope: string;
  /** IDs of every message in the current thread; entries for these are already in the prompt. */
  threadMessageIds: Iterable<string>;
  /**
   * IDs of messages shown elsewhere in the prompt (channel history); entries for these are
   * skipped too. Kept apart from the thread IDs, whose oldest time also hides legacy entries.
   */
  shownMessageIds?: Iterable<string>;
  /** Most lines to render, newest kept. */
  maxEntries?: number;
  /** IANA zone for the timestamps; defaults to the process zone (TZ). */
  zone?: string;
}

/**
 * A channel history message as the reply sees it: who sent it and its text, so memory and
 * examples can skip what history already shows, and retrieval can read the lead-up.
 */
export interface HistoryMessage {
  id: string;
  authorId: string;
  /** "You" for the bot, otherwise the author's username label. */
  speaker: string;
  /** Text with mentions resolved, before flattening. */
  content: string;
  /** The formatted history line. */
  line: string;
  /** ID of the message this one replies to with Discord's reply button, if any. */
  replyToId?: string;
}

/** One message in the channel history, as {@link formatChannelHistoryLine} takes it. */
export interface ChannelHistoryMessage {
  /** When the message was sent, in ms since the epoch. */
  timestamp: number;
  /** "You" for the bot's own messages, otherwise the author's display name. */
  speaker: string;
  /** Message text with mentions already resolved. */
  content: string;
  /** True when the message carries attachments or stickers. */
  hasAttachment: boolean;
  /** Current time in ms, used to decide whether the date is needed. */
  now: number;
  /** IANA zone for the time; defaults to the process zone (TZ). */
  zone?: string;
}

/**
 * Read the creation time out of a Discord snowflake ID.
 * @param id - Message ID.
 * @returns Creation time in ms since the epoch, or undefined when `id` is not a snowflake.
 */
export function snowflakeTime(id: string): number | undefined {
  if (!/^\d{15,20}$/.test(id)) return undefined;
  return Number((BigInt(id) >> 22n) + DISCORD_EPOCH);
}

/**
 * Cut text to a length, ending in an ellipsis when anything was removed. Counts code points
 * so an emoji is never split into a lone surrogate, which the API rejects as invalid UTF-8.
 * @param text - Text to shorten.
 * @param max - Longest result, ellipsis included.
 * @returns The text unchanged when it fits, otherwise its start plus "…".
 */
export function truncateForMemory(text: string, max: number): string {
  const chars = Array.from(text);
  if (chars.length <= max) return text;
  return `${chars
    .slice(0, Math.max(0, max - 1))
    .join("")
    .trimEnd()}…`;
}

/**
 * A message's lines in a form for spotting the same text in two blocks: flattened as memory
 * and history are, then split back into lines, with spacing and case evened out.
 * @param text - Raw message text, or a burst of messages joined with newlines.
 * @returns The comparable lines; empty for text with nothing left after flattening.
 */
export function comparableLines(text: string): string[] {
  return flattenForMemory(text)
    .split(" / ")
    .map((line) => line.replace(/\s+/g, " ").trim().toLowerCase())
    .filter(Boolean);
}

/**
 * Replace every Tenor, Giphy and Klipy link with "[GIF]". The model only needs to know a GIF
 * was there; a raw CDN URL in its context invites it to write links of its own.
 * @param text - Text that may contain GIF links.
 * @returns The text with each GIF link replaced.
 */
export function replaceGifUrls(text: string): string {
  return text.replace(GIF_URL_RE, "[GIF]");
}

/**
 * Whether text holds a Tenor, Giphy or Klipy link: how a sent reply shows it carried a GIF.
 * @param text - Text that may contain GIF links.
 * @returns True when it holds one.
 */
export function hasGifLink(text: string): boolean {
  // search, not test: the pattern is global, and test would carry lastIndex between calls
  return text.search(GIF_URL_RE) >= 0;
}
/**
 * Remove a pseudo-XML tag, opening or closing, so quoted text cannot end the block it is
 * quoted in and smuggle the rest out as instructions.
 * @param text - Text to clean.
 * @param tag - Tag name, such as "memory".
 * @returns The text with every `<tag>` and `</tag>` removed, in any case or spacing.
 */
export function stripTag(text: string, tag: string): string {
  return text.replace(new RegExp(`<\\s*/?\\s*${tag}\\s*>`, "gi"), "");
}

/**
 * Make text other people wrote safe to name inline in a prompt: brackets go, so it can't form
 * a tag the prompt or the reply path acts on ("[GIF: ...]", "</persona>"), line breaks flatten,
 * and it is cut to a length.
 * @param text - A label, caption or name.
 * @param max - Longest result, in characters.
 * @returns The cleaned text; "" when nothing is left.
 */
export function inlineLabel(text: string, max: number): string {
  const flat = text
    .replace(/[[\]<>]/g, "")
    .replace(/\s+/g, " ")
    .trim();
  if (flat.length <= max) return flat;
  // A cut through an emoji leaves half a surrogate pair, which some providers reject outright
  const cut = flat.slice(0, max - 1).replace(/[\uD800-\uDBFF]$/, "");
  return `${cut.trimEnd()}…`;
}

/**
 * Collapse message text to a single line for memory or channel history. Fenced code becomes
 * "[code block, N lines]", emote tags become ":name:", GIF links become "[GIF]", unresolved
 * mention tags are dropped, and line breaks become " / ".
 *
 * Code goes first so the later passes never rewrite anything inside it. The first line of a
 * fence is a language tag only when it is a single word, so "js" is not counted as a line.
 * @param text - Raw message text.
 * @returns One line of text, possibly empty.
 */
export function flattenForMemory(text: string): string {
  return text
    .replace(FENCED_BLOCK_RE, (_match, inner: string) => {
      const body = inner.replace(/^[\w+#.-]*\r?\n/, "").trim();
      const lines = body ? body.split(/\r?\n/).length : 0;
      return `\n[code block, ${lines} line${lines === 1 ? "" : "s"}]\n`;
    })
    .replace(EMOTE_TAG_RE, ":$1:")
    .replace(GIF_URL_RE, "[GIF]")
    .replace(MENTION_TAG_RE, "")
    .split(/\r?\n/)
    .map((line) => line.replace(/[ \t]+/g, " ").trim())
    .filter(Boolean)
    .join(" / ");
}

/**
 * Tidy a thread turn for the prompt: emote tags become ":name:" so the model sees the
 * shortcode form it is asked to write, and any mention tag still raw at this point (one the
 * message could not resolve, or one from a thread saved before resolution) is dropped.
 * @param text - Turn text.
 * @returns The cleaned text.
 */
export function sanitiseInput(text: string): string {
  return text.replace(MENTION_TAG_RE, "").replace(EMOTE_TAG_RE, ":$1:").trim();
}

/**
 * Replace mention tags with readable names: `<@id>` becomes "@Name", `<@&id>` "@role" and
 * `<#id>` "#channel". User and role mentions that cannot be resolved are dropped, since a
 * bare ID means nothing to the model; an unknown channel tag is left for the reader.
 * @param text - Message text with Discord mention tags.
 * @param names - Names the message's mention collections supply.
 * @returns The text with mentions resolved.
 */
export function resolveMentions(text: string, names: MentionNames): string {
  return text
    .replace(/<@!?(\d+)>/g, (_m, id: string) => {
      const name = names.users.get(id);
      return name ? `@${name}` : "";
    })
    .replace(/<@&(\d+)>/g, (_m, id: string) => {
      const name = names.roles.get(id);
      return name ? `@${name}` : "";
    })
    .replace(/<#(\d+)>/g, (match, id: string) => {
      const name = names.channels.get(id);
      return name ? `#${name}` : match;
    });
}

/**
 * A person's name as a speaker label. "You" marks the bot's own lines in memory and channel
 * history, so someone whose display name is "You" would pass as the bot; they get
 * "You (user)" instead.
 * @param name - Display name.
 * @returns The label to show the model.
 */
export function userLabel(name: string): string {
  return /^\s*you\s*$/i.test(name) ? "You (user)" : name;
}

/** Shortest name prefix that may stand for a whole name; "@is" or "@a" alone are too vague. */
const MIN_MENTION_PREFIX = 3;

/**
 * Turn "@Name" in a reply back into a real `<@id>` mention, the reverse of {@link resolveMentions}.
 * A name also matches by its leading words, since the model drops decorations; forms under
 * {@link MIN_MENTION_PREFIX} characters are ignored. A whole name beats a longer one it starts
 * ("@Sam" is Sam, not Sam Lee); forms fitting two people stay plain text. Longest first,
 * case-insensitive, word boundaries, never links "@everyone" or "@here".
 * @param text - Reply text, without code (callers skip code spans).
 * @param people - Names each user ID can go by: display name, username and so on.
 * @param linked - IDs already linked in this reply, each person at most once so a user cannot make
 *   the bot ping repeatedly; pass the same set across pieces of one reply. Updated in place.
 * @returns The text with recognised names linked.
 */
export function linkMentions(
  text: string,
  people: ReadonlyMap<string, Iterable<string>>,
  linked: Set<string> = new Set(),
): string {
  const whole = new Map<string, Set<string>>();
  const shortened = new Map<string, Set<string>>();
  const claim = (map: Map<string, Set<string>>, key: string, id: string): void => {
    map.set(key, (map.get(key) ?? new Set()).add(id));
  };
  for (const [id, names] of people) {
    for (const name of names) {
      const words = name.trim().split(/\s+/).filter(Boolean);
      for (let count = words.length; count >= 1; count--) {
        const form = words.slice(0, count).join(" ");
        if (count < words.length && [...form].length < MIN_MENTION_PREFIX) break;
        claim(count === words.length ? whole : shortened, form.toLowerCase(), id);
      }
    }
  }
  const owners = new Map<string, string>();
  for (const key of new Set([...whole.keys(), ...shortened.keys()])) {
    const ids = whole.get(key) ?? shortened.get(key)!;
    const [only] = ids;
    if (ids.size === 1 && only && key !== "everyone" && key !== "here") owners.set(key, only);
  }
  const forms = [...owners.keys()];
  if (!forms.length) return text;
  forms.sort((a, b) => b.length - a.length);
  const escaped = forms.map((f) => f.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  const re = new RegExp(
    `(?<=^|[\\s(*_~>"'])@(${escaped.join("|")})(?=$|[\\s.,!?;:)\\]'"*_~])`,
    "giu",
  );
  return text.replace(re, (match, form: string) => {
    const id = owners.get(form.toLowerCase());
    if (!id || linked.has(id)) return match;
    linked.add(id);
    return `<@${id}>`;
  });
}

/**
 * Bring a stored memory entry to the current shape. Legacy entries hold only `{timestamp, content}`
 * with the speaker as a prefix: "Name said: ..." (user), "Replied: ..." (bot), "🔖 ..." (thread
 * summary). Summaries and failure notices are dropped. The name before " said: " is capped and
 * cannot contain a colon or newline, so a later "said:" in a message is not split. Unrecognised
 * content keeps no role.
 * @param entry - Entry as loaded from disk.
 * @returns The entry with role and name filled in, or null for a legacy summary or error notice.
 */
export function parseLegacyEntry(entry: GeneralMemoryEntry): GeneralMemoryEntry | null {
  if (entry.role) return entry;
  const { content } = entry;
  if (content.startsWith("🔖")) return null;
  if (content.startsWith("Replied:")) {
    const reply = content.replace(/^Replied: ?/, "");
    // Legacy saves stored OpenAI failure notices as replies; every one starts with the
    // warning sign, and as memory they only teach the model to repeat the error
    if (reply.startsWith("⚠️")) return null;
    return { ...entry, role: "assistant", content: reply };
  }
  const said = /^([^\n:]{1,64}?) said: ([\s\S]*)$/.exec(content);
  if (said?.[1] && said[2] !== undefined) {
    return { ...entry, role: "user", name: said[1], content: said[2] };
  }
  return entry;
}

/**
 * Rewrite legacy memory entries in the structured format, for saving back to disk. "Name
 * said: " and "Replied: " prefixes become `role` and `name`, summary lines are dropped, and
 * converted text gets the same GIF-link replacement and length caps as new entries. Entries
 * with no recognisable prefix and entries already structured are kept unchanged. Scope
 * cannot be recovered, so converted entries still show in every scope.
 * @param entries - Memory entries as loaded from disk, oldest first.
 * @returns The migrated entries, or null when nothing needed changing.
 */
export function migrateMemoryEntries(
  entries: readonly GeneralMemoryEntry[],
): GeneralMemoryEntry[] | null {
  let changed = false;
  const out: GeneralMemoryEntry[] = [];
  for (const raw of entries) {
    if (raw.role) {
      out.push(raw);
      continue;
    }
    const parsed = parseLegacyEntry(raw);
    if (!parsed) {
      changed = true;
      continue;
    }
    if (!parsed.role) {
      out.push(raw);
      continue;
    }
    const max = parsed.role === "assistant" ? MEMORY_REPLY_MAX_CHARS : MEMORY_USER_MAX_CHARS;
    out.push({ ...parsed, content: truncateForMemory(replaceGifUrls(parsed.content), max) });
    changed = true;
  }
  return changed ? out : null;
}

/**
 * Render long-term memory as one quoted block for a user message. Legacy summaries are dropped,
 * entries from another scope are hidden (legacy entries with no scope show everywhere), and entries
 * already in the current thread or channel history are skipped. Current entries match by message
 * ID; legacy ones carry none, so anything saved at or after the thread's oldest message is assumed
 * to belong to it (the save timestamp follows the message it records).
 * @param entries - Memory entries, oldest first.
 * @param options - Speaker name, scope, current thread IDs, cap and zone.
 * @returns The `<memory>` block, or null when no lines survive.
 */
export function renderMemory(
  entries: readonly GeneralMemoryEntry[],
  options: MemoryRenderOptions,
): string | null {
  const threadIds = new Set(options.threadMessageIds);
  const shownIds = new Set(options.shownMessageIds ?? []);
  let oldestThreadTime: number | undefined;
  for (const id of threadIds) {
    const time = snowflakeTime(id);
    if (time !== undefined && (oldestThreadTime === undefined || time < oldestThreadTime)) {
      oldestThreadTime = time;
    }
  }
  const zone = options.zone ? { zone: options.zone } : {};

  const lines: string[] = [];
  for (const raw of entries) {
    const entry = parseLegacyEntry(raw);
    if (!entry) continue;
    if (entry.scope !== undefined && entry.scope !== options.scope) continue;
    if (entry.messageId !== undefined) {
      if (threadIds.has(entry.messageId) || shownIds.has(entry.messageId)) continue;
    } else if (oldestThreadTime !== undefined && entry.timestamp >= oldestThreadTime) {
      continue;
    }
    const text = flattenForMemory(entry.content);
    if (!text) continue;
    // A user's memory only ever holds their own messages, so every user line gets their
    // current name: legacy lines carry the username and older ones a since-changed nickname,
    // and mixed labels would read as several different people
    const speaker =
      entry.role === "assistant" ? "You" : entry.role === "user" ? options.userName : undefined;
    const time = Number.isFinite(entry.timestamp)
      ? `[${DateTime.fromMillis(entry.timestamp, zone).setLocale("en").toFormat("d MMM HH:mm")}] `
      : "";
    lines.push(`- ${time}${speaker ? `${speaker}: ` : ""}${text}`);
  }

  const kept = options.maxEntries === undefined ? lines : lines.slice(-options.maxEntries);
  if (!kept.length) return null;
  const body = stripTag(
    `Earlier conversations with ${options.userName}, oldest first:\n${kept.join("\n")}`,
    "memory",
  );
  return `<memory>\n${body}\n</memory>`;
}

/**
 * Format one channel message as a history line: "[HH:mm] Name: text", with the date added
 * when the message is not from today in the given zone.
 * @param message - Timestamp, speaker, resolved text, attachment flag, current time and zone.
 * @returns The line, or null when the message has neither text nor attachments.
 */
export function formatChannelHistoryLine(message: ChannelHistoryMessage): string | null {
  let text = stripTag(flattenForMemory(message.content), "channel_history");
  if (!text) {
    if (!message.hasAttachment) return null;
    text = "[attachment]";
  }
  const zone = message.zone ? { zone: message.zone } : {};
  const sent = DateTime.fromMillis(message.timestamp, zone).setLocale("en");
  const today = DateTime.fromMillis(message.now, zone);
  const time = sent.toFormat(sent.hasSame(today, "day") ? "HH:mm" : "d MMM HH:mm");
  const speaker = stripTag(message.speaker, "channel_history");
  return `[${time}] ${speaker}: ${truncateForMemory(text, CHANNEL_LINE_MAX_CHARS)}`;
}

/** A history line as {@link withoutBotExchange} and {@link botAnswered} read it. */
interface ExchangeLine {
  id?: string;
  speaker: string;
  authorId: string;
  replyToId?: string;
}

/**
 * Who the bot's line at `i` answered: the author of the message it replied to, else the nearest
 * earlier line by someone else. The bot answers with the reply button, so the reference is
 * exact; the fallback covers a reply whose target is outside the window.
 * @param history - History messages, oldest first.
 * @param i - Index of a "You" line.
 * @returns The answered author's ID, or undefined when there is none.
 */
export function botAnswered(history: readonly ExchangeLine[], i: number): string | undefined {
  const ref = history[i]?.replyToId;
  const target = ref ? history.find((m) => m.id === ref) : undefined;
  if (target && target.speaker !== "You") return target.authorId;
  for (let j = i - 1; j >= 0; j--) {
    if (history[j]!.speaker !== "You") return history[j]!.authorId;
  }
  return undefined;
}

/**
 * Drop the bot's earlier exchanges from channel history: its own lines, and each answered
 * person's lines up to the bot's last answer to them. Their later lines stay, since others may
 * be replying to those. The bot's answers to `keepAuthorId` and that person's lines all stay.
 * The real person starting a new exchange otherwise gets that conversation carried on at them.
 * @param history - History messages, oldest first.
 * @param keepAuthorId - An author whose lines always stay (the person now talking).
 * @returns The remaining messages, oldest first.
 */
export function withoutBotExchange<T extends ExchangeLine>(
  history: readonly T[],
  keepAuthorId: string,
): T[] {
  // Per answered author, the index of the bot's last answer to them
  const lastAnswer = new Map<string, number>();
  const answeredBy = new Map<number, string | undefined>();
  history.forEach((m, i) => {
    if (m.speaker !== "You") return;
    const who = botAnswered(history, i);
    answeredBy.set(i, who);
    if (who && who !== keepAuthorId) lastAnswer.set(who, i);
  });
  return history.filter((m, i) => {
    if (m.speaker === "You") return answeredBy.get(i) === keepAuthorId;
    const until = lastAnswer.get(m.authorId);
    return until === undefined || i > until;
  });
}

/**
 * Keep the newest channel history messages whose lines fit the character and line budget.
 * @param newestFirst - Messages with their formatted lines, newest first.
 * @returns The kept messages, oldest first; empty when none fit.
 */
export function keepChannelHistory<T extends { line: string }>(newestFirst: readonly T[]): T[] {
  const kept: T[] = [];
  let total = 0;
  for (const message of newestFirst) {
    if (kept.length >= CHANNEL_HISTORY_MAX_LINES) break;
    if (total + message.line.length > CHANNEL_HISTORY_MAX_CHARS) break;
    total += message.line.length + 1;
    kept.push(message);
  }
  return kept.reverse();
}

/**
 * Locales tried, in order, for a short zone name. Intl only abbreviates a zone in a locale
 * that uses it - en-US renders Pacific/Auckland as "GMT+13", en-NZ as "NZDT" - so each is
 * tried until one gives letters rather than an offset.
 */
const ZONE_NAME_LOCALES = ["en-NZ", "en-AU", "en-GB", "en-US"];

/**
 * Format the current-time line: weekday, date, minute-precision time and zone abbreviation,
 * such as "Wednesday 2 December 2026, 14:07 NZDT".
 * @param ms - Time to format, in ms since the epoch.
 * @param zone - IANA zone; defaults to the process zone (TZ).
 * @returns The formatted time.
 */
export function formatCurrentTime(ms: number, zone?: string): string {
  const dt = DateTime.fromMillis(ms, zone ? { zone } : {});
  const abbreviation =
    ZONE_NAME_LOCALES.map((locale) => dt.setLocale(locale).toFormat("ZZZZ")).find((name) =>
      /^[A-Z]{2,5}$/.test(name),
    ) ?? dt.toFormat("'UTC'ZZ");
  return `${dt.setLocale("en").toFormat("cccc d LLLL yyyy, HH:mm")} ${abbreviation}`;
}

/**
 * Make a reply cut off by the token limit safe to send: an unclosed fenced code block is
 * closed (otherwise Discord renders the rest of the message, and the ellipsis, as code)
 * and an ellipsis marks the cut.
 * @param text - Truncated completion text.
 * @returns The text with any open fence closed and "…" appended.
 */
export function closeTruncatedReply(text: string): string {
  const fences = text.match(/```/g)?.length ?? 0;
  return fences % 2 === 1 ? `${text}\n\`\`\`\n…` : `${text}…`;
}

/** A word this many times in a row is a model stuck in a loop, not a person. */
const RUNAWAY_WORD_RUN = 8;
/** What is left of such a run: a few repeats, which real people do type. */
const RUNAWAY_WORD_KEEP = 3;
/** A line said this many times in one reply is a loop; real repeats stop well short of it. */
const RUNAWAY_LINE_COUNT = 4;

/**
 * Cut the loops a small local model falls into ("blake blake blake ..." nineteen times, one line
 * over and over) while keeping the repeats real people type. A word repeated
 * {@link RUNAWAY_WORD_RUN}+ times in a row (case-insensitive) is cut to
 * {@link RUNAWAY_WORD_KEEP}; a line said {@link RUNAWAY_LINE_COUNT}+ times keeps only its first.
 * @param text - The reply.
 * @returns The reply without runaway repeats.
 */
export function trimRunaways(text: string): string {
  // (\S+) then 7+ more of the same token, each after whitespace; the backreference is
  // case-insensitive under the i flag
  const words = text.replace(
    new RegExp(`(?<!\\S)(\\S+)(?:[ \\t]+\\1){${RUNAWAY_WORD_RUN - 1},}(?!\\S)`, "gi"),
    (_run, word: string) => Array<string>(RUNAWAY_WORD_KEEP).fill(word).join(" "),
  );
  const lines = words.split("\n");
  const key = (line: string): string => line.trim().toLowerCase();
  const counts = new Map<string, number>();
  for (const line of lines) if (key(line)) counts.set(key(line), (counts.get(key(line)) ?? 0) + 1);
  const seen = new Set<string>();
  return lines
    .filter((line) => {
      const k = key(line);
      if (!k || (counts.get(k) ?? 0) < RUNAWAY_LINE_COUNT) return true;
      if (seen.has(k)) return false;
      seen.add(k);
      return true;
    })
    .join("\n");
}

/**
 * Remove a speaker label the model put on its own lines ("tom_w: yeah"). Examples and
 * history show every line as "Name: text", and models copy the shape however often they are
 * told not to. Only the given names count, at the start of a line, bold or not.
 * @param text - The reply.
 * @param names - The labels to remove: the clone's persona name and username.
 * @returns The reply without them.
 */
export function stripSpeakerLabel(text: string, names: readonly string[]): string {
  const alts = [...new Set(names.map((n) => n.trim()).filter(Boolean))]
    .map((n) => n.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"))
    .join("|");
  if (!alts) return text;
  return text.replace(
    new RegExp(`^[ \\t]*(?:\\*\\*)?(?:${alts})(?:\\*\\*)?[ \\t]*:[ \\t]*`, "gimu"),
    "",
  );
}

/**
 * Split a one-line, multi-sentence reply into a line per sentence at the person's rate. Someone
 * who sends thoughts as a burst of short lines gets tidy paragraphs from the model; a reply
 * already on several lines, or holding code, is left alone.
 * @param text - The finished reply.
 * @param share - Of the person's multi-sentence replies, the share split across lines.
 * @param rng - Random source in [0, 1), swappable for tests.
 * @returns The text, split or as it was.
 */
export function matchLineBreaks(
  text: string,
  share: number,
  rng: () => number = Math.random,
): string {
  // search, not test: the pattern is global, and test would carry lastIndex between calls
  if (text.includes("\n") || text.includes("`") || text.search(INLINE_SENTENCE_BREAK_RE) < 0) {
    return text;
  }
  if (rng() >= share) return text;
  return text.replace(INLINE_SENTENCE_BREAK_RE, (end) => `${end.trimEnd()}\n`);
}

/**
 * Straighten a reply's curly quotes at the rate the person types straight ones. The model curls
 * every apostrophe once it curls any, while someone switching between phone and desktop curls
 * only some; a reply with no curly quote is left alone.
 * @param text - The finished reply.
 * @param share - Of the person's replies with a quote mark, the share using a curly one.
 * @param rng - Random source in [0, 1), swappable for tests.
 * @returns The text, straightened or as it was.
 */
export function matchCurlyQuotes(
  text: string,
  share: number,
  rng: () => number = Math.random,
): string {
  if (!/[‘’“”]/.test(text) || rng() < share) return text;
  return text.replace(/[‘’]/g, "'").replace(/[“”]/g, '"');
}

/** Fewest replies a {@link ShareWindow} remembers. */
export const SHARE_WINDOW_SIZE = 50;

/** Most replies a {@link ShareWindow} remembers, however small the share. */
const SHARE_WINDOW_MAX = 1000;

/**
 * Replies with the habit a {@link ShareWindow} is sized to hold. A window holds a whole number
 * of them, so a 2% habit in 50 replies sits at one or two: half or double the share. Sized to
 * about ten, the whole number is within a twentieth of the share.
 */
const SHARE_WINDOW_MARKS = 10;

/**
 * A persona's last sent replies, each marked with whether it had one habit, for holding that
 * habit to the person's share. Before its first use it is filled as if already at the share, so
 * a restart brings no burst. The share is read per call, so a changed one takes effect as
 * replies shift through, the window growing or shrinking to the size the new share calls for.
 * Only a reply that was really sent is pushed.
 */
export class ShareWindow {
  private readonly marks: boolean[] = [];
  private primed = false;
  private size: number;

  /**
   * Make a window.
   * @param fixedSize - Replies remembered; none sizes the window to the share on first use.
   * @param rng - Random source in [0, 1) for where the primed marks sit, swappable for tests.
   */
  constructor(
    private readonly fixedSize?: number,
    private readonly rng: () => number = Math.random,
  ) {
    this.size = fixedSize ?? SHARE_WINDOW_SIZE;
  }

  /**
   * Replies with the habit that a run of replies holds at a share: the nearest whole number,
   * so the held rate lands either side of the share and not always above it.
   * @param share - The person's share of replies with the habit.
   * @param of - Replies in the run.
   * @returns The count.
   */
  private target(share: number, of: number): number {
    return Math.min(of, Math.round(Math.max(0, share) * of));
  }

  /**
   * Set the size to the one a share calls for: about {@link SHARE_WINDOW_MARKS} replies with the
   * habit, within the limits. A fixed size stays, and a share of zero keeps the size it has.
   * @param share - The person's share of replies with the habit.
   */
  private resize(share: number): void {
    if (this.fixedSize !== undefined || share <= 0) return;
    const sized = Math.round(SHARE_WINDOW_MARKS / share);
    this.size = Math.max(SHARE_WINDOW_SIZE, Math.min(SHARE_WINDOW_MAX, sized));
  }

  /**
   * Size the window to a share and, on first use only, fill it. The kept marks are spread
   * evenly from a random offset, so the first one shifts out (and the habit is first allowed)
   * after a random wait of one reply up to one cycle of 1 / share replies, not the same stretch
   * each start. Filled to the target exactly, so a fresh window is never under its share.
   * @param share - The person's share of replies with the habit.
   */
  private prime(share: number): void {
    this.resize(share);
    if (this.primed) return;
    this.primed = true;
    const kept = this.target(share, this.size);
    const step = kept ? this.size / kept : 0;
    const offset = this.rng() * step;
    const at = new Set(Array.from({ length: kept }, (_, j) => Math.floor(offset + j * step)));
    for (let i = 0; i < this.size; i++) this.marks.push(at.has(i));
  }

  /**
   * Whether the replies remembered hold the habit less often than the person does.
   * @param share - The person's share of replies with the habit.
   * @returns True while under it.
   */
  under(share: number): boolean {
    this.prime(share);
    // A window grown by a smaller share holds fewer replies than its size until they are sent,
    // and is measured over the ones it has
    const of = Math.min(this.size, this.marks.length);
    const target = this.target(share, of);
    // A habit in every reply is always allowed: a full window is never under that share
    return target === of || this.kept() < target;
  }

  /**
   * Remember one sent reply, forgetting the oldest past the window size.
   * @param had - Whether it had the habit.
   * @param share - The person's share, for filling the window when this is its first use.
   */
  push(had: boolean, share: number): void {
    this.prime(share);
    this.marks.push(had);
    while (this.marks.length > this.size) this.marks.shift();
  }

  /**
   * Replies remembered that had the habit, over the newest ones the size covers.
   * @returns The count.
   */
  kept(): number {
    return this.marks.slice(-this.size).filter(Boolean).length;
  }
}

/**
 * Hold commas to the person's measured share of replies across a run of replies. The model
 * writes commas in a fixed share of its replies whatever the prompt says, so a random keep
 * would land at that share times the target; a window instead keeps a reply's commas only while
 * the replies sent lately are under the target, and strips them otherwise (digit groups, links
 * and code keep theirs). It cannot add commas, so a bot that uses fewer is left alone. The
 * window is read, not updated: the reply counts once it is sent.
 * @param text - The reply, before the style rules.
 * @param share - Share of the person's real replies with a comma.
 * @param window - Commas in the persona's recently sent replies.
 * @returns The reply, with its commas or without.
 */
export function matchCommaShare(text: string, share: number, window: ShareWindow): string {
  const stripped = applyStyleRules(text, { stripCommas: true });
  return stripped === text || window.under(share) ? text : stripped;
}

/**
 * Capitalise each line's first letter at the person's own rate, and lowercase it otherwise.
 * Told "mostly lowercase", the model writes every line in lowercase, while a phone keyboard
 * capitalises a third or more of a real person's messages. One draw covers the whole reply, as
 * a burst is typed on one keyboard: "obviously" over "The measurements..." read as two people. Lines opening with a link, or with
 * a word in capitals ("LOL", "OMG"), are left alone, and so is fenced code.
 * @param text - The finished reply.
 * @param share - Share of the person's real replies that start with a capital.
 * @param rng - Random source in [0, 1), swappable for tests.
 * @returns The text with each line's first letter set.
 */
export function matchCapitalStart(
  text: string,
  share: number,
  rng: () => number = Math.random,
): string {
  const capital = rng() < share;
  // The lookahead skips a line that opens with a link ("https://...")
  const setLines = (part: string, midLine: boolean): string =>
    part.replace(
      /^([ \t]*)(\p{L})(\p{L}*)(?![\p{L}+.-]*:\/\/)/gmu,
      (whole, lead: string, first: string, rest: string, at: number) => {
        // A part that starts right after a closing fence starts mid-line, not at a line start
        if ((at === 0 && midLine) || (/\p{Lu}/u.test(rest) && rest === rest.toUpperCase())) {
          return whole;
        }
        return lead + (capital ? first.toUpperCase() : first.toLowerCase()) + rest;
      },
    );
  let out = "";
  let last = 0;
  for (const m of text.matchAll(FENCED_BLOCK_RE)) {
    out += setLines(text.slice(last, m.index), last > 0) + m[0];
    last = m.index + m[0].length;
  }
  return out + setLines(text.slice(last), last > 0);
}

/** Spans emoji stripping leaves alone inside prose: links and bracketed tags such as [REACT: x]. */
const EMOJI_PROTECTED_RE = /https?:\/\/\S+|\[[^\]\n]*\]/g;

/**
 * A :shortcode: as the model writes one. It must start with a letter, so a time such as
 * "12:30:45" is never one, and must not touch a word character on either side, so the colons
 * in "ratio:lol: ok" are punctuation and not an emote.
 */
const SHORTCODE = String.raw`(?<!\w):[A-Za-z_][\w~-]*:(?!\w)`;

/**
 * An emoji as the model writes it: a pictograph with its skin tone, variation selector and
 * joined parts, a flag's pair of regional indicators, a live emote tag, or a :shortcode:. The
 * copyright, registered and trademark signs and the "\u203C" and "\u2049" marks count as pictographs in
 * Unicode but are typed as punctuation, so they stay.
 */
const EMOJI_RE = new RegExp(
  String.raw`(?![\u00A9\u00AE\u2122\u203C\u2049])\p{Extended_Pictographic}(?:\p{Emoji_Modifier}|\uFE0F|\u200D\p{Extended_Pictographic})*|\p{Regional_Indicator}{2}|<a?:\w+:\d+>|${SHORTCODE}`,
  "gu",
);

/**
 * Apply a transform to the prose of a reply outside the given spans, leaving each span as is.
 * @param text - Prose, with code already set aside.
 * @param spans - The spans to leave alone; a global pattern.
 * @param transform - Rewrites one stretch between spans.
 * @returns The text with every stretch between spans transformed.
 */
function mapOutside(text: string, spans: RegExp, transform: (part: string) => string): string {
  let out = "";
  let last = 0;
  for (const m of text.matchAll(spans)) {
    out += transform(text.slice(last, m.index)) + m[0];
    last = m.index + m[0].length;
  }
  return out + transform(text.slice(last));
}

/**
 * Tidy the gaps a removal left in a stretch of prose: doubled spaces and spaces before a line
 * break go, and so do runs of blank lines. A space at either end stays, as it may sit against
 * code or a link.
 * @param part - The prose after the removal.
 * @returns The tidied prose.
 */
function tidyGaps(part: string): string {
  return part
    .replace(/[ \t]{2,}/g, " ")
    .replace(/[ \t]+(?=\n)/g, "")
    .replace(/\n{3,}/g, "\n\n");
}

/**
 * Strip every emoji from a reply outside code, links and tags, tidying the gaps left in the
 * prose it touched. Code is never touched, so its indentation and blank lines survive.
 * @param text - Reply text from the model.
 * @returns The text without emoji.
 */
export function stripEmoji(text: string): string {
  const strip = (part: string): string => {
    const stripped = part.replace(EMOJI_RE, "").replace(/\uFE0F|\u200D/g, "");
    return stripped === part ? part : tidyGaps(stripped);
  };
  const out = mapOutsideCode(text, (prose) => mapOutside(prose, EMOJI_PROTECTED_RE, strip));
  return out === text ? text : out.trim();
}

/**
 * Spans {@link applyStyleRules} leaves untouched: fenced and inline code, URLs, and Discord
 * tokens such as <:emote:id>.
 */
const STYLE_PROTECTED_RE = /```[\s\S]*?```|`[^`\n]+`|https?:\/\/\S+|<[^<>\s]+>/g;

/** Private-use characters marking where a protected span was taken out. */
const SLOT_OPEN = "\uE000";
const SLOT_CLOSE = "\uE001";

/** An em dash, or an en dash unless it sits between digits ("2020–2021" is a range). */
const DASH = "(?:—|(?<!\\d)–|–(?!\\d))";

/**
 * Bend a persona-mode reply toward how the clone types; the model drifts back to tidy punctuation.
 * Code, URLs and Discord tokens are placeholdered first so line rules see real line edges.
 * - stripDashes: drop a dash at a line edge or after punctuation, else ", ".
 * - stripTrailingPeriod: remove one trailing full stop per line ("..." stays).
 * - stripCommas: drop commas, keeping digit groups ("1,000").
 * - straightQuotes: curly quotes and apostrophes become straight ones.
 * - lowercase: lowercase the rest (mentions still link, as linkMentions ignores case).
 * @param text - The whole reply, code included.
 * @param rules - The persona's rules; undefined leaves the text unchanged.
 * @returns The adjusted text.
 */
export function applyStyleRules(text: string, rules: StyleRules | undefined): string {
  if (!rules) return text;
  const slots: string[] = [];
  let out = text.replace(STYLE_PROTECTED_RE, (span) => {
    slots.push(span);
    return `${SLOT_OPEN}${slots.length - 1}${SLOT_CLOSE}`;
  });
  if (rules.stripDashes) {
    out = out
      .replace(new RegExp(`(^|\\n)[ \\t]*${DASH}[ \\t]*`, "g"), "$1")
      .replace(new RegExp(`[ \\t]*${DASH}[ \\t]*(?=\\n|$)`, "g"), "")
      .replace(new RegExp(`([.,!?;:])[ \\t]*${DASH}[ \\t]*`, "g"), "$1 ")
      .replace(new RegExp(`[ \\t]*${DASH}[ \\t]*`, "g"), ", ");
  }
  if (rules.stripTrailingPeriod) out = out.replace(/(?<!\.)\.(?!\.)(?=[ \t]*$)/gm, "");
  if (rules.stripCommas) {
    out = out.replace(/[ \t]*(?<!\d),(?!\d)[ \t]*/g, " ").replace(/ +(?=\n|$)/g, "");
  }
  if (rules.straightQuotes) out = out.replace(/[‘’]/g, "'").replace(/[“”]/g, '"');
  if (rules.lowercase) out = out.toLowerCase();
  return out.replace(
    new RegExp(`${SLOT_OPEN}(\\d+)${SLOT_CLOSE}`, "g"),
    (_, i: string) => slots[Number(i)] ?? "",
  );
}

/** The per-reply style draw: rules to apply and the capital-start share for the reply. */
export interface DrawnStyle {
  rules: StyleRules;
  /**
   * Share for {@link matchCapitalStart}, given the reply was not lowercased; undefined leaves
   * line starts to the prompt and rules.
   */
  capitalShare?: number;
}

/**
 * Draw this reply's style at the person's measured rates: lowercase at their lowercase share,
 * and a trailing full stop or a dash kept at theirs, stripped otherwise. Commas below 3% are
 * stripped outright. A hand-set rule wins either way. The capital-start share is raised for
 * replies left un-lowercased, so capitals over all replies still land at theirs.
 * @param stats - Measured over the person's real replies.
 * @param handSet - The persona's own styleRules, if any.
 * @param rng - Random source in [0, 1), swappable for tests.
 * @returns The rules and the capital-start share.
 */
export function drawStyleRules(
  stats: Pick<TypingStats, "lowercase" | "trailingPeriod" | "dashes" | "comma" | "capitalStart">,
  handSet: StyleRules = {},
  rng: () => number = Math.random,
): DrawnStyle {
  const drawn: StyleRules = {
    stripCommas: stats.comma < 0.03,
    lowercase: rng() < stats.lowercase,
    stripTrailingPeriod: rng() >= stats.trailingPeriod,
    stripDashes: rng() >= stats.dashes,
  };
  const rules = { ...drawn, ...handSet };
  if (rules.lowercase) return { rules };
  // Someone who capitalises almost always or almost never is left to the prompt and rules
  if (stats.capitalStart <= 0.05 || stats.capitalStart >= 0.95) return { rules };
  // A lowercase share of 1 always lowercases, so this never divides by zero
  const lowered = handSet.lowercase === undefined ? stats.lowercase : 0;
  return { rules, capitalShare: Math.min(1, stats.capitalStart / (1 - lowered)) };
}
