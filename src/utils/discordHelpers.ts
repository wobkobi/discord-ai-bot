// src/utils/discordHelpers.ts
// Utilities for normalising Discord messages: fixing mentions, formatting markdown and maths,
// substituting emoji shortcodes, reading display and mention names, constructing chat message
// objects, and stripping URL queries.

import { promptBotName } from "@/config/botMode";
import { labelOf } from "@/services/peopleService";
import type { MentionNames } from "@/services/promptFormat";
import { ChatMessage } from "@/types/chat";
import logger from "@/utils/logger";
import { Guild, Message } from "discord.js";

/**
 * Whether a message is a server-wide ping the bot should sit out: an `@everyone` or `@here` in a
 * server that doesn't also tag the bot by name. Announcements stay quiet, but
 * "`@everyone` meet `@bot`" is aimed at it too.
 * @param message - The incoming message.
 * @param botId - The bot's own user ID.
 * @returns True when the bot should not reply.
 */
export function isUntaggedBroadcast(
  message: Pick<Message, "guild" | "mentions">,
  botId: string | undefined,
): boolean {
  if (!message.guild || !message.mentions.everyone) return false;
  return !botId || !message.mentions.users.has(botId);
}

/**
 * Escape TeX sequences so they render correctly within Discord markdown by wrapping them in
 * backticks.
 * @param text - Raw text potentially containing LaTeX bracket sequences.
 * @returns The input text with all `\[...\]` sequences escaped.
 */
function fixMathFormatting(text: string): string {
  return text.replace(/\\\[[^\]]*\\\]/g, (m) => `\`${m}\``);
}

/**
 * Normalise Discord mention syntax to `<@id>` so later sanitising can strip it in one form.
 * Other `@` characters are left alone: they belong to URLs, emails and code.
 * @param text - The raw message text containing Discord mentions.
 * @returns The text with unified mention format `<@id>`.
 */
function fixMentions(text: string): string {
  return text.replace(/<@!?(\d+)>/g, "<@$1>").replace(/<(\d+)>/g, "<@$1>");
}

/**
 * Apply Discord markdown preprocessing: normalise mentions then escape TeX maths sequences.
 * @param text - The raw message text to format.
 * @returns The formatted text, safe for Discord display.
 */
export function applyDiscordMarkdownFormatting(text: string): string {
  return fixMathFormatting(fixMentions(text));
}

/**
 * Resolve every emote reference in a message against the guild's live emoji cache. Shortcodes match
 * case-insensitively (the model writes `:britishcat:` for `britishCat`), though an exact match
 * wins. Tags are re-resolved by name since renamed or deleted emotes carry dead IDs. Unresolved
 * references are dropped with the spaces or tabs before them; all-digit shortcodes (`10:30:45`) and
 * code (fences, inline spans) are left untouched.
 * @param text - The message text containing shortcodes or emote tags.
 * @param guild - The Discord guild from which to resolve custom emoji.
 * @returns The text with each reference replaced by a live tag, and unresolvable ones removed.
 */
export function replaceEmojiShortcodes(text: string, guild: Guild): string {
  const resolve = (name: string): string | null => {
    const lower = name.toLowerCase();
    const emoji =
      guild.emojis.cache.find((e) => e.name === name) ??
      guild.emojis.cache.find((e) => e.name?.toLowerCase() === lower);
    // toString supplies the `a:` prefix animated emotes need; a static tag for one renders nothing
    return emoji ? emoji.toString() : null;
  };

  // One alternation consumes a well-formed `<:name:id>` whole; matching `:name:` alone would rewrite
  // the part nested inside it and yield `<<:name:id>id>`. Newlines are kept so dropping a reference
  // never joins two lines.
  const replaceInProse = (prose: string): string =>
    prose.replace(
      /([ \t]*)(?:<a?:([A-Za-z0-9_]+):\d+>|:([A-Za-z0-9_]{2,}):)/g,
      (match: string, space: string, tagName?: string, shortcode?: string) => {
        const name = tagName ?? shortcode;
        if (!name) return match;
        // A bare :30: is a timestamp fragment, not an emote; only tags may be all digits
        if (!tagName && !/[A-Za-z_]/.test(name)) return match;
        const tag = resolve(name);
        return tag ? `${space}${tag}` : "";
      },
    );

  return mapOutsideCode(text, replaceInProse).trim();
}

/**
 * Matches Discord code: a fenced block (an unclosed fence runs to the end of the text, as
 * Discord renders it), a double-backtick span (which may contain single backticks), or a
 * single-backtick span on one line.
 */
const CODE_SPAN_RE = /```[\s\S]*?(?:```|$)|``[^`]+?``|`[^`\n]+`/g;

/**
 * Apply a transform to the parts of a message that are not code, leaving fenced blocks and
 * inline code spans byte-for-byte intact.
 * @param text - Message text.
 * @param transform - Rewrites one stretch of non-code text.
 * @returns The text with every non-code stretch transformed.
 */
export function mapOutsideCode(text: string, transform: (prose: string) => string): string {
  let out = "";
  let last = 0;
  for (const match of text.matchAll(CODE_SPAN_RE)) {
    out += transform(text.slice(last, match.index)) + match[0];
    last = match.index + match[0].length;
  }
  return out + transform(text.slice(last));
}

/**
 * Reduce a username to the characters chat APIs accept in a message `name` field.
 * @param username - Discord username.
 * @returns The name with anything outside letters, digits, _ and - replaced, at most 64 chars.
 */
export function apiSafeName(username: string): string {
  return username.replace(/[^A-Za-z0-9_-]/g, "_").slice(0, 64);
}

/**
 * The name people see for a message's author: server nickname, then global display name,
 * then username. Only for matching names in replies; the model sees people by their label.
 * @param message - The Discord message.
 * @returns The author's display name.
 */
export function displayNameOf(message: Message): string {
  return message.member?.displayName ?? message.author.globalName ?? message.author.username;
}

/**
 * Collect names for every user, role and channel a message mentions, so the tags can be
 * shown to the model as readable names. Users go by their label (see labelOf in
 * peopleService), which a rename never changes and which matches the persona example bank. The
 * bot goes by the name the system prompt gives it, so a ping to it reads as addressing it.
 * @param message - The Discord message.
 * @returns Name maps keyed by ID.
 */
export function mentionNamesOf(message: Message): MentionNames {
  const users = new Map<string, string>();
  for (const user of message.mentions.users.values()) {
    const self = user.id === message.client.user?.id;
    users.set(
      user.id,
      self ? promptBotName(message.client.user.displayName) : labelOf(user.id, user.username),
    );
  }
  const roles = new Map<string, string>();
  for (const role of message.mentions.roles.values()) roles.set(role.id, role.name);
  const channels = new Map<string, string>();
  for (const channel of message.mentions.channels.values()) {
    const name = "name" in channel ? channel.name : null;
    if (name) channels.set(channel.id, name);
  }
  return { users, roles, channels };
}

/**
 * List a guild's custom emote names, sorted so the roster text is identical between calls
 * and the per-guild system message stays prompt-cacheable. Read straight off the cache so a
 * rename or a new upload shows up on the next reply.
 * @param guild - The Discord guild.
 * @returns Emote names in code-point order.
 */
export function guildEmoteNames(guild: Guild): string[] {
  return guild.emojis.cache
    .map((e) => e.name)
    .filter((n): n is string => n !== null)
    .sort();
}

/**
 * List the guild's own sticker names, sorted for a cacheable roster like
 * {@link guildEmoteNames}. Stickers the guild cannot use right now (lost boost slots) are
 * left out, since sending one fails, and so is a name with a bracket in it: members write
 * these names, the sticker tag could never carry one, and it could pass for a tag in the roster.
 * @param guild - The Discord guild.
 * @returns Sticker names in code-point order.
 */
export function guildStickerNames(guild: Guild): string[] {
  return guild.stickers.cache
    .filter((s) => s.available !== false && !/[[\]<>\n]/.test(s.name))
    .map((s) => s.name)
    .sort();
}

/**
 * A sticker tag the model writes to send one of the guild's stickers. The name stops at `]`
 * or a line break so a stray `[STICKER:` cannot swallow the rest of the reply.
 */
const STICKER_TAG_RE = /\[sticker:[ \t]*([^\]\n]*?)[ \t]*\]/gi;

/** Result of {@link resolveStickerTag}. */
export interface ResolvedSticker {
  /** Reply text with every sticker tag removed. */
  text: string;
  /** The sticker to send, when a tag named one of the guild's stickers. */
  sticker?: { id: string; name: string };
}

/**
 * Pull `[STICKER: name]` tags out of a reply and resolve the first one that names a usable
 * sticker on this guild (case-insensitive). Every tag is stripped either way: an unknown
 * name is invented, and a second sticker cannot be sent since Discord allows one per message.
 * Without a guild (DMs) the tags are only stripped.
 * @param text - Reply text from the model.
 * @param guild - Guild the reply goes to, or null in a DM.
 * @returns The cleaned text and the sticker to send, if any.
 */
export function resolveStickerTag(text: string, guild: Guild | null): ResolvedSticker {
  let sticker: ResolvedSticker["sticker"];
  let found = false;
  const cleaned = text.replace(STICKER_TAG_RE, (_tag, rawName: string) => {
    found = true;
    if (!sticker && guild) {
      const wanted = rawName.toLowerCase();
      const match = guild.stickers.cache.find(
        (s) => s.available !== false && s.name.toLowerCase() === wanted,
      );
      if (match) sticker = { id: match.id, name: match.name };
    }
    return "";
  });
  if (!found) return { text };
  // A tag on its own line leaves an empty line behind; collapse the gap it opened
  const tidied = cleaned
    .replace(/[ \t]+$/gm, "")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
  return sticker ? { text: tidied, sticker } : { text: tidied };
}

/**
 * Keep a reaction only when it is the whole reply. A person reacts or answers, so words or a
 * sticker win and the reaction is dropped.
 * @param reaction - The reaction {@link resolveReactTag} found, if any.
 * @param text - The reply text with its tags removed.
 * @param hasSticker - True when a sticker goes out with the reply.
 * @returns The reaction when nothing else is sent, else undefined.
 */
export function reactionAlone<T>(
  reaction: T | undefined,
  text: string,
  hasSticker: boolean,
): T | undefined {
  return text.trim() || hasSticker ? undefined : reaction;
}

/**
 * A reaction tag the model writes to react to the message it is answering. Like the sticker
 * tag, the value stops at `]` or a line break. `[reacted: x]` matches too: that is how history
 * notes a reaction, and a model copying the note would otherwise send it as visible text.
 */
const REACT_TAG_RE = /\[react(?:ed)?:[ \t]*([^\]\n]*?)[ \t]*\]/gi;

/** A reaction tag cut off at the end of a reply that hit the token cap, missing its `]`. */
const CUT_REACT_TAG_RE = /\[react(?:ed)?:[^\]\n]*$/i;

/**
 * The first whole reaction tag in a reply, as written.
 * @param text - Reply text from the model.
 * @returns The tag, or undefined when there is none.
 */
export function reactTagIn(text: string): string | undefined {
  return new RegExp(REACT_TAG_RE.source, "i").exec(text)?.[0];
}

/** Result of {@link resolveReactTag}. */
export interface ResolvedReaction {
  /** Reply text with every reaction tag removed. */
  text: string;
  /** The reaction to add: `id` is what `message.react` takes, `label` how it reads in text. */
  reaction?: { id: string; label: string };
}

/**
 * Work out what a reaction tag names. A custom emote (as `:name:`, a bare name or a full
 * `<:name:id>` tag) must exist on the guild and is matched by name, ignoring case. Anything
 * else must be a single standard emoji: it starts with a pictograph, has no spaces and is at
 * most 8 code points, which covers skin tones and joined sequences such as 🧑‍💻. Discord
 * rejects anything that is not a real emoji, and the caller treats that as a failed react.
 * @param raw - Text inside the tag.
 * @param guild - Guild whose emotes may be used, or null in a DM.
 * @returns The reaction, or null when the tag names nothing usable.
 */
function reactionFor(raw: string, guild: Guild | null): ResolvedReaction["reaction"] | null {
  const name = /^<a?:(\w+):\d+>$/.exec(raw)?.[1] ?? /^:?(\w+):?$/.exec(raw)?.[1];
  if (name) {
    const lower = name.toLowerCase();
    const emoji = guild?.emojis.cache.find((e) => e.name?.toLowerCase() === lower);
    return emoji?.name ? { id: emoji.identifier, label: `:${emoji.name}:` } : null;
  }
  if (/^\p{Extended_Pictographic}/u.test(raw) && !/\s/.test(raw) && [...raw].length <= 8) {
    return { id: raw, label: raw };
  }
  return null;
}

/**
 * Whether a reply still has something to send once its tags are acted on: words, a sticker
 * the server has, or a reaction that can be added. A GIF with no match or an invented sticker
 * name leaves none of these.
 * @param text - Reply text, GIF references already resolved or stripped.
 * @param stickerNames - Stickers the server has.
 * @param emoteNames - Emotes the server has.
 * @returns False when sending it would send nothing.
 */
export function hasSendable(
  text: string,
  stickerNames: readonly string[],
  emoteNames: readonly string[],
): boolean {
  const stickers = new Set(stickerNames.map((n) => n.toLowerCase()));
  const emotes = new Set(emoteNames.map((n) => n.toLowerCase()));
  let usable = false;
  const rest = text
    .replace(STICKER_TAG_RE, (_tag, raw: string) => {
      usable ||= stickers.has(raw.toLowerCase());
      return "";
    })
    .trimEnd()
    .replace(CUT_REACT_TAG_RE, "")
    .replace(REACT_TAG_RE, (_tag, raw: string) => {
      const name = /^<a?:(\w+):\d+>$/.exec(raw)?.[1] ?? /^:?(\w+):?$/.exec(raw)?.[1];
      usable ||= name ? emotes.has(name.toLowerCase()) : !!reactionFor(raw, null);
      return "";
    });
  return usable || !!rest.trim();
}

/**
 * Pull `[REACT: emoji]` tags out of a reply and resolve the first usable one; see
 * {@link reactionFor} for what counts. Every tag is stripped either way, so one naming an
 * emote that does not exist never shows up as text, and so is a tag cut off at the end.
 * @param text - Reply text from the model.
 * @param guild - Guild the reply goes to, or null in a DM.
 * @returns The cleaned text and the reaction to add, if any.
 */
export function resolveReactTag(text: string, guild: Guild | null): ResolvedReaction {
  let reaction: ResolvedReaction["reaction"];
  let found = CUT_REACT_TAG_RE.test(text.trimEnd());
  const cleaned = text
    .trimEnd()
    .replace(CUT_REACT_TAG_RE, "")
    .replace(REACT_TAG_RE, (_tag, raw: string) => {
      found = true;
      reaction ??= reactionFor(raw, guild) ?? undefined;
      return "";
    });
  if (!found) return { text };
  const tidied = cleaned
    .replace(/[ \t]+$/gm, "")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
  return reaction ? { text: tidied, reaction } : { text: tidied };
}

/**
 * Construct a standardised ChatMessage object from a Discord Message.
 * @param message - The original Discord message.
 * @param role - Sender role in the conversation ('user' or 'assistant').
 * @param botName - Bot display name, used as the name when role is 'assistant'.
 * @returns A ChatMessage containing id, role, name, display name, content, optional replyToId, and
 *   any image attachments.
 */
export function createChatMessage(
  message: Message,
  role: "user" | "assistant",
  botName?: string,
): ChatMessage {
  // People go by their label, which a rename never changes
  const label = labelOf(message.author.id, message.author.username);
  const name = role === "user" ? apiSafeName(label) : (botName ?? "Bot");
  const attachmentUrls = message.attachments.size
    ? Array.from(message.attachments.values())
        .filter((a) => a.contentType?.startsWith("image/"))
        .map((a) => a.url)
    : undefined;
  return {
    id: message.id,
    role,
    name,
    displayName: role === "user" ? label : (botName ?? "Bot"),
    userId: role === "user" ? message.author.id : undefined,
    content: message.content,
    replyToId: message.reference?.messageId,
    attachmentUrls,
  };
}

/**
 * Strip query strings from a URL so comparison uses only origin and pathname.
 * @param url - The full URL potentially containing query parameters.
 * @returns The URL without its query string.
 */
export function stripQuery(url: string): string {
  try {
    const u = new URL(url);
    return u.origin + u.pathname;
  } catch {
    logger.warn("[discordHelpers] stripQuery: invalid URL, returning original", url);
    return url;
  }
}
