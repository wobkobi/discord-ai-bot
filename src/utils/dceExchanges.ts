// src/utils/dceExchanges.ts
// Turns DiscordChatExporter JSON exports into example exchanges for one person: what others
// said, then what that person said back. The builder runs it on exports, and the bot on
// messages fetched since the export, so both make examples the same way. People are named by
// their fixed label from people.json; otherwise it works on plain data, so the smoke test runs
// it on a fixture.

import { labelOf, loadPeople, type Person } from "@/services/peopleService";
import type { ExampleExchange, ExampleLine } from "@/types/exampleBank";

/** The parts of a DiscordChatExporter message this reads. */
export interface DceMessage {
  id: string;
  type: string;
  timestamp: string;
  content: string;
  author: { id: string; name: string; nickname?: string; isBot?: boolean };
  mentions?: Array<{ id: string; name: string; nickname?: string; isBot?: boolean }>;
  reference?: { messageId?: string | null } | null;
  /** Kept only when the parser is asked for them; see {@link DceExportParser}. */
  attachments?: Array<{ url: string; fileName: string }>;
  /** Kept only with `keepAttachments`, as {@link DceEmbed}; a link preview's media sits here. */
  embeds?: DceEmbed[];
  /** Kept only with `keepMedia`; `format` says whether an image of it can be fetched. */
  stickers?: Array<{ id: string; name: string; format?: string }>;
  /** Kept only with `keepMedia`, as the emoji and who added it; `id` is empty for a unicode one. */
  reactions?: Array<{ emoji: { id: string; name: string }; users: Array<{ id: string }> }>;
  /**
   * Kept only with `keepMedia`, custom emotes only. The export writes a custom emote in
   * `content` as plain ":name:", so this is the only place its ID appears.
   */
  inlineEmojis?: Array<{ id: string; name: string }>;
}

/**
 * One embed, slimmed to its media links and text. A tweet's GIF appears only here, never in the
 * message text, so the GIF builder reads it from these.
 */
export interface DceEmbed {
  /** Every link under the embed's url, thumbnail, image, images and video. */
  urls: string[];
  /** The linked page's title, cut to {@link EMBED_DESCRIPTION_CHARS}; a bare tweet has none. */
  title?: string;
  /** The embed's text (a tweet's words), cut to {@link EMBED_DESCRIPTION_CHARS}. */
  description?: string;
}

/** Longest embed title or description kept; enough for a tweet's words, small enough for a full export. */
export const EMBED_DESCRIPTION_CHARS = 200;

/** An embed as DiscordChatExporter writes it, for the fields {@link slimEmbed} reads. */
interface RawEmbed {
  url?: string | null;
  title?: string | null;
  description?: string | null;
  thumbnail?: { url?: string } | null;
  image?: { url?: string } | null;
  images?: Array<{ url?: string }> | null;
  video?: { url?: string } | null;
}

/**
 * Keep an embed's media links and its text, cut short.
 * @param raw - One embed as exported.
 * @returns The slim embed, or null when it has no links.
 */
function slimEmbed(raw: RawEmbed): DceEmbed | null {
  const urls = [
    raw.url,
    raw.thumbnail?.url,
    raw.image?.url,
    ...(raw.images ?? []).map((i) => i.url),
    raw.video?.url,
  ].filter((u): u is string => typeof u === "string" && u.length > 0);
  if (!urls.length) return null;
  // A cut through an emoji would leave half of it, which the embeddings API rejects
  const cut = (text?: string | null): string | undefined =>
    text
      ?.slice(0, EMBED_DESCRIPTION_CHARS)
      .replace(/[\uD800-\uDBFF]$/, "")
      .trim();
  const title = cut(raw.title);
  const description = cut(raw.description);
  return {
    urls: [...new Set(urls)],
    ...(title ? { title } : {}),
    ...(description ? { description } : {}),
  };
}

/** What each message keeps beyond the text fields; everything else is dropped as it is read. */
export interface DceParserOptions {
  /** Keep each attachment's URL and file name, and each embed's media links and text. */
  keepAttachments?: boolean;
  /**
   * Keep stickers (ID, name, format), reactions (emoji ID and name, reacting user IDs) and the
   * custom emotes in the text (ID and name).
   */
  keepMedia?: boolean;
}

/** One exported channel. */
export interface DceExport {
  channel?: { id?: string; name?: string };
  messages: DceMessage[];
}

/** A built exchange with the time of its reply, for recency ordering. */
export interface TimedExchange extends ExampleExchange {
  at: number;
  /** Whether the reply was sent as a Discord reply to someone else's message. */
  viaReply?: boolean;
  /**
   * Whether the message answered holds a picture ({@link hasPicture}): the one replied to, else
   * the line from someone else just before. Always false unless read with `keepAttachments`.
   */
  answersPicture?: boolean;
}

export interface ExchangeOptions {
  /** Gap below which the person's consecutive messages count as one burst. */
  burstGapMs: number;
  /** How far back preceding messages still count as context. */
  contextWindowMs: number;
  /** Preceding messages kept as context when the burst is not a Discord reply. */
  maxContext: number;
  /** Longest context line kept. */
  maxContextChars: number;
  minReplyChars: number;
  maxReplyChars: number;
}

export const DEFAULT_EXCHANGE_OPTIONS: ExchangeOptions = {
  burstGapMs: 60_000,
  contextWindowMs: 10 * 60_000,
  maxContext: 3,
  maxContextChars: 300,
  minReplyChars: 2,
  maxReplyChars: 600,
};

/** Message types that carry chat; joins, pins, boosts and the like are skipped. */
export const CHAT_TYPES: ReadonlySet<string> = new Set(["Default", "Reply"]);

const URL_RE = /https?:\/\/\S+/g;

/** Picture files by extension; a GIF counts. */
export const IMAGE_FILE_RE = /\.(?:png|jpe?g|webp|gif|heic|avif|bmp)$/i;

/**
 * Whether a message carries a picture: an image attachment, or an embed with an image link (a
 * GIF site's preview, a tweet's photo). Needs `keepAttachments`, so false without it.
 * @param m - The message.
 * @returns True when it holds a picture.
 */
export function hasPicture(m: DceMessage): boolean {
  if (m.attachments?.some((a) => IMAGE_FILE_RE.test(a.fileName))) return true;
  return (m.embeds ?? []).some((e) => e.urls.some((u) => IMAGE_FILE_RE.test(u.split(/[?#]/)[0]!)));
}

/**
 * Nine cut points splitting values into ten equal parts, each the value at that tenth of the
 * sorted list (the same index rule as the median and p90 in {@link typingStats}).
 * @param values - The values, in any order.
 * @returns The nine cut points, or an empty list for no values.
 */
export function deciles(values: readonly number[]): number[] {
  if (!values.length) return [];
  const sorted = [...values].sort((a, b) => a - b);
  return Array.from({ length: 9 }, (_, k) => sorted[Math.floor((sorted.length * (k + 1)) / 10)]!);
}

/**
 * A sentence end inside a line: a full stop, "?" or "!" run, then spaces and a letter. The stop
 * must follow two letters, a digit or a closing quote, so "e.g. this" and the last dot of "..."
 * never count.
 */
export const INLINE_SENTENCE_BREAK_RE =
  /(?<=\p{L}\p{L}|\p{N}|[)"'’”])(?:\.|[!?]+)[ \t]+(?=\p{L})/gu;

/**
 * A link-fixing bot's repost: it deletes the original and posts `from @Name`, a blank line,
 * then the message with its links rewritten. Group 1 is the sharer's display name, group 2
 * the message.
 */
export const RELAY_RE = /^from @([^\n]+)\n+([\s\S]+)$/;

/**
 * Name a person goes by in the export: server nickname, else username. Used only to match
 * names typed by hand or by bots; exchanges name people by username, which nickname changes
 * don't touch.
 * @param who - Author or mention record.
 * @param who.name - Username.
 * @param who.nickname - Server nickname, when set.
 * @returns The name.
 */
function displayName(who: { name: string; nickname?: string }): string {
  return who.nickname?.trim() || who.name;
}

/**
 * Make message text read the way the bot sees chat: user mentions become "@label" (see labelOf in
 * peopleService, the export's username until the people list has one), custom emotes become
 * :name: shortcodes, and channel and role tags become "#channel" and "@role". The export writes
 * "@nickname" using today's nicknames; these are swapped for labels longest first so a nickname
 * that prefixes another can't clip it. A raw <@id> tag not in the mention list becomes "@someone"
 * so a copied tag cannot ping anyone.
 * @param message - The exported message.
 * @returns Cleaned, trimmed text.
 */
export function cleanContent(message: DceMessage): string {
  const mentions = message.mentions ?? [];
  const names = new Map(mentions.map((m) => [m.id, labelOf(m.id, m.name)]));
  let text = message.content;
  for (const m of [...mentions].sort((a, b) => displayName(b).length - displayName(a).length)) {
    const shown = displayName(m);
    const label = names.get(m.id)!;
    if (shown !== label) text = text.split(`@${shown}`).join(`@${label}`);
  }
  return text
    .replace(/<@!?(\d+)>/g, (_, id: string) => `@${names.get(id) ?? "someone"}`)
    .replace(/<a?:(\w+):\d+>/g, ":$1:")
    .replace(/<#\d+>/g, "#channel")
    .replace(/<@&\d+>/g, "@role")
    .trim();
}

/**
 * Keep only the fields this module reads. Attachments, embeds and reactions make up most of an
 * export's size, so dropping them keeps a 400k-message channel within a normal heap; the opt-in
 * media fields keep only IDs and names.
 * @param raw - One message as exported.
 * @param options - Which optional fields to keep.
 * @param people - people.json, loaded once per file rather than per message.
 * @returns The slimmed message.
 */
function slimMessage(
  raw: DceMessage,
  options: DceParserOptions,
  people: Map<string, Person>,
): DceMessage {
  const attachments = options.keepAttachments
    ? raw.attachments?.map((a) => ({ url: a.url, fileName: a.fileName }))
    : undefined;
  const embeds = options.keepAttachments
    ? ((raw as { embeds?: RawEmbed[] }).embeds ?? []).flatMap((e) => slimEmbed(e) ?? [])
    : undefined;
  const stickers = options.keepMedia
    ? raw.stickers?.map((s) => ({ id: s.id, name: s.name, format: s.format }))
    : undefined;
  const reactions = options.keepMedia
    ? raw.reactions?.map((r) => ({
        emoji: { id: r.emoji.id ?? "", name: r.emoji.name },
        users: (r.users ?? []).map((u) => ({ id: u.id })),
      }))
    : undefined;
  const inlineEmojis = options.keepMedia
    ? raw.inlineEmojis?.filter((e) => e.id).map((e) => ({ id: e.id, name: e.name }))
    : undefined;
  return {
    ...(attachments?.length ? { attachments } : {}),
    ...(embeds?.length ? { embeds } : {}),
    ...(stickers?.length ? { stickers } : {}),
    ...(reactions?.length ? { reactions } : {}),
    ...(inlineEmojis?.length ? { inlineEmojis } : {}),
    id: raw.id,
    type: raw.type,
    timestamp: raw.timestamp,
    content: raw.content,
    // Named by label from here on, so every reader of an export sees the names the bot uses
    author: {
      id: raw.author.id,
      name: people.get(raw.author.id)?.label ?? raw.author.name,
      nickname: raw.author.nickname,
      isBot: raw.author.isBot,
    },
    mentions: raw.mentions?.map((m) => ({
      id: m.id,
      name: people.get(m.id)?.label ?? m.name,
      nickname: m.nickname,
      isBot: m.isBot,
    })),
    reference: raw.reference?.messageId ? { messageId: raw.reference.messageId } : null,
  };
}

/**
 * Incremental reader for one DiscordChatExporter JSON file, fed as text chunks. A busy channel's
 * export passes 1 GB, beyond V8's longest string (~512M chars), so JSON.parse can't take it whole.
 * It tracks depth and string state per character (strings are skipped whole, so braces in text
 * never count) and parses each object directly inside the root "messages" array, plus the root
 * "channel" object, on its own. Other root keys are skipped. Attachments, embeds, stickers and
 * reactions are dropped unless {@link DceParserOptions} asks for them.
 */
export class DceExportParser {
  /** people.json, read once per file so 400k messages don't each check it for changes. */
  private readonly people = loadPeople();

  /**
   * Set what each message keeps.
   * @param options - Which optional fields each message keeps.
   */
  constructor(private readonly options: DceParserOptions = {}) {}

  private readonly messages: DceMessage[] = [];
  private depth = 0;
  private inString = false;
  private escaped = false;
  /** Text of the string being read, kept only at depth 1 where it may be a root key. */
  private keyText: string | null = null;
  private lastKey = "";
  private inMessages = false;
  /** Text of the message object being cut out; null between messages. */
  private pending: string | null = null;
  private seenMessages = false;
  /** Text of the root "channel" object while it is being read. */
  private channelText: string | null = null;
  private channel: DceExport["channel"];

  /**
   * Feed the next piece of the file.
   * @param chunk - Text that continues from the previous chunk.
   */
  push(chunk: string): void {
    let start = 0;
    for (let i = 0; i < chunk.length; i++) {
      const c = chunk.charCodeAt(i);
      if (this.inString) {
        if (this.escaped) this.escaped = false;
        else if (c === 0x5c) this.escaped = true;
        else if (c === 0x22) {
          this.inString = false;
          if (this.keyText !== null) {
            this.keyText += chunk.slice(start, i);
            this.lastKey = this.keyText;
            this.keyText = null;
          }
        }
        continue;
      }
      if (c === 0x22) {
        this.inString = true;
        if (this.depth === 1) {
          this.keyText = "";
          start = i + 1;
        }
      } else if (c === 0x7b || c === 0x5b) {
        // { or [
        if (this.depth === 1 && c === 0x5b && this.lastKey === "messages") {
          this.inMessages = true;
          this.seenMessages = true;
        } else if (this.depth === 1 && c === 0x7b && this.lastKey === "channel") {
          this.channelText = "";
          start = i;
        } else if (this.inMessages && this.depth === 2 && c === 0x7b) {
          this.pending = "";
          start = i;
        }
        this.depth++;
      } else if (c === 0x7d || c === 0x5d) {
        // } or ]
        this.depth--;
        if (this.pending !== null && this.depth === 2) {
          const text = this.pending + chunk.slice(start, i + 1);
          this.pending = null;
          this.messages.push(
            slimMessage(JSON.parse(text) as DceMessage, this.options, this.people),
          );
        } else if (this.channelText !== null && this.depth === 1) {
          const raw = JSON.parse(this.channelText + chunk.slice(start, i + 1)) as {
            id?: unknown;
            name?: unknown;
          };
          this.channelText = null;
          this.channel = {
            id: typeof raw.id === "string" ? raw.id : undefined,
            name: typeof raw.name === "string" ? raw.name : undefined,
          };
        } else if (this.inMessages && this.depth === 1) {
          this.inMessages = false;
        }
      }
    }
    if (this.channelText !== null) this.channelText += chunk.slice(start);
    if (this.pending !== null) this.pending += chunk.slice(start);
    if (this.keyText !== null) this.keyText += chunk.slice(start);
  }

  /**
   * Finish reading.
   * @returns The export's messages.
   * @throws {Error} When the input had no messages array or ended partway through.
   */
  finish(): DceExport {
    if (!this.seenMessages) throw new Error("not a DiscordChatExporter export (no messages)");
    if (this.depth !== 0 || this.inString) throw new Error("export ends partway through");
    return { channel: this.channel, messages: this.messages };
  }
}

/**
 * Find the person's user ID from an ID or a name. A name matches a username or nickname,
 * ignoring case, and must point at exactly one ID.
 * @param exports - Parsed export files.
 * @param who - User ID or name.
 * @returns The ID and the name to attribute replies to (their username).
 * @throws {Error} When nobody matches, or a name matches several people.
 */
export function resolveTarget(exports: DceExport[], who: string): { id: string; name: string } {
  const byId = new Map<string, { username: string; names: Set<string> }>();
  for (const { author } of exports.flatMap((e) => e.messages)) {
    const entry = byId.get(author.id) ?? { username: author.name, names: new Set<string>() };
    entry.names.add(author.name.toLowerCase());
    entry.names.add(displayName(author).toLowerCase());
    byId.set(author.id, entry);
  }
  const wanted = who.trim().toLowerCase();
  const ids = byId.has(who.trim())
    ? [who.trim()]
    : [...byId].filter(([, entry]) => entry.names.has(wanted)).map(([id]) => id);
  if (ids.length === 0) throw new Error(`Nobody called "${who}" posts in the export`);
  if (ids.length > 1) {
    throw new Error(
      `"${who}" matches several people (${ids.join(", ")}); pass the user ID instead`,
    );
  }
  const id = ids[0]!;
  return { id, name: byId.get(id)!.username };
}

/**
 * Whether a message mentions a bot.
 * @param m - A message.
 * @returns True when one of its mentions is a bot.
 */
function mentionsBot(m: DceMessage): boolean {
  return m.mentions?.some((u) => u.isBot) ?? false;
}

/**
 * Build the person's exchanges from one channel. Messages of theirs under `burstGapMs` apart form
 * one reply, joined with newlines. Context is the message the burst replied to, else up to
 * `maxContext` messages from others just before it, within `contextWindowMs` and after their own
 * previous message. Other bot messages are skipped; a link bot's repost marked `from @Name` counts
 * as that person's. A burst aimed at a bot (replying to one, mentioning one, or answering a
 * message that mentions one) is dropped: what people say to a bot, test lines included, isn't
 * how they talk to friends. Empty, link-only or over-limit bursts are dropped too.
 * @param channel - One parsed export file.
 * @param targetId - The person's user ID.
 * @param options - Grouping and filter limits.
 * @returns Exchanges in channel order.
 */
export function buildExchanges(
  channel: DceExport,
  targetId: string,
  options: ExchangeOptions = DEFAULT_EXCHANGE_OPTIONS,
): TimedExchange[] {
  const people = new Map<string, DceMessage["author"]>();
  for (const m of channel.messages) {
    if (m.author.isBot) continue;
    people.set(m.author.name.toLowerCase(), m.author);
    people.set(displayName(m.author).toLowerCase(), m.author);
  }
  const messages = channel.messages
    .filter((m) => CHAT_TYPES.has(m.type))
    .map((m) => {
      const text = cleanContent(m);
      const relay = m.author.isBot ? RELAY_RE.exec(text) : null;
      if (!relay) return { ...m, at: Date.parse(m.timestamp), text };
      // A name no current member uses (renamed since, or left) still reads as a person
      const name = relay[1]!.trim();
      const author = people.get(name.toLowerCase()) ?? { id: `relay:${name}`, name, isBot: false };
      return { ...m, author, at: Date.parse(m.timestamp), text: relay[2]!.trim() };
    })
    .sort((a, b) => a.at - b.at);
  const byId = new Map(messages.map((m) => [m.id, m]));
  // Capped to what the bot shows (EXAMPLE_CONTEXT_MAX_CHARS in characterService), so the
  // embedding matches the text the model sees. A cut through an emoji would leave half of it,
  // which provider APIs reject as invalid JSON, so a split pair loses its stray half
  const line = (m: (typeof messages)[number]): ExampleLine => ({
    name: m.author.name,
    text: m.text.slice(0, options.maxContextChars).replace(/[\uD800-\uDBFF]$/, ""),
  });

  const out: TimedExchange[] = [];
  let i = 0;
  while (i < messages.length) {
    const first = messages[i]!;
    if (first.author.id !== targetId) {
      i++;
      continue;
    }
    const burst = [first];
    while (
      i + burst.length < messages.length &&
      messages[i + burst.length]!.author.id === targetId &&
      messages[i + burst.length]!.at - burst[burst.length - 1]!.at < options.burstGapMs
    ) {
      burst.push(messages[i + burst.length]!);
    }

    let context: ExampleLine[] = [];
    const replied = first.reference?.messageId ? byId.get(first.reference.messageId) : undefined;
    const viaReply = replied !== undefined && replied.author.id !== targetId;
    const before = messages[i - 1];
    const answered = viaReply
      ? replied
      : before &&
          before.author.id !== targetId &&
          !before.author.isBot &&
          first.at - before.at <= options.contextWindowMs
        ? before
        : undefined;
    if (replied && replied.author.id !== targetId && replied.text) {
      context = [line(replied)];
    } else {
      for (let j = i - 1; j >= 0 && context.length < options.maxContext; j--) {
        const prev = messages[j]!;
        if (prev.author.id === targetId || first.at - prev.at > options.contextWindowMs) break;
        if (prev.text && !prev.author.isBot) context.unshift(line(prev));
      }
    }

    const reply = burst
      .map((m) => m.text)
      .filter(Boolean)
      .join("\n");
    const withoutLinks = reply.replace(URL_RE, "").trim();
    const toBot =
      (replied !== undefined && replied.author.isBot) ||
      burst.some(mentionsBot) ||
      (answered !== undefined && mentionsBot(answered));
    if (
      !toBot &&
      withoutLinks.length >= options.minReplyChars &&
      reply.length <= options.maxReplyChars &&
      !first.author.isBot
    ) {
      out.push({
        context,
        reply,
        at: burst[burst.length - 1]!.at,
        viaReply,
        answersPicture: answered !== undefined && hasPicture(answered),
      });
    }
    i += burst.length;
  }
  return out;
}

/**
 * Build exchanges across every channel, drop exact duplicate replies (keeping the newest),
 * and keep the `max` most recent.
 * @param exports - Parsed export files.
 * @param targetId - The person's user ID.
 * @param max - Most exchanges to keep.
 * @param options - Grouping and filter limits.
 * @returns Exchanges, newest first.
 */
export function collectExchanges(
  exports: DceExport[],
  targetId: string,
  max: number,
  options: ExchangeOptions = DEFAULT_EXCHANGE_OPTIONS,
): TimedExchange[] {
  const all = exports
    .flatMap((e) => buildExchanges(e, targetId, options))
    .sort((a, b) => b.at - a.at);
  const seen = new Set<string>();
  const unique = all.filter((ex) => {
    const key = ex.reply.toLowerCase();
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
  return unique.slice(0, max);
}

/**
 * The latest of some message IDs. Snowflakes grow with time but exceed 2^53, so they are
 * compared as BigInts; comparing them as strings breaks when lengths differ.
 * @param ids - Message IDs.
 * @returns The newest ID, or undefined for none.
 */
export function newestId(ids: Iterable<string>): string | undefined {
  let best: string | undefined;
  for (const id of ids) if (best === undefined || BigInt(id) > BigInt(best)) best = id;
  return best;
}

/**
 * The text embedded for one exchange, in the same "Name: text" shape as the reply-time query.
 * @param exchange - The exchange.
 * @param cloneName - Name the reply is attributed to.
 * @returns The text.
 */
export function exchangeText(exchange: ExampleExchange, cloneName: string): string {
  return [
    ...exchange.context.map((l) => `${l.name}: ${l.text}`),
    `${cloneName}: ${exchange.reply}`,
  ].join("\n");
}

/**
 * What each per-reply habit looks like in a reply, read the same way by {@link typingStats}, the
 * builder's swearing shares and the bot's running counts of what it sent, so they measure one
 * thing. Swearing leaves out slurs, which are measured apart, and mild words ("damn", "hell"):
 * someone who says only those doesn't swear the way a model told to swear would.
 */
const HABIT_RE = {
  comma: /,/,
  question: /\?/,
  emoji: /\p{Extended_Pictographic}|:\w+:/u,
  laugh: /\b(?:ha){2,}h?\b|\blol+\b|\blmf?ao+\b/i,
  multiLine: /\n/,
  swear:
    /\b(?:\w*fuck\w*|\w*shit\w*|f(?:uc|c)?king?|(?:dumb|fat|bad|jack|lard|bitch|gay|smart)?ass(?:es|holes?)?|arse(?:s|holes?)?|bitch\w*|cunts?|cocks?|dick(?:s|heads?)?|puss(?:y|ies)|piss(?:ed|es|ing)?|bastards?|wank\w*|twats?|pricks?|bollocks|whores?|sluts?|wtf|tf|stfu|gtfo|omfg|mf(?:s|ers?)?)\b/i,
} as const;

/** A habit counted per reply; see {@link HABIT_RE}. */
export type ReplyHabit = keyof typeof HABIT_RE;

/**
 * Whether a reply shows a habit. Links are stripped first: a URL's commas and "?" query
 * strings aren't typing habits.
 * @param reply - The reply text.
 * @param habit - The habit.
 * @returns True when the reply has it.
 */
export function replyHas(reply: string, habit: ReplyHabit): boolean {
  return HABIT_RE[habit].test(reply.replace(URL_RE, ""));
}

/**
 * Whether a reply is shouted: two or more letters, all of them capitals, links and custom
 * :emote: names aside, as names are not typing. Caseless scripts have neither case, so a reply
 * needs two capitals to count. Read the same way by {@link typingStats} and the bot's counts.
 * @param reply - The reply text.
 * @returns True when it is all capitals.
 */
export function isAllCaps(reply: string): boolean {
  const typed = reply.replace(URL_RE, "").replace(/:\w+:/g, "");
  return !/\p{Ll}/u.test(typed) && (typed.match(/\p{Lu}/gu)?.length ?? 0) >= 2;
}

/**
 * Typing habits measured over the person's replies: real rates for the bot to match, since
 * examples alone don't stop it writing longer, wordier and more emoji-heavy replies than the
 * person does. The fields after `apology` are optional so a persona file without them loads.
 */
export interface TypingStats {
  lines: number;
  replies: number;
  /** Share of lines with letters that have no capital letter. */
  lowercase: number;
  /** Share of lines ending in a single full stop. */
  trailingPeriod: number;
  /** Share of lines with an em or en dash. */
  dashes: number;
  medianReplyChars: number;
  /** Reply length that 9 in 10 replies stay under. */
  p90ReplyChars: number;
  /** Share of replies that run to more than one line (a burst). */
  multiLine: number;
  /** Share of replies with a comma. */
  comma: number;
  /** Share of replies with a question mark. */
  question: number;
  /** Share of replies with an emoji or a custom :emote:. */
  emoji: number;
  /** Share of replies that laugh in text ("haha", "lol", "lmao"). */
  laugh: number;
  /** Share of replies opening with a letter whose first letter is a capital. */
  capitalStart: number;
  /** Share of replies with a curly quote or apostrophe, which phone keyboards add. */
  curly: number;
  /**
   * Of the replies with a quote mark or apostrophe, the share using a curly one: how often their
   * keyboard curls the quotes they do type, separate from how often they type any.
   */
  curlyOfQuoted: number;
  /**
   * Of the replies holding two or more sentences, the share split across lines rather than run
   * together on one: someone who sends bursts splits most, the model almost none.
   */
  splitOfMulti: number;
  /** Share of replies that apologise ("sorry", "my bad"). */
  apology: number;
  /** Nine cut points of reply length in characters, from {@link deciles}. */
  lengthDeciles?: number[];
  /** Median lines in a reply that runs to more than one; 0 when none does. */
  medianLinesPerMulti?: number;
  /** Line count that 9 in 10 multi-line replies stay under; 0 when none runs to more than one. */
  p90LinesPerMulti?: number;
  /** Share of replies with two or more letters, all of them capitals. */
  allCaps?: number;
  /** Share of replies with a letter typed three or more times running ("soooo"). */
  stretched?: number;
  /** Share of replies with a run of two or more "!" or "?" marks. */
  repeatedMarks?: number;
}

/**
 * Measure typing habits over the replies.
 * @param exchanges - The person's exchanges.
 * @returns The line and reply shares, and reply lengths.
 */
export function typingStats(exchanges: readonly ExampleExchange[]): TypingStats {
  const lines = exchanges.flatMap((ex) => ex.reply.split("\n")).filter((l) => /\p{L}/u.test(l));
  const share = (test: (l: string) => boolean): number =>
    lines.length ? lines.filter(test).length / lines.length : 0;
  // Links are stripped first: a URL's commas and "?" query strings aren't typing habits
  const replies = exchanges.map((ex) => ex.reply.replace(URL_RE, ""));
  const replyShare = (re: RegExp): number =>
    replies.length ? replies.filter((r) => re.test(r)).length / replies.length : 0;
  const habitShare = (habit: ReplyHabit): number => replyShare(HABIT_RE[habit]);
  const openers = replies.map((r) => r.trimStart()).filter((r) => /^\p{L}/u.test(r));
  const lengths = exchanges.map((ex) => ex.reply.length).sort((a, b) => a - b);
  const unEmoted = replies.map((r) => r.replace(/:\w+:/g, ""));
  const multiLines = exchanges
    .map((ex) => ex.reply.split("\n").filter((l) => l.trim()).length)
    .filter((n) => n > 1)
    .sort((a, b) => a - b);
  return {
    lines: lines.length,
    replies: replies.length,
    lowercase: share((l) => l.replace(URL_RE, "") === l.replace(URL_RE, "").toLowerCase()),
    trailingPeriod: share((l) => /(?<!\.)\.\s*$/.test(l)),
    dashes: share((l) => /[–—]/.test(l)),
    medianReplyChars: lengths[Math.floor(lengths.length / 2)] ?? 0,
    p90ReplyChars: lengths[Math.floor(lengths.length * 0.9)] ?? 0,
    multiLine: habitShare("multiLine"),
    comma: habitShare("comma"),
    question: habitShare("question"),
    emoji: habitShare("emoji"),
    laugh: habitShare("laugh"),
    capitalStart: openers.length
      ? openers.filter((r) => /^\p{Lu}/u.test(r)).length / openers.length
      : 0,
    curly: replyShare(/[‘’“”]/),
    curlyOfQuoted: (() => {
      const quoted = replies.filter((r) => /['"‘’“”]/.test(r));
      return quoted.length ? quoted.filter((r) => /[‘’“”]/.test(r)).length / quoted.length : 0;
    })(),
    splitOfMulti: (() => {
      const lettered = (r: string): number => r.split("\n").filter((l) => /\p{L}/u.test(l)).length;
      const split = replies.filter((r) => lettered(r) > 1).length;
      // search, not test: the pattern is global, and test would carry lastIndex between calls
      const joined = replies.filter(
        (r) => lettered(r) === 1 && r.search(INLINE_SENTENCE_BREAK_RE) >= 0,
      ).length;
      return split + joined ? split / (split + joined) : 0;
    })(),
    apology: replyShare(/\bsorry\b|\bmy bad\b|\bapologi[sz]e/i),
    lengthDeciles: deciles(lengths),
    medianLinesPerMulti: multiLines[Math.floor(multiLines.length / 2)] ?? 0,
    p90LinesPerMulti: multiLines[Math.floor(multiLines.length * 0.9)] ?? 0,
    allCaps: replies.length ? replies.filter(isAllCaps).length / replies.length : 0,
    // The backreference with the i flag counts "sOoO" as one letter repeated
    stretched: replies.length
      ? unEmoted.filter((r) => /(\p{L})\1{2,}/iu.test(r)).length / replies.length
      : 0,
    repeatedMarks: replyShare(/[!?]{2,}/),
  };
}
