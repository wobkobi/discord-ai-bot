// scripts/lib/gifUses.ts
// Finds every GIF one person sent in an export: GIF links, GIF attachments and the GIFs in tweet
// embeds, each with keywords and the lines before it. A link-fixer bot's repost (`from @Name`)
// counts as the named person's.

import type { ExampleLine } from "@/types/exampleBank";
import {
  CHAT_TYPES,
  cleanContent,
  RELAY_RE,
  type DceExport,
  type DceMessage,
} from "@/utils/dceExchanges";
import { slugToQuery } from "@/utils/gifResolver";
import {
  gifLinkKind,
  isGifAttachment,
  linksIn,
  MARKDOWN_LINK_RE,
  tweetGifId,
  tweetGifUrl,
  URL_RE,
} from "./gifLinks";

/** Lines kept before each GIF, matching the example bank's context. */
const MAX_CONTEXT = 3;
/** How far back a line still counts as what the GIF answered. */
const CONTEXT_WINDOW_MS = 10 * 60_000;
const MAX_CONTEXT_CHARS = 300;
/** Longest text kept as keywords when the GIF came with words of its own. */
const MAX_KEYWORD_CHARS = 100;

/**
 * Keywords carried in a GIF page's slug. A Giphy slug ends in an alphanumeric ID rather than a
 * number, so that segment is dropped by hand; a slug that is only an ID has no keywords.
 * @param url - A page link.
 * @returns Space-separated keywords, possibly empty.
 */
function pageKeywords(url: string): string {
  const u = new URL(url);
  const slug = u.pathname.replace(/\/+$/, "").split("/").at(-1) ?? "";
  // Exact host or a subdomain, so a host such as notgiphy.com does not match
  const host = u.hostname.toLowerCase();
  if (host === "giphy.com" || host.endsWith(".giphy.com")) {
    const parts = slug.split("-");
    return parts.length > 1 ? slugToQuery(parts.slice(0, -1).join("-")) : "";
  }
  return slugToQuery(slug);
}

/** File names that say nothing about the GIF. */
const GENERIC_FILE_RE = /^(?:image|unknown|tenor|giphy|gif|video|ezgif|img|untitled)\d*$/i;

/**
 * Keywords from an attachment's file name, when it names something.
 * @param fileName - Attachment file name.
 * @returns Space-separated keywords, possibly empty.
 */
function fileKeywords(fileName: string): string {
  const stem = fileName.replace(/\.[^.]+$/, "");
  if (GENERIC_FILE_RE.test(stem.replace(/[-_ ]/g, ""))) return "";
  return slugToQuery(stem.replace(/[_ .]+/g, "-"));
}

/**
 * The Twitter GIFs in a message: from its links and its embeds' media, which is the only place a
 * shared tweet's GIF appears. Each is written as {@link tweetGifUrl} and named once per message,
 * however many shapes of it the embeds carry. A tweet's photo or video has no GIF ID, so it adds
 * nothing. Embeds count on a link bot's relay too, as the bot reposts the person's tweet.
 * @param message - The message.
 * @param links - Links in its text.
 * @param said - The sender's own words, links removed; used as keywords before the tweet's text.
 * @returns One entry per GIF.
 */
export function tweetGifs(
  message: DceMessage,
  links: readonly string[],
  said: string,
): Array<{ url: string; keywords: string }> {
  const byId = new Map<string, string>();
  for (const url of links) {
    const id = tweetGifId(url);
    if (id && !byId.has(id)) byId.set(id, "");
  }
  for (const embed of message.embeds ?? []) {
    const text = (embed.description ?? "").replace(URL_RE, " ").replace(/\s+/g, " ").trim();
    for (const url of embed.urls) {
      const id = tweetGifId(url);
      if (id && !byId.get(id)) byId.set(id, text);
    }
  }
  return [...byId].map(([id, tweetText]) => ({
    url: tweetGifUrl(id),
    keywords: said || tweetText.slice(0, MAX_KEYWORD_CHARS).replace(/[\uD800-\uDBFF]$/, ""),
  }));
}

/** One sending of one GIF. */
export interface GifUse {
  url: string;
  keywords: string;
  context: ExampleLine[];
  at: number;
}

/** A chat message read in channel order, with a link bot's relay credited to the sharer. */
interface ChannelLine {
  message: DceMessage;
  authorId: string;
  name: string;
  isBot: boolean;
  text: string;
  at: number;
  /** True for a link bot's repost; its attachments are the bot's, not the person's. */
  relayed: boolean;
}

/**
 * Every GIF the person sent in one channel. Relays by a link-fixing bot (`from @Name`) count
 * as theirs when the name is one of theirs.
 * @param channel - One parsed export.
 * @param targetId - The person's user ID.
 * @param targetNames - Their usernames and nicknames, lower-cased.
 * @returns Each use, in channel order.
 */
export function channelGifUses(
  channel: DceExport,
  targetId: string,
  targetNames: ReadonlySet<string>,
): GifUse[] {
  const lines: ChannelLine[] = channel.messages
    .filter((m) => CHAT_TYPES.has(m.type))
    .map((m) => {
      const text = cleanContent(m);
      const relay = m.author.isBot ? RELAY_RE.exec(text) : null;
      const base = { message: m, at: Date.parse(m.timestamp), relayed: false };
      if (relay && targetNames.has(relay[1]!.trim().toLowerCase())) {
        return {
          ...base,
          authorId: targetId,
          name: m.author.name,
          isBot: false,
          text: relay[2]!.trim(),
          relayed: true,
        };
      }
      return {
        ...base,
        authorId: m.author.id,
        name: m.author.name,
        isBot: m.author.isBot === true,
        text,
      };
    })
    .sort((a, b) => a.at - b.at);

  const uses: GifUse[] = [];
  lines.forEach((line, i) => {
    if (line.authorId !== targetId) return;
    const text = line.text.replace(MARKDOWN_LINK_RE, "$2");
    const links = linksIn(line.text);
    const said = text.replace(URL_RE, " ").replace(/\s+/g, " ").trim().slice(0, MAX_KEYWORD_CHARS);
    const found = tweetGifs(line.message, links, said);
    for (const url of links) {
      const kind = gifLinkKind(url);
      if (kind && !tweetGifId(url)) {
        found.push({ url, keywords: (kind === "page" && pageKeywords(url)) || said });
      }
    }
    if (!line.relayed) {
      for (const a of line.message.attachments ?? []) {
        if (isGifAttachment(a)) {
          found.push({ url: a.url, keywords: said || fileKeywords(a.fileName) });
        }
      }
    }
    if (!found.length) return;

    const context: ExampleLine[] = [];
    for (let j = i - 1; j >= 0 && context.length < MAX_CONTEXT; j--) {
      const prev = lines[j]!;
      if (line.at - prev.at > CONTEXT_WINDOW_MS) break;
      const said = prev.text.replace(MARKDOWN_LINK_RE, "$1").replace(URL_RE, "").trim();
      if (prev.isBot || !said) continue;
      // A cut through an emoji would leave half of it, which the embeddings API rejects
      const cut = said.slice(0, MAX_CONTEXT_CHARS).replace(/[\uD800-\uDBFF]$/, "");
      context.unshift({ name: prev.name, text: cut });
    }
    for (const gif of found) uses.push({ ...gif, context, at: line.at });
  });
  return uses;
}
