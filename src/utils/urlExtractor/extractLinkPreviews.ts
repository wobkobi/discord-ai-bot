// src/utils/urlExtractor/extractLinkPreviews.ts
// Reads the previews Discord builds for links into Blocks. They cover any site, and the fixed-up
// tweet links (fixupx, vxtwitter) that no lookup of the bot's own can read.

import type { Block } from "@/types/block";
import { stripQuery } from "@/utils/discordHelpers";
import logger from "@/utils/logger";
import { fetchedImageBlocks } from "@/utils/urlExtractor/extractInlineImages";
import { linkKey, postId } from "@/utils/urlExtractor/patterns";
import { plainPreview } from "@/utils/urlExtractor/previewText";
import type { Embed, Message } from "discord.js";
import { setTimeout as sleep } from "timers/promises";

/** Opens every text block that says what a link or GIF shows, so it is not read as the speaker's. */
const PREVIEW_LABEL = "[link preview]";

/** The labels this file and the social lookups put on what a link holds. */
const PREVIEW_TEXT_RE = /^\[(?:link preview|tweet|video title|GIF)\]\s*/;

/** Longest preview text: a whole tweet, or the start of an article's summary. */
const PREVIEW_MAX_CHARS = 400;

/** Most previews read from one message, and most pictures over all of them. */
const MAX_PREVIEWS = 4;

/** How long Discord usually needs to add a preview to a new message. */
const PREVIEW_WAIT_MS = 1_500;

/** Past this age a message has every preview it will get. */
const PREVIEW_DUE_MS = 10_000;

/**
 * Links no preview is needed for: pictures, GIF sites, tweets and YouTube, which are read without
 * one, and video files and Discord's own links, which never get words.
 */
const READ_ELSEWHERE_RE =
  /\.(?:png|jpe?g|webp|gif|mp4|mov|webm)(?:\?|$)|\/\/(?:[\w-]+\.)*(?:giphy\.com|klipy\.com|twitter\.com|x\.com|youtube\.com|youtu\.be|discord\.com\/channels)\//i;

/**
 * Links in a message that Discord previews; one in angle brackets has its preview turned off.
 * @param content - Message text.
 * @returns The links, in order.
 */
function previewedLinks(content: string): string[] {
  return content.match(/(?<!<)https?:\/\/[^\s<>]+/gi) ?? [];
}

/**
 * A link's address without the parts that vary between a link and its preview.
 * @param link - Absolute URL.
 * @returns Host and path, lower-cased, such as "example.com/a".
 */
function bareAddress(link: string): string {
  return stripQuery(link)
    .replace(/^https?:\/\/(?:www\.)?/i, "")
    .replace(/\/+$/, "")
    .toLowerCase();
}

/**
 * The link a preview belongs to: the same tweet or video, since a fixed-up tweet link previews as
 * the tweet on x.com and a short video link as the full one, else the same address, else the
 * message's only link.
 * @param embed - The preview.
 * @param links - The message's links.
 * @returns The link, or undefined when it can't be told.
 */
function linkOf(embed: Embed, links: readonly string[]): string | undefined {
  const { url } = embed;
  const post = url ? postId(url) : undefined;
  const same = post
    ? links.find((l) => postId(l) === post)
    : url && links.find((l) => bareAddress(l) === bareAddress(url));
  return same || (links.length === 1 ? links[0] : undefined);
}

/**
 * What a preview says, on one line: who posted it, its title and its text. A video's description
 * is mostly its channel's own links, so only its title and channel are kept.
 * @param embed - The preview.
 * @returns The text, empty when the preview is only a picture.
 */
function previewText(embed: Embed): string {
  const video = embed.data.video !== undefined && embed.provider?.name === "YouTube";
  const parts = [embed.author?.name, embed.title, video ? undefined : embed.description];
  return [...new Set(parts.map((part) => plainPreview(part ?? "")).filter(Boolean))]
    .join(": ")
    .slice(0, PREVIEW_MAX_CHARS)
    .toWellFormed();
}

/**
 * Wait once for Discord to add previews to a message just sent, when it has a link nothing else
 * can read. The fetch fails when a link-fixing bot has deleted the message, which costs nothing.
 * @param message - The message.
 * @param links - Its links.
 * @returns The previews there are.
 */
async function previewsOf(message: Message, links: readonly string[]): Promise<readonly Embed[]> {
  // The /ask stand-in has no previews and no time
  const embeds = message.embeds ?? [];
  const unread = links.some((l) => !READ_ELSEWHERE_RE.test(l));
  if (embeds.length || !unread || !(Date.now() - message.createdTimestamp < PREVIEW_DUE_MS)) {
    return embeds;
  }
  await sleep(PREVIEW_WAIT_MS);
  try {
    return (await message.fetch()).embeds;
  } catch (err) {
    logger.warn(`[extractLinkPreviews] Could not re-read ${message.id} for its preview:`, err);
    return [];
  }
}

/**
 * Add what Discord's previews show: a labelled line of text and, for a model with vision, the
 * picture. A link already read as a picture or GIF is left alone. Pictures are downloaded
 * together through the guarded fetch, and one that won't load is left out.
 * @param message - The message; its previews are waited for once if it is new.
 * @param blocks - Array to append Blocks.
 * @param seen - Set of image URL keys already included.
 * @param skip - Links already read; those a preview covers are added.
 * @param allow - Whether pictures may be added.
 * @param loadImage - Downloads a picture as blocks, or gives null; swappable for tests.
 */
export async function extractLinkPreviews(
  message: Message,
  blocks: Block[],
  seen: ReadonlySet<string>,
  skip: Set<string>,
  allow: boolean,
  loadImage: (url: string) => Promise<Block[] | null> = fetchedImageBlocks,
): Promise<void> {
  const links = previewedLinks(message.content);
  const embeds = await previewsOf(message, links);
  const unread = embeds.slice(0, MAX_PREVIEWS).flatMap((embed) => {
    const link = linkOf(embed, links);
    const read = link && (seen.has(stripQuery(link)) || skip.has(linkKey(link)));
    return read ? [] : [{ embed, link }];
  });
  const pictures = await Promise.all(
    unread.map(({ embed }) => {
      const asset = embed.image ?? embed.thumbnail;
      return allow && asset ? loadImage(asset.proxyURL ?? asset.url) : Promise.resolve(null);
    }),
  );
  for (const [i, { embed, link }] of unread.entries()) {
    const picture = pictures[i];
    const gif = (embed.data as { type?: string }).type === "gifv";
    const text = previewText(embed);
    // A GIF site's preview often has no words, and its one frame needs saying for what it is
    if (gif) blocks.push({ type: "text", text: `[GIF] ${text || "one frame of it"}` });
    else if (text) blocks.push({ type: "text", text: `${PREVIEW_LABEL} ${text}` });
    if (picture) blocks.push(...picture);
    // A picture alone leaves the words of a tweet or video to the social lookups
    const enough = text || gif || (picture && link && !READ_ELSEWHERE_RE.test(link));
    if (link && enough) skip.add(linkKey(link));
  }
}

/**
 * What the links in some blocks are about, for matching the persona's topics.
 * @param blocks - Extracted blocks.
 * @returns The preview texts without their labels.
 */
export function previewTexts(blocks: readonly Block[]): string[] {
  return blocks.flatMap((b) =>
    b.type === "text" && PREVIEW_TEXT_RE.test(b.text) ? [b.text.replace(PREVIEW_TEXT_RE, "")] : [],
  );
}
