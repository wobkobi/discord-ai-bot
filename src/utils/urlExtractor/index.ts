// src/utils/urlExtractor/index.ts
// Parses and normalises Discord message contents into structured prompt Blocks.

import { modelHasVision } from "@/config/botMode";
import { Block } from "@/types/block";
import { stripQuery } from "@/utils/discordHelpers";
import { getOptional } from "@/utils/env";
import { extractAttachments, extractStickers } from "@/utils/urlExtractor/extractDiscord";
import { extractGiphyGifs, extractKlipyGifs } from "@/utils/urlExtractor/extractGifs";
import { extractInlineImages } from "@/utils/urlExtractor/extractInlineImages";
import { extractLinkPreviews } from "@/utils/urlExtractor/extractLinkPreviews";
import { extractSocialEmbeds } from "@/utils/urlExtractor/extractSocialEmbeds";
import { IMAGE_EXT_RE, linkKey } from "@/utils/urlExtractor/patterns";
import { Message } from "discord.js";

export { IMAGE_EXT_RE };

/**
 * Extracts structured content Blocks and leftover URLs from a Discord message.
 * @param message - The incoming Discord.js Message object.
 * @returns An object containing `blocks` (prompt content Blocks) and `genericUrls` (unprocessed URLs).
 */
export async function extractInputs(
  message: Message,
): Promise<{ blocks: Block[]; genericUrls: string[] }> {
  const giphyKey = getOptional("GIPHY_API_KEY");
  const klipyKey = getOptional("KLIPY_API_KEY");
  const allowInline = modelHasVision();

  const blocks: Block[] = [];
  const seenImages = new Set<string>();
  const skipEmbeds = new Set<string>();

  extractStickers(message, blocks, seenImages);
  await extractAttachments(message, blocks, seenImages);
  await extractInlineImages(message, blocks, seenImages, allowInline);
  await extractGiphyGifs(message, blocks, seenImages, skipEmbeds, giphyKey, allowInline);
  await extractKlipyGifs(message, blocks, seenImages, skipEmbeds, klipyKey, allowInline);
  // Before the social lookups, which only read what no preview covered
  await extractLinkPreviews(message, blocks, seenImages, skipEmbeds, allowInline);
  await extractSocialEmbeds(message, blocks, skipEmbeds);

  const genericUrls = collectGenericUrls(message.content, seenImages, skipEmbeds);
  return { blocks, genericUrls };
}

/**
 * Filters out URLs that have already been processed as Blocks or should be skipped.
 * @param content - Raw message content string.
 * @param seen - Set of URLs already produced as Blocks.
 * @param skip - Set of URLs to deliberately omit.
 * @returns Array of leftover URL strings.
 */
function collectGenericUrls(content: string, seen: Set<string>, skip: Set<string>): string[] {
  const all = content.match(/https?:\/\/\S+/gi) || [];
  return all.filter((url) => !seen.has(stripQuery(url)) && !skip.has(linkKey(url)));
}
