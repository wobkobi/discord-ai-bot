// src/utils/urlExtractor/extractGifs.ts
// Fetches and embeds GIFs from Giphy and Klipy links into prompt Blocks.

import { Block } from "@/types/block";
import { stripQuery } from "@/utils/discordHelpers";
import logger from "@/utils/logger";
import { animatedImageBlocks, mayBeAnimated } from "@/utils/urlExtractor/extractInlineImages";
import { IMAGE_EXT_RE } from "@/utils/urlExtractor/patterns";
import { GiphyFetch } from "@giphy/js-fetch-api";
import { Message } from "discord.js";

/** Klipy is the GIF library Discord now uses; its API takes the key as a path segment. */
export const KLIPY_BASE = "https://api.klipy.com/api/v1";

/** Abort a Klipy lookup that hangs rather than stalling the whole reply. */
const KLIPY_FETCH_TIMEOUT_MS = 5_000;

/**
 * Size tiers to offer the model, best first. `md` leads because it is ample for vision
 * at a fraction of `hd`'s bytes; `hd` is only reached if the smaller tiers are absent.
 */
const KLIPY_TIERS = ["md", "sm", "hd", "xs"] as const;

/** Largest asset worth handing to the model. */
const KLIPY_MAX_BYTES = 8 * 1024 * 1024;

interface KlipyRendition {
  url?: string;
  size?: number;
}
export interface KlipyGifResponse {
  result?: boolean;
  data?: { file?: Partial<Record<(typeof KLIPY_TIERS)[number], { gif?: KlipyRendition }>> };
}

/**
 * Pick the best Klipy GIF rendition within the size budget.
 * @param file - The tiered asset map from a Klipy response.
 * @returns A direct GIF URL, or null when nothing suitable is present.
 */
export function pickKlipyGif(file: NonNullable<KlipyGifResponse["data"]>["file"]): string | null {
  if (!file) return null;
  for (const tier of KLIPY_TIERS) {
    const gif = file[tier]?.gif;
    if (gif?.url && (!gif.size || gif.size <= KLIPY_MAX_BYTES)) return gif.url;
  }
  return null;
}

/**
 * A GIF's blocks: its frame strip with a note when it is animated, else its URL as today.
 * @param url - Direct GIF URL from the API.
 * @returns The blocks.
 */
async function gifBlocks(url: string): Promise<Block[]> {
  const strip = mayBeAnimated(url) ? await animatedImageBlocks(url) : null;
  return strip ?? [{ type: "image_url", image_url: { url } }];
}

/**
 * Fetches and embeds Klipy GIFs linked in a Discord message. The slug in a
 * klipy.com/gifs/... URL is the API's lookup key, so links resolve exactly; an invented
 * or removed slug returns 404 and is skipped.
 * @param message - The Discord.js Message containing Klipy links.
 * @param blocks - Array to append image_url Blocks.
 * @param seen - Set of image URL keys already processed.
 * @param skip - Set of original links to skip in generic URLs.
 * @param apiKey - Klipy API key.
 * @param allow - Whether embedding is permitted.
 */
export async function extractKlipyGifs(
  message: Message,
  blocks: Block[],
  seen: Set<string>,
  skip: Set<string>,
  apiKey: string,
  allow: boolean,
): Promise<void> {
  if (!apiKey || !allow) return;
  const links = message.content.match(/https?:\/\/(?:www\.)?klipy\.com\/gifs\/\S+/gi) || [];
  const customerId = message.author?.id || "discord-bot";

  for (const link of links) {
    skip.add(stripQuery(link));
    const slug = /klipy\.com\/gifs\/([\w-]+)/i.exec(link)?.[1];
    if (!slug) continue;
    try {
      const res = await fetch(
        `${KLIPY_BASE}/${apiKey}/gifs/${encodeURIComponent(slug)}?customer_id=${encodeURIComponent(customerId)}`,
        { signal: AbortSignal.timeout(KLIPY_FETCH_TIMEOUT_MS) },
      );
      if (!res.ok) {
        logger.warn(`[extractGifs] Klipy lookup for ${link} returned HTTP ${res.status}`);
        continue;
      }
      const json = (await res.json()) as KlipyGifResponse;
      const url = pickKlipyGif(json.data?.file);
      if (url) {
        blocks.push(...(await gifBlocks(url)));
        seen.add(stripQuery(url));
      } else {
        logger.warn(`[extractGifs] No usable Klipy rendition for ${link}`);
      }
    } catch (err) {
      // Klipy carries the key in the request path, so errors quoting the URL leak it
      const msg = err instanceof Error ? err.message : String(err);
      logger.error(
        `[extractGifs] Klipy error for link ${link}: ${msg.split(apiKey).join("[redacted]")}`,
      );
    }
  }
}

/**
 * Give up on a Giphy lookup that hangs rather than stalling the whole reply. Extraction runs
 * under the per-thread lock, so a hung lookup would also hold up every later reply there.
 */
const GIPHY_FETCH_TIMEOUT_MS = 5_000;

/** Matches giphy.com/gifs/ page links, with or without a subdomain (www., media.). */
const GIPHY_PAGE_RE = /https?:\/\/(?:[\w-]+\.)?giphy\.com\/gifs\/\S+/gi;

/**
 * Pull the GIF ID out of a Giphy page link. The ID is the last dash-separated part of the
 * slug (giphy.com/gifs/happy-dance-abc123, or just giphy.com/gifs/abc123). The slug is cut
 * at the first `/`, `?` or `#` so trailing slashes and query strings are dropped, and the
 * ID keeps only its leading alphanumeric run so punctuation after a link in prose is shed.
 * @param link - A link matched by {@link GIPHY_PAGE_RE}.
 * @returns The GIF ID, or null when none can be read.
 */
export function giphyIdFromLink(link: string): string | null {
  const slug = /giphy\.com\/gifs\/([^/?#\s]+)/i.exec(link)?.[1];
  return (
    slug
      ?.split("-")
      .pop()
      ?.match(/^[A-Za-z0-9]+/)?.[0] ?? null
  );
}

/**
 * Fetches and embeds Giphy GIFs by parsing IDs from Discord message URLs.
 * @param message - The Discord.js Message containing Giphy links.
 * @param blocks - Array to append image_url Blocks.
 * @param seen - Set of image URL keys already processed.
 * @param skip - Set of original links to skip in generic URLs.
 * @param apiKey - Giphy API key.
 * @param allow - Whether embedding is permitted.
 */
export async function extractGiphyGifs(
  message: Message,
  blocks: Block[],
  seen: Set<string>,
  skip: Set<string>,
  apiKey: string,
  allow: boolean,
): Promise<void> {
  if (!apiKey || !allow) return;
  const gf = new GiphyFetch(apiKey);
  const links = message.content.match(GIPHY_PAGE_RE) || [];
  for (const link of links) {
    skip.add(stripQuery(link));
    const id = giphyIdFromLink(link);
    if (!id) continue;
    let timer: NodeJS.Timeout | undefined;
    try {
      // The SDK takes no abort signal, so a hung request is abandoned (it settles in the
      // background) rather than cancelled
      const timedOut = new Promise<never>((_, reject) => {
        timer = setTimeout(
          () => reject(new Error(`timed out after ${GIPHY_FETCH_TIMEOUT_MS}ms`)),
          GIPHY_FETCH_TIMEOUT_MS,
        );
      });
      const { data } = await Promise.race([gf.gif(id), timedOut]);
      const url = data.images.original.url;
      if (IMAGE_EXT_RE.test(url)) {
        blocks.push(...(await gifBlocks(url)));
        seen.add(stripQuery(url));
      }
    } catch (err) {
      logger.error(`[extractGifs] Giphy error for link ${link}`, err);
    } finally {
      clearTimeout(timer);
    }
  }
}
