// src/utils/urlExtractor/extractInlineImages.ts
// Scans message content for direct image URLs and inlines or references them as Blocks.

import { Block } from "@/types/block";
import { stripQuery } from "@/utils/discordHelpers";
import { animatedBlocks } from "@/utils/frameStrip";
import logger from "@/utils/logger";
import { isPrivateHost, readBodyCapped, safeFetch } from "@/utils/urlExtractor/safeFetch";
import { Message } from "discord.js";

export { isPrivateAddress, isPrivateHost } from "@/utils/urlExtractor/safeFetch";

/**
 * Hosts whose image URLs are passed to the model directly instead of being downloaded
 * and inlined. Giphy shards across numbered CDN hosts (media1.giphy.com, media2...), so
 * the digits must be matched rather than a fixed hostname; Klipy serves everything from a
 * single static host.
 */
const TRUSTED_IMAGE_HOST_RE = /^(?:cdn\.discordapp\.com|static\.klipy\.com|media\d*\.giphy\.com)$/i;

/** Largest untrusted image the bot will download and inline as base64. */
const MAX_INLINE_IMAGE_BYTES = 8 * 1024 * 1024;

/** Abort untrusted image downloads (redirect and body read included) after this long. */
const FETCH_TIMEOUT_MS = 10_000;

/**
 * Identify an image by its leading bytes, limited to the formats vision models broadly accept
 * (PNG, JPEG, WebP, GIF). The server's Content-Type is not trusted: a .png URL can serve
 * SVG or HTML, and sending a mislabelled data URL makes the provider reject the whole request.
 * @param buf - Downloaded body.
 * @returns The MIME type to put in the data URL, or null for anything else.
 */
function sniffImageType(buf: Buffer): string | null {
  if (buf.subarray(0, 8).equals(Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]))) {
    return "image/png";
  }
  if (buf[0] === 0xff && buf[1] === 0xd8 && buf[2] === 0xff) return "image/jpeg";
  const head = buf.subarray(0, 12).toString("latin1");
  if (head.startsWith("GIF87a") || head.startsWith("GIF89a")) return "image/gif";
  if (head.startsWith("RIFF") && head.slice(8, 12) === "WEBP") return "image/webp";
  return null;
}

/**
 * Download an image through the SSRF-guarded fetch, within the size and time caps.
 * @param url - Public image URL.
 * @returns The bytes and their sniffed type, one vision models accept.
 * @throws {Error} When the fetch fails, the body is over the cap, or the format is unsupported.
 */
async function downloadImage(url: string): Promise<{ bytes: Buffer; type: string }> {
  const res = await safeFetch(url, { timeoutMs: FETCH_TIMEOUT_MS });
  if (!res.ok) {
    await res.body?.cancel();
    throw new Error(`HTTP ${res.status}`);
  }
  const declared = Number(res.headers.get("content-length") || 0);
  if (declared > MAX_INLINE_IMAGE_BYTES) {
    await res.body?.cancel();
    throw new Error(`Too large: ${declared} bytes`);
  }
  const bytes = await readBodyCapped(res, MAX_INLINE_IMAGE_BYTES);
  const type = sniffImageType(bytes);
  if (!type)
    throw new Error(`Unsupported format (content-type ${res.headers.get("content-type")})`);
  return { bytes, type };
}

/**
 * Whether a URL's path ends in .gif or .webp, the formats that can be animated.
 * @param url - Image URL.
 * @returns True for a .gif or .webp path.
 */
export function mayBeAnimated(url: string): boolean {
  try {
    return /\.(?:gif|webp)$/i.test(new URL(url).pathname);
  } catch {
    return false;
  }
}

/**
 * Blocks for downloaded image bytes: the frame strip with its note when the image is an
 * animated GIF or WebP, else the image as a data URL.
 * @param bytes - The image.
 * @param type - Its sniffed type.
 * @returns The blocks.
 */
async function downloadedBlocks(bytes: Buffer, type: string): Promise<Block[]> {
  const strip = type === "image/gif" || type === "image/webp" ? await animatedBlocks(bytes) : null;
  return (
    strip ?? [
      { type: "image_url", image_url: { url: `data:${type};base64,${bytes.toString("base64")}` } },
    ]
  );
}

/**
 * Download an image and give it as blocks, for a URL nobody typed as an image link.
 * @param url - The image URL.
 * @returns The blocks, or null when it can't be loaded or read.
 */
export async function fetchedImageBlocks(url: string): Promise<Block[] | null> {
  try {
    const { bytes, type } = await downloadImage(url);
    return await downloadedBlocks(bytes, type);
  } catch (err) {
    logger.warn(`[extractInlineImages] Could not load preview image ${stripQuery(url)}:`, err);
    return null;
  }
}

/**
 * Download a GIF or WebP the model would otherwise be handed by URL and, when it is animated,
 * give its frame strip with a note; whole, the model reads only one frame. Goes through the
 * guarded fetch with the usual caps, even for a trusted host.
 * @param url - The image URL.
 * @returns The note and strip blocks, or null for a still image or any failure, so the caller
 *   sends the image as before.
 */
export async function animatedImageBlocks(url: string): Promise<Block[] | null> {
  try {
    const { bytes, type } = await downloadImage(url);
    if (type !== "image/gif" && type !== "image/webp") return null;
    return await animatedBlocks(bytes);
  } catch (err) {
    logger.warn(
      `[extractInlineImages] Could not read ${stripQuery(url)} as frames; sending it whole:`,
      err,
    );
    return null;
  }
}

/**
 * Extracts inline images from message text, embedding trusted hosts directly and inlining
 * others as base64. Untrusted downloads go through {@link safeFetch}, so they are capped in
 * size, time-limited, and blocked from private network addresses, including via DNS or a
 * redirect. A link that cannot be inlined becomes a text note rather than an image block. An
 * animated GIF or WebP, trusted host or not, goes as its frame strip.
 * @param message - The incoming Discord.js Message.
 * @param blocks - Array to append image_url Blocks.
 * @param seen - Set of URL keys already included.
 * @param allow - Whether inline image extraction is enabled.
 */
export async function extractInlineImages(
  message: Message,
  blocks: Block[],
  seen: Set<string>,
  allow: boolean,
): Promise<void> {
  if (!allow) return;

  const matches = message.content.match(/https?:\/\/\S+\.(?:png|jpe?g|webp|gif)(?:\?\S*)?/gi) || [];

  for (const rawUrl of matches) {
    const key = stripQuery(rawUrl);
    if (seen.has(key)) continue;
    let host: string;
    try {
      host = new URL(rawUrl).hostname;
    } catch {
      // Malformed match such as http://[x.png; skip it rather than failing the reply
      logger.warn(`[extractInlineImages] Skipping unparseable URL ${rawUrl}`);
      seen.add(key);
      continue;
    }

    if (TRUSTED_IMAGE_HOST_RE.test(host)) {
      const strip = mayBeAnimated(rawUrl) ? await animatedImageBlocks(rawUrl) : null;
      blocks.push(...(strip ?? [{ type: "image_url" as const, image_url: { url: rawUrl } }]));
    } else if (isPrivateHost(host)) {
      logger.warn(`[extractInlineImages] Blocked private-network URL ${rawUrl}`);
      seen.add(key);
      continue;
    } else {
      try {
        const { bytes, type } = await downloadImage(rawUrl);
        blocks.push(...(await downloadedBlocks(bytes, type)));
      } catch (err) {
        // Never fall back to the raw URL as an image: the provider fetches it itself, and one
        // unreachable or non-image URL fails the entire request
        blocks.push({ type: "text", text: `[image link that could not be loaded] ${rawUrl}` });
        logger.warn(`[extractInlineImages] Failed to inline ${rawUrl}:`, err);
      }
    }

    seen.add(key);
  }
}
