// src/utils/urlExtractor/extractInlineImages.ts
// Scans message content for direct image URLs and inlines or references them as Blocks.

import { Block } from "@/types/block";
import { stripQuery } from "@/utils/discordHelpers";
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
 * Download an untrusted image through the SSRF-guarded fetch and return it as a data URL.
 * @param url - Public image URL.
 * @returns A base64 data URL in a format vision models accept.
 * @throws {Error} When the fetch fails, the body is over the cap, or the format is unsupported.
 */
async function inlineImage(url: string): Promise<string> {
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
  const buf = await readBodyCapped(res, MAX_INLINE_IMAGE_BYTES);
  const type = sniffImageType(buf);
  if (!type)
    throw new Error(`Unsupported format (content-type ${res.headers.get("content-type")})`);
  return `data:${type};base64,${buf.toString("base64")}`;
}

/**
 * Extracts inline images from message text, embedding trusted hosts directly and inlining
 * others as base64. Untrusted downloads go through {@link safeFetch}, so they are capped in
 * size, time-limited, and blocked from private network addresses, including via DNS or a
 * redirect. A link that cannot be inlined becomes a text note rather than an image block.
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
      blocks.push({ type: "image_url", image_url: { url: rawUrl } });
    } else if (isPrivateHost(host)) {
      logger.warn(`[extractInlineImages] Blocked private-network URL ${rawUrl}`);
      seen.add(key);
      continue;
    } else {
      try {
        blocks.push({ type: "image_url", image_url: { url: await inlineImage(rawUrl) } });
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
