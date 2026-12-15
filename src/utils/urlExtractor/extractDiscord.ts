// src/utils/urlExtractor/extractDiscord.ts
// Captures Discord stickers and attachments, converting them into prompt Blocks.

import { Block } from "@/types/block";
import { stripQuery } from "@/utils/discordHelpers";
import logger from "@/utils/logger";
import { animatedImageBlocks } from "@/utils/urlExtractor/extractInlineImages";
import { Message, StickerFormatType } from "discord.js";

/** Abort attachment downloads that take longer than this. */
const FETCH_TIMEOUT_MS = 10_000;

/** Largest PDF attachment the bot will download and embed as base64. */
const MAX_PDF_BYTES = 8 * 1024 * 1024;

/** Largest text attachment the bot will download (truncated further after reading). */
const MAX_TEXT_BYTES = 2 * 1024 * 1024;

/**
 * Image types vision models broadly accept. Anything else (SVG, HEIC, TIFF, BMP, AVIF) sent as
 * an image fails the whole request on most providers, so it is described in text instead.
 */
const VISION_IMAGE_TYPES = new Set(["image/png", "image/jpeg", "image/webp", "image/gif"]);

/**
 * Sticker formats served as images. APNG stickers are valid PNGs (the model sees the first
 * frame); Lottie stickers are JSON animations with a .json URL and cannot be sent as images.
 */
const IMAGE_STICKER_FORMATS = new Set([
  StickerFormatType.PNG,
  StickerFormatType.APNG,
  StickerFormatType.GIF,
]);

/**
 * Captures Discord stickers as a name note plus the image, so the model knows which sticker
 * it is looking at; Lottie stickers cannot be sent as images and get the note alone.
 * @param message - The incoming Discord.js Message.
 * @param blocks - Array to append Block objects.
 * @param seen - Set of image URL keys already processed.
 */
export function extractStickers(message: Message, blocks: Block[], seen: Set<string>): void {
  for (const sticker of message.stickers.values()) {
    blocks.push({ type: "text", text: `[sticker: ${sticker.name}]` });
    if (IMAGE_STICKER_FORMATS.has(sticker.format)) {
      blocks.push({ type: "image_url", image_url: { url: sticker.url } });
    }
    seen.add(stripQuery(sticker.url));
  }
}

/**
 * Processes message attachments, embedding or skipping based on type: PNG/JPEG/WebP/GIF
 * images become image_url blocks (an animated GIF or WebP its frame strip, with a note) and
 * other image types a text note, PDFs become base64
 * file blocks, text becomes code blocks (truncated at 8000 chars).
 * @param message - The incoming Discord.js Message.
 * @param blocks - Array to append Block objects.
 * @param seen - Set of URL keys already processed.
 */
export async function extractAttachments(
  message: Message,
  blocks: Block[],
  seen: Set<string>,
): Promise<void> {
  for (const att of message.attachments.values()) {
    const url = att.url;
    const key = stripQuery(url);
    const ct = att.contentType ?? "application/octet-stream";
    const name = att.name ?? "file";
    // Discord can append parameters ("text/plain; charset=utf-8"); compare the bare type
    const mime = ct.split(";")[0]?.trim().toLowerCase() ?? "";

    if (VISION_IMAGE_TYPES.has(mime)) {
      const strip =
        mime === "image/gif" || mime === "image/webp" ? await animatedImageBlocks(url) : null;
      blocks.push(...(strip ?? [{ type: "image_url" as const, image_url: { url } }]));
      seen.add(key);
    } else if (mime.startsWith("image/")) {
      blocks.push({ type: "text", text: `[attachment: ${name} (type not supported)]` });
      seen.add(key);
    } else if (mime === "application/pdf") {
      // Discord reports attachment size up front; skip before downloading, not after
      if (att.size > MAX_PDF_BYTES) {
        logger.warn(`[extractDiscord] Skipping oversized PDF ${name} (${att.size} bytes)`);
        seen.add(key);
        continue;
      }
      try {
        const res = await fetch(url, { signal: AbortSignal.timeout(FETCH_TIMEOUT_MS) });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const b64 = Buffer.from(await res.arrayBuffer()).toString("base64");
        blocks.push({
          type: "file",
          file: { filename: name, file_data: `data:${mime};base64,${b64}` },
        });
        seen.add(key);
      } catch (err) {
        logger.warn(`[extractDiscord] Failed to embed PDF ${url}:`, err);
      }
    } else if (mime.startsWith("text/")) {
      if (att.size > MAX_TEXT_BYTES) {
        logger.warn(
          `[extractDiscord] Skipping oversized text attachment ${name} (${att.size} bytes)`,
        );
        seen.add(key);
        continue;
      }
      try {
        const res = await fetch(url, { signal: AbortSignal.timeout(FETCH_TIMEOUT_MS) });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        let txt = await res.text();
        if (txt.length > 8000) txt = txt.slice(0, 8000) + "... [truncated]";
        const ext = name.split(".").pop() ?? "txt";
        // Labelled so the file reads as an attachment, not as the speaker's own words
        blocks.push({ type: "text", text: `[file: ${name}]\n\`\`\`${ext}\n${txt}\n\`\`\`` });
        seen.add(key);
      } catch (err) {
        logger.warn(`[extractDiscord] Failed to embed text ${url}:`, err);
      }
    } else {
      seen.add(key);
    }
  }
}
