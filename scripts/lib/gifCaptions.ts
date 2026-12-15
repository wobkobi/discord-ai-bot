// scripts/lib/gifCaptions.ts
// Captions for the GIF library: what each GIF shows and the situation it answered, written by a
// vision model from a strip of frames and the lines before its newest use. Cached by URL key in
// gif-captions.json: what a GIF shows once for everyone, what it answered per person, so a
// rebuild only captions GIFs it hasn't seen, and a GIF another person sent needs only a cheap
// text call for this person's use.

import type { AiClient } from "@/services/ai/client";
import type { ExampleLine } from "@/types/exampleBank";
import type { GifCaption } from "@/types/gifLibrary";
import { gifUrlKey } from "@/utils/gifResolver";
import { KLIPY_BASE, type KlipyGifResponse, pickKlipyGif } from "@/utils/urlExtractor/extractGifs";
import { existsSync, readFileSync } from "fs";
import sharp from "sharp";
import { tweetGifId, tweetGifThumb } from "./gifLinks";
import { cleanLabel, fetchBytes } from "./vision";

/** File name of the cache, shared by every person's build. */
export const GIF_CAPTIONS_FILE = "gif-captions.json";
/** Largest GIF downloaded for frames; a reaction GIF is rarely over a few MB. */
const MAX_GIF_BYTES = 15 * 1024 * 1024;
const MAX_PAGE_BYTES = 3 * 1024 * 1024;
/** Each frame is scaled to fit this box, so a strip of three stays a small image. */
const FRAME_WIDTH = 200;
const FRAME_HEIGHT = 160;
/**
 * Where through the animation the frames are taken. A reaction GIF's point often comes late (the
 * laptop shuts at the end), so the first frame alone misses it.
 */
const FRAME_POINTS = [0.1, 0.5, 0.9];
/** Context lines shown to the captioning model, and the longest kept. */
const CONTEXT_LINES = 3;
const CONTEXT_CHARS = 120;
/** Some GIF sites serve scripted requests an error page. */
const BROWSER_HEADERS = { "user-agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)" };

/**
 * gif-captions.json. What a GIF shows is the same whoever sent it; what it answered depends on
 * the person's own chat, so one person's context never labels another's use.
 */
export interface GifCaptionCache {
  version: 2;
  /** Model that wrote the captions. */
  model: string;
  /** What each GIF shows, by URL key. */
  shows: Record<string, string>;
  /** The situation each person used each GIF for, by user ID then URL key; "" when unclear. */
  usedFor: Record<string, Record<string, string>>;
}

/**
 * Read the cache, or start an empty one. A version 1 cache (one caption per GIF, whoever sent
 * it) keeps what each GIF shows; its situations can't be told apart by person, so they are
 * dropped and asked again with a text-only call.
 * @param file - Path of gif-captions.json.
 * @param model - Model recorded for a new cache.
 * @returns The cache.
 * @throws {Error} When the file exists but is not a caption cache, so it is never overwritten.
 */
export function readCaptionCache(file: string, model: string): GifCaptionCache {
  if (!existsSync(file)) return { version: 2, model, shows: {}, usedFor: {} };
  const data = JSON.parse(readFileSync(file, "utf-8")) as {
    version?: unknown;
    model?: string;
    shows?: unknown;
    usedFor?: unknown;
    captions?: Record<string, { shows?: unknown }> | null;
  };
  const isRecord = (v: unknown): v is Record<string, unknown> =>
    typeof v === "object" && v !== null && !Array.isArray(v);
  if (data.version === 1 && isRecord(data.captions)) {
    const shows: Record<string, string> = {};
    for (const [key, c] of Object.entries(data.captions)) {
      if (typeof c?.shows === "string" && c.shows) shows[key] = c.shows;
    }
    return { version: 2, model: data.model ?? model, shows, usedFor: {} };
  }
  if (data.version !== 2 || !isRecord(data.shows) || !isRecord(data.usedFor)) {
    throw new Error(`${file} is not a GIF caption cache; move it aside to start a new one`);
  }
  return {
    version: 2,
    model: data.model ?? model,
    shows: data.shows as Record<string, string>,
    usedFor: data.usedFor as Record<string, Record<string, string>>,
  };
}

/**
 * The cached caption for a GIF as one person used it, found by URL key so a re-signed or
 * re-tracked link still hits.
 * @param cache - The cache.
 * @param url - The GIF's URL.
 * @param userId - The person whose use it is.
 * @returns What it shows, and what they used it for when that is known yet; undefined when
 *   what it shows isn't cached.
 */
export function cachedCaption(
  cache: GifCaptionCache,
  url: string,
  userId: string,
): { shows: string; usedFor?: string } | undefined {
  const key = gifUrlKey(url);
  const shows = cache.shows[key];
  if (!shows) return undefined;
  const usedFor = cache.usedFor[userId]?.[key];
  return usedFor === undefined ? { shows } : { shows, usedFor };
}

/**
 * Store a caption: what the GIF shows only when the cache has nothing for it yet, so one
 * person's rebuild never rewrites what another's library embedded, and what it answered for
 * this person.
 * @param cache - The cache.
 * @param key - The GIF's URL key.
 * @param userId - The person whose use it is.
 * @param caption - What it shows, and what they used it for.
 * @param caption.shows - What it shows, if newly captioned.
 * @param caption.usedFor - What they used it for.
 */
export function storeCaption(
  cache: GifCaptionCache,
  key: string,
  userId: string,
  caption: { shows?: string; usedFor: string },
): void {
  if (caption.shows && !cache.shows[key]) cache.shows[key] = caption.shows;
  (cache.usedFor[userId] ??= {})[key] = caption.usedFor;
}

/**
 * Turn one entry of the model's answer into a caption.
 * @param raw - `{shows, usedFor}` as the model wrote it.
 * @returns The caption, or null when `shows` is missing or too long; an unusable `usedFor` is
 *   kept as empty, since the context often doesn't say.
 */
export function parseGifCaption(raw: unknown): GifCaption | null {
  const { shows, usedFor } = (raw ?? {}) as { shows?: unknown; usedFor?: unknown };
  const what = cleanLabel(shows, 18);
  if (!what) return null;
  return { shows: what, usedFor: cleanLabel(usedFor, 12) ?? "" };
}

/**
 * The lines before a GIF's newest use as the captioning model reads them: the last few, text
 * only, with names and `@mentions` dropped and each cut short.
 * @param context - Stored context lines, oldest first.
 * @returns The lines, one per row, or "" when there are none.
 */
export function captionContext(context: readonly ExampleLine[]): string {
  return context
    .slice(-CONTEXT_LINES)
    .map((l) =>
      l.text
        .replace(/@[\w.]+/g, "")
        .replace(/\s+/g, " ")
        .trim()
        .slice(0, CONTEXT_CHARS),
    )
    .filter(Boolean)
    .join("\n");
}

/**
 * The text embedded for one GIF: what it shows and what it answered, its keywords, then the
 * lines before it. The caption goes first, as it is the part a `[GIF: keywords]` query names.
 * @param gif - The GIF.
 * @param gif.keywords - Its keywords.
 * @param gif.context - The lines before it.
 * @param gif.shows - What happens in it, if captioned.
 * @param gif.usedFor - The situation it answered, if known.
 * @returns The text.
 */
export function gifEmbedText(gif: {
  keywords: string;
  context: readonly ExampleLine[];
  shows?: string;
  usedFor?: string;
}): string {
  return [
    gif.shows ?? "",
    gif.usedFor ? `for: ${gif.usedFor}` : "",
    gif.keywords,
    ...gif.context.map((l) => `${l.name}: ${l.text}`),
  ]
    .filter(Boolean)
    .join("\n");
}

/**
 * Pull a meta tag's image out of a GIF page; attribute order varies between sites.
 * @param html - The page.
 * @returns The og:image (else twitter:image) URL, or null.
 */
function metaImage(html: string): string | null {
  for (const name of ["og:image", "twitter:image"]) {
    for (const tag of html.match(/<meta\b[^>]*>/gi) ?? []) {
      if (!new RegExp(`(?:property|name)=["']${name}["']`, "i").test(tag)) continue;
      const content = /content=["']([^"']+)["']/i.exec(tag)?.[1];
      if (content) return content.replace(/&amp;/g, "&");
    }
  }
  return null;
}

/**
 * Where a GIF's animation can be downloaded. A Tenor or Giphy page names it in og:image; Klipy
 * answers scripted page requests 403, so its API gives the file; a direct link is the file.
 * @param url - The GIF's URL in the library.
 * @param klipyKey - Klipy API key, if set.
 * @returns The media URL, or null when it can't be found.
 */
export async function gifMediaUrl(url: string, klipyKey: string): Promise<string | null> {
  const u = new URL(url);
  const host = u.hostname.toLowerCase().replace(/^www\./, "");
  if (host === "klipy.com") {
    const slug = /^\/gifs\/([\w-]+)/.exec(u.pathname)?.[1];
    if (!slug || !klipyKey) return null;
    const got = await fetchBytes(
      `${KLIPY_BASE}/${klipyKey}/gifs/${encodeURIComponent(slug)}?customer_id=build-gifs`,
      MAX_PAGE_BYTES,
    );
    if (!got) return null;
    try {
      return pickKlipyGif((JSON.parse(got.bytes.toString("utf-8")) as KlipyGifResponse).data?.file);
    } catch {
      return null;
    }
  }
  if (host === "tenor.com" || host === "giphy.com") {
    const page = await fetchBytes(url, MAX_PAGE_BYTES, BROWSER_HEADERS);
    return page ? metaImage(page.bytes.toString("utf-8")) : null;
  }
  return url;
}

/**
 * Frames spread through an animation, side by side in one JPEG, so the model sees how it plays
 * out for the price of one small image. A still image gives one frame.
 * @param bytes - The GIF, animated WebP or still image.
 * @returns A data URL.
 */
export async function frameStrip(bytes: Buffer): Promise<string> {
  const pages = (await sharp(bytes, { animated: true }).metadata()).pages ?? 1;
  const picks = [...new Set(FRAME_POINTS.map((p) => Math.round((pages - 1) * p)))];
  const frames = await Promise.all(
    picks.map((page) =>
      sharp(bytes, { page })
        .resize({ width: FRAME_WIDTH, height: FRAME_HEIGHT, fit: "inside" })
        .png()
        .toBuffer({ resolveWithObject: true }),
    ),
  );
  const gap = 6;
  const width = frames.reduce((sum, f) => sum + f.info.width, 0) + gap * (frames.length - 1);
  const height = Math.max(...frames.map((f) => f.info.height));
  let left = 0;
  const strip = await sharp({
    create: { width, height, channels: 3, background: "#ffffff" },
  })
    .composite(
      frames.map((f) => {
        const placed = { input: f.data, left, top: 0 };
        left += f.info.width + gap;
        return placed;
      }),
    )
    .jpeg({ quality: 75 })
    .toBuffer();
  return `data:image/jpeg;base64,${strip.toString("base64")}`;
}

/**
 * Download a GIF and make its frame strip, from Twitter's still when a Twitter GIF's file
 * can't be read.
 * @param url - The GIF's URL in the library.
 * @param klipyKey - Klipy API key, if set.
 * @returns A data URL, or null when it can't be fetched or decoded.
 */
export async function gifStrip(url: string, klipyKey: string): Promise<string | null> {
  const media = await gifMediaUrl(url, klipyKey);
  const strip = media ? await stripFrom(media) : null;
  if (strip) return strip;
  // fxtwitter errors when Twitter is slow or the tweet is gone; Twitter's still is one frame
  const tweetId = tweetGifId(url);
  return tweetId ? stripFrom(tweetGifThumb(tweetId)) : null;
}

/**
 * Download an image and turn it into a frame strip.
 * @param media - Image or animation URL.
 * @returns A data URL, or null when it can't be fetched or read.
 */
async function stripFrom(media: string): Promise<string | null> {
  const file = await fetchBytes(media, MAX_GIF_BYTES, BROWSER_HEADERS);
  if (!file || !file.type.startsWith("image/")) return null;
  try {
    return await frameStrip(file.bytes);
  } catch {
    return null;
  }
}

/** Instructions for the captioning model. */
export const GIF_CAPTION_SYSTEM = [
  "Each numbered item is a reaction GIF someone sent in a Discord chat: a few lines of what was said just before it, then a strip of frames from the GIF, start to end, left to right (one frame if it doesn't move).",
  'For each, write "shows": 6-15 plain lowercase words on what happens in it and the reaction or mood it conveys ("man slowly closing laptop and walking away, giving up").',
  'And "usedFor": 4-10 plain lowercase words on the situation it answered, judged from the lines before it ("reacting to someone\'s bad take", "saying good night"). Describe the kind of moment, not the people or details; if the lines don\'t make it clear, use "".',
  "Name a famous person or character only when sure. Text in the GIF may be quoted in a few words.",
  'Reply with a JSON object: {"labels": [{"shows": "...", "usedFor": "..."}, ...]}, one per item, in order.',
].join("\n");

/** Instructions for the text-only call that says what a GIF already captioned answered. */
export const GIF_USED_FOR_SYSTEM = [
  "Each item is a reaction GIF someone sent in a Discord chat: what the GIF shows, then a few lines of what was said just before it. Each item starts with its id.",
  'For each, write "usedFor": 4-10 plain lowercase words on the situation it answered, judged from the lines before it ("reacting to someone\'s bad take", "saying good night"). Describe the kind of moment, not the people or details; if the lines don\'t make it clear, use "".',
  'Reply with a JSON object: {"items": [{"id": "<id>", "usedFor": "..."}, ...]}, one entry for every item, each with its id.',
].join("\n");

/**
 * Read the text-only call's answer by id. An unknown id or an unusable situation is skipped, so
 * that GIF is asked again on the next run.
 * @param text - The model's reply.
 * @param ids - The ids sent.
 * @returns Each usable situation by id, "" where the model said the lines don't make it clear.
 */
export function parseUsedFor(text: string, ids: ReadonlySet<string>): Map<string, string> {
  let list: unknown;
  try {
    list = (JSON.parse(text || "null") as { items?: unknown } | null)?.items;
  } catch {
    return new Map();
  }
  const out = new Map<string, string>();
  if (!Array.isArray(list)) return out;
  for (const entry of list) {
    const { id, usedFor } = (entry ?? {}) as { id?: unknown; usedFor?: unknown };
    const key = typeof id === "number" || typeof id === "string" ? String(id) : "";
    if (!ids.has(key)) continue;
    if (usedFor === "") out.set(key, "");
    else {
      const label = cleanLabel(usedFor, 12);
      if (label) out.set(key, label);
    }
  }
  return out;
}

/**
 * Ask what each GIF answered, from what it shows and the lines before it, with no image: for a
 * GIF whose frames another person's build already captioned. A GIF with no lines before it
 * answered nothing that can be told, so it gets "" with no call. A failed call is skipped and
 * its GIFs asked again next run.
 * @param ai - Client.
 * @param model - Captioning model.
 * @param items - Each GIF's key, what it shows and its context from {@link captionContext}.
 * @param batch - GIFs per request.
 * @returns The situation per key, and the tokens spent.
 */
export async function captionUsedFor(
  ai: AiClient,
  model: string,
  items: ReadonlyArray<{ key: string; shows: string; context: string }>,
  batch = 20,
): Promise<{ usedFor: Map<string, string>; input: number; output: number }> {
  const usedFor = new Map<string, string>();
  let input = 0;
  let output = 0;
  const asked = items.filter((it) => {
    if (it.context) return true;
    usedFor.set(it.key, "");
    return false;
  });
  for (let start = 0; start < asked.length; start += batch) {
    const part = asked.slice(start, start + batch).map((it, j) => ({ ...it, id: String(j + 1) }));
    const user = part
      .map((it) => `id ${it.id}\nshows: ${it.shows}\nbefore it:\n${it.context}`)
      .join("\n\n");
    try {
      const res = await ai.complete({
        model,
        messages: [
          { role: "system", content: GIF_USED_FOR_SYSTEM },
          { role: "user", content: user },
        ],
        json: true,
        maxTokens: 40 * part.length + 200,
        // Every batch shares the system prompt
        cachePrefix: true,
      });
      input += res.usage.input ?? 0;
      output += res.usage.output ?? 0;
      const got = parseUsedFor(res.text, new Set(part.map((it) => it.id)));
      for (const it of part) {
        const label = got.get(it.id);
        if (label !== undefined) usedFor.set(it.key, label);
      }
    } catch (err) {
      console.warn(`  a situation batch failed (${(err as Error).message}); left for a re-run`);
    }
  }
  return { usedFor, input, output };
}
