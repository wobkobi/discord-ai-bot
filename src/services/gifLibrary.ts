// src/services/gifLibrary.ts
// The persona's GIF library: GIFs the cloned person really sent, read from persona-gifs.json
// beside the example bank. A `[GIF: keywords]` placeholder is matched against them by
// embedding, so the bot posts the person's own favourites before searching Giphy. The file is
// optional; without it every placeholder goes to Giphy.

import type { AiClient } from "@/services/ai/client";
import { embeddingSpec } from "@/services/exampleBank";
import { inlineLabel } from "@/services/promptFormat";
import type { GifLibraryFile } from "@/types/gifLibrary";
import { type GifSource, gifUrlKey } from "@/utils/gifResolver";
import logger from "@/utils/logger";
import { readFileSync } from "fs";
import path from "path";

/** File name of the library, in the same folder as the example bank. */
export const GIF_LIBRARY_FILE = "persona-gifs.json";

/**
 * Lowest cosine similarity between a placeholder's keywords and a stored GIF (its keywords plus
 * the lines before it) that counts as a match. To be tuned: on one library, unrelated GIFs
 * scored 0.35-0.42 and fitting ones 0.45-0.70. Too low posts an unrelated favourite; too high
 * sends everything to Giphy.
 */
export const GIF_MATCH_THRESHOLD = 0.45;

/** The pick is drawn from at most this many of the closest matches above the threshold. */
const PICK_FROM_TOP = 3;

/**
 * How far below the best match a candidate may score and still be drawn, so a weak third
 * place doesn't ride in on a strong first. Also to be tuned.
 */
const PICK_MARGIN = 0.04;

/** Cap on the query embedding call; a slow one costs the reply its library pick, not seconds. */
const QUERY_EMBED_TIMEOUT_MS = 3000;

/** Longest keywords or caption kept per GIF; both come from pages and images anyone can post. */
const MAX_GIF_TEXT_CHARS = 120;

/** One GIF as the bot uses it. */
export interface LibraryGif {
  url: string;
  keywords: string;
  uses: number;
  /** What happens in it; "" for a GIF built before captions or that couldn't be captioned. */
  shows: string;
  /** The situation it answered; "" when unknown. */
  usedFor: string;
}

/** A loaded library, with every vector packed into one row-major matrix. */
export interface GifLibrary {
  file: string;
  embeddingModel: string;
  dimensions: number;
  gifs: LibraryGif[];
  /** gifs.length rows of `dimensions` unit-length floats. */
  matrix: Float32Array;
  /** {@link gifUrlKey} of every URL, so a link the person sent is recognised in a reply. */
  keys: Set<string>;
}

/**
 * Where the library for an example bank lives.
 * @param examplesFile - Path of the persona's example bank.
 * @returns persona-gifs.json in the same folder.
 */
export function gifLibraryFile(examplesFile: string): string {
  return path.join(path.dirname(examplesFile), GIF_LIBRARY_FILE);
}

/**
 * Check the parsed file and pack its vectors. Every vector must decode to exactly `dimensions`
 * floats, or scores would read across row boundaries.
 * @param raw - Parsed JSON.
 * @param file - Path named in errors.
 * @returns The library.
 * @throws {Error} When the shape is wrong or a vector has the wrong length.
 */
export function parseGifLibrary(raw: unknown, file: string): GifLibrary {
  const data = raw as Partial<GifLibraryFile> | null;
  if (
    !data ||
    data.version !== 1 ||
    typeof data.embeddingModel !== "string" ||
    !Number.isInteger(data.dimensions) ||
    data.dimensions! <= 0 ||
    !Array.isArray(data.gifs)
  ) {
    throw new Error(`GIF library ${file} is not a version 1 library; rebuild it with build-gifs`);
  }
  const dims = data.dimensions!;
  const matrix = new Float32Array(data.gifs.length * dims);
  const gifs = data.gifs.map((gif, row): LibraryGif => {
    const bytes = Buffer.from(gif.vec ?? "", "base64");
    if (typeof gif.url !== "string" || !gif.url || bytes.byteLength !== dims * 4) {
      throw new Error(`GIF library ${file}: entry ${row} needs a URL and a full-length vector`);
    }
    // Copied out byte by byte: a Buffer's offset into its pool need not be 4-byte aligned
    for (let i = 0; i < dims; i++) matrix[row * dims + i] = bytes.readFloatLE(i * 4);
    return {
      url: gif.url,
      keywords:
        typeof gif.keywords === "string" ? inlineLabel(gif.keywords, MAX_GIF_TEXT_CHARS) : "",
      uses: Number.isFinite(gif.uses) && gif.uses > 0 ? gif.uses : 1,
      // Optional, so a library built before captions still loads
      shows: typeof gif.shows === "string" ? inlineLabel(gif.shows, MAX_GIF_TEXT_CHARS) : "",
      usedFor: typeof gif.usedFor === "string" ? inlineLabel(gif.usedFor, MAX_GIF_TEXT_CHARS) : "",
    };
  });
  return {
    file,
    embeddingModel: embeddingSpec(data.embeddingModel),
    dimensions: dims,
    gifs,
    matrix,
    keys: new Set(gifs.map((g) => gifUrlKey(g.url))),
  };
}

/**
 * Read a library file. It is optional, so a missing file is null; a broken one is logged and
 * also null, so the bot still runs and searches Giphy.
 * @param file - Path to persona-gifs.json.
 * @returns The library, or null when there is none to use.
 */
export function loadGifLibrary(file: string): GifLibrary | null {
  let text: string;
  try {
    text = readFileSync(file, "utf-8");
  } catch (err) {
    if ((err as NodeJS.ErrnoException).code !== "ENOENT") {
      logger.error(`[gifLibrary] Could not read ${file}; using Giphy only:`, err);
    }
    return null;
  }
  try {
    return parseGifLibrary(JSON.parse(text), file);
  } catch (err) {
    logger.error(`[gifLibrary] ${file} is unusable; using Giphy only:`, err);
    return null;
  }
}

let cached: { file: string; library: GifLibrary | null } | undefined;

/**
 * The library beside an example bank, loaded on first call and cached, a missing one included.
 * A rebuilt persona-gifs.json is read only after a restart, which every deploy does.
 * @param examplesFile - Path of the persona's example bank.
 * @returns The library, or null when there is none.
 */
export function gifLibraryFor(examplesFile: string): GifLibrary | null {
  const file = gifLibraryFile(examplesFile);
  if (cached?.file !== file) {
    const library = loadGifLibrary(file);
    if (library) logger.info(`🎞️ GIF library loaded: ${library.gifs.length} GIFs from ${file}`);
    cached = { file, library };
  }
  return cached.library;
}

/**
 * Choose a GIF for a query vector: among the closest {@link PICK_FROM_TOP} at or above
 * {@link GIF_MATCH_THRESHOLD} and within {@link PICK_MARGIN} of the best, at random weighted by
 * use count, so a favourite comes up most but not every time. A GIF sent lately is skipped.
 * @param library - The library.
 * @param query - Unit-length query vector.
 * @param rng - Random source in [0, 1), swappable for tests.
 * @param exclude - URLs of GIFs sent lately in the channel, matched by {@link gifUrlKey}.
 * @returns The GIF and its score, or null when nothing is close enough.
 */
export function selectGif(
  library: GifLibrary,
  query: Float32Array,
  rng: () => number = Math.random,
  exclude: ReadonlySet<string> = new Set(),
): { gif: LibraryGif; score: number } | null {
  const dims = library.dimensions;
  if (query.length !== dims) return null;
  const skip = new Set([...exclude].map(gifUrlKey));
  const close: Array<{ gif: LibraryGif; score: number }> = [];
  library.gifs.forEach((gif, row) => {
    if (skip.has(gifUrlKey(gif.url))) return;
    let score = 0;
    for (let i = 0; i < dims; i++) score += library.matrix[row * dims + i]! * query[i]!;
    if (score >= GIF_MATCH_THRESHOLD) close.push({ gif, score });
  });
  close.sort((a, b) => b.score - a.score);
  const best = close[0]?.score ?? 0;
  const top = close.slice(0, PICK_FROM_TOP).filter((c) => c.score >= best - PICK_MARGIN);
  let roll = rng() * top.reduce((sum, c) => sum + c.gif.uses, 0);
  for (const candidate of top) {
    roll -= candidate.gif.uses;
    if (roll < 0) return candidate;
  }
  return top.at(-1) ?? null;
}

/**
 * Embed a placeholder's keywords and pick one of the person's GIFs for them. An embedding
 * failure is a miss, so the placeholder falls back to Giphy.
 * @param library - The library.
 * @param query - Keywords from `[GIF: ...]`.
 * @param ai - Client for the embeddings call.
 * @param rng - Random source in [0, 1), swappable for tests.
 * @param timeoutMs - Longest the embedding call may take; the caller's GIF deadline caps it.
 * @param exclude - URLs of GIFs sent lately in the channel, left out.
 * @returns The GIF's URL, or null when nothing matches well enough.
 */
export async function pickFromLibrary(
  library: GifLibrary,
  query: string,
  ai: AiClient,
  rng: () => number = Math.random,
  timeoutMs = QUERY_EMBED_TIMEOUT_MS,
  exclude: ReadonlySet<string> = new Set(),
): Promise<string | null> {
  if (!query.trim() || !library.gifs.length) return null;
  let vec: Float32Array;
  try {
    const [got] = await ai.embed({
      model: library.embeddingModel,
      texts: [query],
      dimensions: library.dimensions,
      timeoutMs: Math.min(timeoutMs, QUERY_EMBED_TIMEOUT_MS),
      maxRetries: 0,
    });
    // A vector of another length would score against the wrong columns
    if (got?.length !== library.dimensions) return null;
    vec = got;
  } catch (err) {
    logger.warn("[gifLibrary] Query embedding failed; searching Giphy instead:", err);
    return null;
  }
  const hit = selectGif(library, vec, rng, exclude);
  if (hit) logger.info(`[gifLibrary] "${query}" > ${hit.gif.url} (${hit.score.toFixed(2)})`);
  return hit?.gif.url ?? null;
}

/**
 * The library as a source for the GIF resolvers.
 * @param library - The library.
 * @param ai - Client for the query embeddings.
 * @param exclude - URLs of GIFs sent lately in the channel, never picked again.
 * @returns A source that picks from the library and recognises its URLs.
 */
export function librarySource(
  library: GifLibrary,
  ai: AiClient,
  exclude: ReadonlySet<string> = new Set(),
): GifSource {
  return {
    pick: (query, timeoutMs) =>
      pickFromLibrary(library, query, ai, Math.random, timeoutMs, exclude),
    has: (url) => library.keys.has(gifUrlKey(url)),
  };
}

/**
 * The library's GIFs a sent reply carried, in order, for leaving them out of the next picks.
 * @param library - The library.
 * @param text - The reply as sent.
 * @returns Their URLs as written in the reply.
 */
export function libraryGifsIn(library: GifLibrary, text: string): string[] {
  return (text.match(/https?:\/\/[^\s<>]+/g) ?? []).filter((url) =>
    library.keys.has(gifUrlKey(url)),
  );
}

/** One favourite as the prompt names it. */
export interface FavouriteGif {
  /** Words for its placeholder: its keywords, else the start of its caption. */
  phrase: string;
  shows: string;
  usedFor: string;
}

/** Caption words used as a placeholder phrase for a GIF without keywords. */
const CAPTION_PHRASE_WORDS = 5;

/**
 * The person's most used GIFs, most used first, as placeholder phrases with their captions.
 * A GIF with neither keywords nor a caption is skipped, and a phrase is named once.
 * @param library - The library.
 * @param count - Most favourites to return.
 * @returns The favourites.
 */
export function favouriteGifs(library: GifLibrary, count = 10): FavouriteGif[] {
  const out: FavouriteGif[] = [];
  const seen = new Set<string>();
  for (const g of [...library.gifs].sort((a, b) => b.uses - a.uses)) {
    const phrase =
      g.keywords.trim() || g.shows.split(/\s+/).slice(0, CAPTION_PHRASE_WORDS).join(" ");
    if (!phrase || seen.has(phrase.toLowerCase())) continue;
    seen.add(phrase.toLowerCase());
    out.push({ phrase, shows: g.shows, usedFor: g.usedFor });
    if (out.length >= count) break;
  }
  return out;
}

/**
 * A prompt line naming the person's favourite GIFs as placeholders the model can copy, each
 * with what it shows and what they sent it for, so the model picks one that fits the moment
 * and the keywords it writes land on a GIF they really send.
 * @param library - The library.
 * @param count - Most favourites to name.
 * @returns The line, or null when no GIF has keywords or a caption.
 */
export function favouriteGifsLine(library: GifLibrary, count = 10): string | null {
  const favourites = favouriteGifs(library, count);
  if (!favourites.length) return null;
  const named = favourites.map((f) => {
    const about = [f.shows, f.usedFor ? `for: ${f.usedFor}` : ""].filter(Boolean).join("; ");
    return about ? `[GIF: ${f.phrase}] (${about})` : `[GIF: ${f.phrase}]`;
  });
  return `GIFs you often send, most used first: ${named.join(", ")}. When a GIF fits what was said, prefer one of these; only send one whose "for" matches the moment.`;
}
