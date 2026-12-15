// src/services/mediaLabels.ts
// Labels for the server's custom emotes and stickers, read from media-labels.json beside the
// persona file, else in data/. A missing or unreadable file leaves the rosters as names only.

import { DATA_DIR } from "@/config/paths";
import { inlineLabel } from "@/services/promptFormat";
import type { MediaLabel, MediaLabelFile } from "@/types/mediaLabels";
import logger from "@/utils/logger";
import { existsSync, readFileSync } from "fs";
import path from "path";

/** File name of the labels, beside the persona file or in data/. */
export const MEDIA_LABELS_FILE = "media-labels.json";

/** Longest label kept; a vision model's caption runs a few words. */
const MAX_LABEL_CHARS = 80;

/** Labels by lower-cased name, one map per kind. */
export interface MediaLabels {
  emotes: Map<string, string>;
  stickers: Map<string, string>;
}

/**
 * Index a parsed label file by name. Several IDs can share a name (an emote deleted and
 * re-uploaded); the newest ID wins, as the live roster is likeliest to hold that one. Snowflakes
 * exceed 2^53, so they are compared as BigInts.
 * @param raw - Parsed JSON.
 * @returns The labels, or null when the shape is wrong.
 */
export function parseMediaLabels(raw: unknown): MediaLabels | null {
  const data = raw as Partial<MediaLabelFile> | null;
  if (!data || data.version !== 1 || typeof data.labels !== "object" || data.labels === null) {
    return null;
  }
  const out: MediaLabels = { emotes: new Map(), stickers: new Map() };
  const newest = new Map<string, bigint>();
  for (const [id, entry] of Object.entries(data.labels as Record<string, Partial<MediaLabel>>)) {
    if (!/^\d+$/.test(id) || typeof entry?.name !== "string" || typeof entry.label !== "string") {
      continue;
    }
    if (entry.kind !== "emote" && entry.kind !== "sticker") continue;
    // A caption describes an image anyone on the server could upload, text in it included
    const label = inlineLabel(entry.label, MAX_LABEL_CHARS);
    if (!label) continue;
    const key = `${entry.kind}:${entry.name.toLowerCase()}`;
    if ((newest.get(key) ?? -1n) > BigInt(id)) continue;
    newest.set(key, BigInt(id));
    (entry.kind === "emote" ? out.emotes : out.stickers).set(entry.name.toLowerCase(), label);
  }
  return out;
}

/**
 * Read the first label file found in the given folders.
 * @param dirs - Folders to look in, in order.
 * @returns The labels and the file they came from, or null when none is found or readable.
 */
export function loadMediaLabels(
  dirs: readonly string[],
): { labels: MediaLabels; file: string } | null {
  for (const dir of dirs) {
    const file = path.join(dir, MEDIA_LABELS_FILE);
    if (!existsSync(file)) continue;
    try {
      const labels = parseMediaLabels(JSON.parse(readFileSync(file, "utf-8")));
      if (labels) return { labels, file };
      logger.warn(`[mediaLabels] ${file} is not a media label file; using names only`);
    } catch (err) {
      logger.warn(`[mediaLabels] Could not read ${file}; using names only:`, err);
    }
    return null;
  }
  return null;
}

let cached: { key: string; labels: MediaLabels | null } | undefined;

/**
 * The labels beside the persona file, else in data/, loaded on first call and cached, a missing
 * file included. A rebuilt file is read only after a restart, which every deploy does.
 * @param personaFile - Path of the loaded persona file, or null when there is none.
 * @returns The labels, or null when there is no file.
 */
export function mediaLabelsFor(personaFile: string | null): MediaLabels | null {
  const dirs = [...(personaFile ? [path.dirname(personaFile)] : []), DATA_DIR];
  const key = dirs.join("|");
  if (cached?.key !== key) {
    const found = loadMediaLabels(dirs);
    if (found) {
      logger.info(
        `[mediaLabels] ${found.labels.emotes.size} emote and ${found.labels.stickers.size} sticker labels loaded from ${found.file}`,
      );
    }
    cached = { key, labels: found?.labels ?? null };
  }
  return cached.labels;
}

/**
 * A roster name with its label in brackets, when there is one.
 * @param name - Emote or sticker name as shown.
 * @param labels - The kind's labels by lower-cased name, if loaded.
 * @returns "name (label)", or the name alone.
 */
export function withLabel(name: string, labels: ReadonlyMap<string, string> | undefined): string {
  const bare = name.replace(/^:|:$/g, "");
  const label = labels?.get(bare.toLowerCase());
  return label ? `${name} (${label})` : name;
}
