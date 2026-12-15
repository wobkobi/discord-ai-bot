// scripts/build-media-labels.ts
// Labels every custom emote and sticker used in DiscordChatExporter JSON exports with a few words
// on what it shows, using a cheap vision model, so the bot knows what an emote whose name says
// nothing looks like. Writes media-labels.json into --out; copy it beside the persona file or
// into the bot's data/. Labels are cached by ID, so a re-run only labels new IDs. An image the CDN
// answers 404 or 410 for is recorded as unavailable and skipped from then on; any other failure
// (a timeout, a network error, a model call that fails) is tried again next run.
//
//   npx tsx --tsconfig scripts/tsconfig.json scripts/build-media-labels.ts --export <folder>
//     --out <folder> [--model <provider:model>] [--max-usd 1] [--dry-run]
// --dry-run counts what is new and prints the cost estimate without fetching or calling a model.

import { createAiClient } from "@/services/ai/client";
import { checkModelConfig } from "@/services/ai/providers";
import { MEDIA_LABELS_FILE } from "@/services/mediaLabels";
import type { MediaLabelFile } from "@/types/mediaLabels";
import { readExports } from "./lib/exportFiles";
import { fetchImage, type ImageFetch } from "./lib/imageFetch";
import { type MediaItem, mediaItems } from "./lib/mediaRates";
import { cleanLabel, DEFAULT_VISION_MODEL, labelImages, mapLimit, spendUsd } from "./lib/vision";

import { existsSync, mkdirSync, readFileSync, writeFileSync } from "fs";
import path from "path";
import { parseArgs } from "util";

/**
 * Rough tokens per item for the estimate before any call: a small image, its number and a
 * label's share of the answer. The real spend comes from the reported usage as it runs.
 */
const EST_IN_PER_ITEM = 120;
const EST_OUT_PER_ITEM = 12;
/** Images per request: big enough to spread the prompt, small enough to keep labels aligned. */
const BATCH = 16;
/** Pixel size asked of Discord's CDN: plenty to say what an emote shows, and few tokens. */
const IMAGE_SIZE = 96;
const MAX_IMAGE_BYTES = 2 * 1024 * 1024;
const FETCH_CONCURRENCY = 8;

const { values: args } = parseArgs({
  options: {
    export: { type: "string" },
    out: { type: "string" },
    model: { type: "string", default: DEFAULT_VISION_MODEL },
    "max-usd": { type: "string", default: "1" },
    "dry-run": { type: "boolean", default: false },
  },
});

/**
 * Where an item's image is fetched from. The .png form of an animated emote is its first frame,
 * which a vision model can read; Lottie stickers are vector animations with no image form.
 * @param item - The emote or sticker.
 * @returns The URL, or null when there is no image to label.
 */
function imageUrl(item: MediaItem): string | null {
  if (item.kind === "emote") {
    return `https://cdn.discordapp.com/emojis/${item.id}.png?size=${IMAGE_SIZE}`;
  }
  if (item.format?.toLowerCase() === "lottie") return null;
  return `https://media.discordapp.net/stickers/${item.id}.png?size=${IMAGE_SIZE}`;
}

/**
 * Fetch an item's image, so a deleted emote fails here rather than failing the whole model
 * request it would share.
 * @param item - The emote or sticker.
 * @returns The image, or why there is none; a Lottie sticker has no image form, so it is gone.
 */
async function itemImage(item: MediaItem): Promise<ImageFetch> {
  const url = imageUrl(item);
  return url ? fetchImage(url, MAX_IMAGE_BYTES) : { kind: "gone", status: 0 };
}

const SYSTEM = [
  "Each numbered image is a Discord custom emote or sticker.",
  'For each, write 2-6 plain lowercase words saying what it shows: who or what is in it and what they are doing or their expression ("frog with open mouth", "cat crying into phone", "man pointing and laughing").',
  "Describe only what is visible, never what it means, when to use it or how it feels to send. Name a famous character or person only when sure. Text in the image may be quoted in a word or two.",
  'Reply with a JSON object: {"labels": [...]}, one string per image, in order.',
].join("\n");

/**
 * Read the existing label file, or start a new one.
 * @param file - Path of media-labels.json.
 * @param model - Model recorded for a new file.
 * @returns The file's contents.
 * @throws {Error} When the file exists but is not a label file, so it is never overwritten.
 */
function readLabelFile(file: string, model: string): MediaLabelFile {
  if (!existsSync(file)) return { version: 1, model, labels: {}, unavailable: [] };
  const data = JSON.parse(readFileSync(file, "utf-8")) as Partial<MediaLabelFile>;
  if (data.version !== 1 || typeof data.labels !== "object" || data.labels === null) {
    throw new Error(`${file} is not a media label file; move it aside to start a new one`);
  }
  return {
    version: 1,
    model: data.model ?? model,
    labels: data.labels,
    unavailable: Array.isArray(data.unavailable) ? data.unavailable : [],
  };
}

void (async () => {
  if (!args.export || !args.out) {
    console.error(
      "Usage: npx tsx scripts/build-media-labels.ts --export <folder> --out <folder> [--model <provider:model>] [--max-usd 1] [--dry-run]",
    );
    process.exit(1);
  }
  const maxUsd = Number(args["max-usd"]);
  if (!(maxUsd > 0)) throw new Error("--max-usd must be a positive number");
  const model = args.model ?? DEFAULT_VISION_MODEL;
  const file = path.join(args.out, MEDIA_LABELS_FILE);
  const store = readLabelFile(file, model);
  const done = new Set([...Object.keys(store.labels), ...store.unavailable]);

  const all = mediaItems(await readExports(args.export, { keepMedia: true }));
  const fresh = all.filter((item) => !done.has(item.id));
  const emotes = fresh.filter((i) => i.kind === "emote").length;
  console.log(
    `${all.length} emotes and stickers in the export, ${fresh.length} not yet labelled (${emotes} emotes, ${fresh.length - emotes} stickers)`,
  );
  const estimate = spendUsd(fresh.length * EST_IN_PER_ITEM, fresh.length * EST_OUT_PER_ITEM);
  console.log(
    `Estimate with ${model} at gpt-6-luna list prices: about ${(fresh.length * EST_IN_PER_ITEM).toLocaleString()} input and ${(fresh.length * EST_OUT_PER_ITEM).toLocaleString()} output tokens, about US$${estimate.toFixed(3)} (cap US$${maxUsd})`,
  );
  if (args["dry-run"] || !fresh.length) return;
  checkModelConfig(model, "--model");

  console.log("Fetching images...");
  const images = await mapLimit(fresh, FETCH_CONCURRENCY, itemImage);
  const byId = new Map(fresh.map((item) => [item.id, item]));
  const ready = fresh.flatMap((item, i) => {
    const got = images[i]!;
    return got.kind === "image" ? [{ key: item.id, image: got.dataUrl }] : [];
  });
  const gone = fresh.filter((_, i) => images[i]!.kind === "gone");
  for (const item of gone) store.unavailable.push(item.id);
  const retry = images.flatMap((got) => (got.kind === "retry" ? [got.reason] : []));
  console.log(
    `${ready.length} fetched, ${gone.length} gone (404, 410 or no image form), ${retry.length} failed and left for the next run${retry.length ? ` (first: ${retry[0]})` : ""}`,
  );
  mkdirSync(args.out, { recursive: true });
  const save = (): void => writeFileSync(file, `${JSON.stringify(store, null, 2)}\n`);
  save();

  const spent = await labelImages({
    ai: createAiClient(),
    model,
    system: SYSTEM,
    items: ready,
    batch: BATCH,
    parse: (raw) => cleanLabel(raw, 8),
    maxUsd,
    onLabel: (id, label) => {
      const item = byId.get(id)!;
      store.labels[id] = { kind: item.kind, name: item.name, label };
    },
    // A call that fails even for one image may be a timeout as much as a refusal, so it is
    // left for the next run rather than recorded as unavailable
    onReject: () => undefined,
    onBatch: save,
  });
  console.log(
    `Tokens: ${spent.input.toLocaleString()} in, ${spent.output.toLocaleString()} out, about US$${spendUsd(spent.input, spent.output).toFixed(4)} at gpt-6-luna list prices`,
  );
  console.log(`${Object.keys(store.labels).length} labels in ${file}`);
})().catch((err: unknown) => {
  console.error(err instanceof Error ? err.message : err);
  process.exit(1);
});
