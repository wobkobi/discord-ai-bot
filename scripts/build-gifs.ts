// scripts/build-gifs.ts
// Builds a persona's GIF library from DiscordChatExporter JSON exports: every GIF link, GIF
// attachment or shared tweet's GIF the person sent (found by scripts/lib/gifUses.ts), with
// keywords, the lines before it, how often and when they last sent it, and an embedding. Discord
// CDN links are left out, as they are signed and expire within a day; every other URL is checked
// and dead ones dropped. A vision model captions each GIF once (what it shows, shared by everyone)
// and each person's use of it (the situation it answered); both go into its embedding and are
// cached in gif-captions.json beside the person folders. Writes persona-gifs.json into --out,
// which belongs beside persona-examples.json.
//
//   npx tsx --tsconfig scripts/tsconfig.json scripts/build-gifs.ts --export <folder>
//     --user <id|name> --out <folder> [--captions <file>] [--caption-model <provider:model>]
//     [--max-usd 1] [--skip-captions]

import { createAiClient, getAiClient } from "@/services/ai/client";
import { checkModelConfig } from "@/services/ai/providers";
import type { GifCaption, GifLibraryFile, StoredGif } from "@/types/gifLibrary";
import { resolveTarget } from "@/utils/dceExchanges";
import { getOptional } from "@/utils/env";
import { gifUrlKey } from "@/utils/gifResolver";
import {
  DEFAULT_EMBEDDING_DIMENSIONS,
  DEFAULT_EMBEDDING_MODEL,
  embedAll,
  readExports,
} from "./lib/exportFiles";
import {
  cachedCaption,
  captionContext,
  captionUsedFor,
  GIF_CAPTION_SCHEMA,
  GIF_CAPTION_SYSTEM,
  GIF_CAPTIONS_FILE,
  gifEmbedText,
  gifStrip,
  parseGifCaption,
  readCaptionCache,
  storeCaption,
} from "./lib/gifCaptions";
import { isDiscordCdnLink, tweetGifId, tweetGifThumb } from "./lib/gifLinks";
import { channelGifUses, type GifUse } from "./lib/gifUses";
import { costText } from "./lib/modelSpend";
import { DEFAULT_VISION_MODEL, labelImages, mapLimit } from "./lib/vision";

import { mkdirSync, writeFileSync } from "fs";
import path from "path";
import { parseArgs } from "util";

const CHECK_TIMEOUT_MS = 8_000;
const CHECK_CONCURRENCY = 8;

const { values: args } = parseArgs({
  options: {
    export: { type: "string" },
    user: { type: "string" },
    out: { type: "string" },
    captions: { type: "string" },
    "caption-model": { type: "string", default: DEFAULT_VISION_MODEL },
    "max-usd": { type: "string", default: "1" },
    "skip-captions": { type: "boolean", default: false },
  },
});

/**
 * Rough tokens per GIF for the caption estimate: a strip of three small frames, a few context
 * lines and the answer. The real spend comes from the reported usage as it runs.
 */
const EST_IN_PER_GIF = 400;
const EST_OUT_PER_GIF = 30;
/** GIFs per captioning request. */
const CAPTION_BATCH = 8;

/**
 * Fold uses of the same GIF into one entry. The newest use supplies the URL (a Discord CDN
 * link's signature is freshest there), keywords and context.
 * @param uses - Every use, any order.
 * @returns One entry per GIF without its vector, most used first.
 */
function mergeUses(uses: GifUse[]): Array<Omit<StoredGif, "vec">> {
  const byKey = new Map<string, GifUse[]>();
  for (const use of uses) {
    const key = gifUrlKey(use.url);
    const list = byKey.get(key);
    if (list) list.push(use);
    else byKey.set(key, [use]);
  }
  return [...byKey.values()]
    .map((all) => {
      const newest = [...all].sort((a, b) => b.at - a.at);
      return {
        url: newest[0]!.url,
        keywords: newest.find((u) => u.keywords)?.keywords ?? "",
        context: newest.find((u) => u.context.length)?.context ?? [],
        uses: all.length,
        lastUsed: new Date(newest[0]!.at).toISOString(),
      };
    })
    .sort((a, b) => b.uses - a.uses || b.lastUsed.localeCompare(a.lastUsed));
}

type Liveness = "live" | "dead" | "unverified";

/**
 * Check that a GIF URL still serves. HEAD first, then GET for hosts that refuse HEAD. Only a
 * definite answer (404, 410 or another plain 4xx, or an unknown host) counts as dead: Klipy
 * answers every scripted request 403, and a timeout says nothing, so those are kept. fxtwitter
 * answers a 5xx for a deleted tweet's GIF, so a Twitter GIF is then judged by its
 * thumbnail on Twitter, which answers a plain 4xx once the tweet is gone.
 * @param url - GIF URL.
 * @returns What the check found.
 */
async function checkUrl(url: string): Promise<Liveness> {
  const attempt = async (method: "HEAD" | "GET", target = url): Promise<number> => {
    const res = await fetch(target, {
      method,
      redirect: "follow",
      signal: AbortSignal.timeout(CHECK_TIMEOUT_MS),
    });
    await res.body?.cancel();
    return res.status;
  };
  try {
    let status = await attempt("HEAD");
    if (status === 405 || status === 501) status = await attempt("GET");
    const tweetId = status >= 500 ? tweetGifId(url) : null;
    if (tweetId) status = await attempt("GET", tweetGifThumb(tweetId));
    if (status < 400) return "live";
    if ([401, 403, 429].includes(status) || status >= 500) return "unverified";
    return "dead";
  } catch (err) {
    const code = (err as { cause?: { code?: string } }).cause?.code;
    return code === "ENOTFOUND" ? "dead" : "unverified";
  }
}

/**
 * Check every GIF with a few requests in flight, logging the outcome per host.
 * @param gifs - Merged GIFs.
 * @returns The ones not found dead, in the same order.
 */
async function dropDead<T extends { url: string }>(gifs: T[]): Promise<T[]> {
  const results = new Array<Liveness>(gifs.length);
  let next = 0;
  const worker = async (): Promise<void> => {
    while (next < gifs.length) {
      const i = next++;
      results[i] = await checkUrl(gifs[i]!.url);
    }
  };
  await Promise.all(Array.from({ length: CHECK_CONCURRENCY }, worker));

  const byHost = new Map<string, Record<Liveness, number>>();
  gifs.forEach((g, i) => {
    const host = new URL(g.url).hostname.replace(/^www\./, "");
    const tally = byHost.get(host) ?? { live: 0, unverified: 0, dead: 0 };
    tally[results[i]!]++;
    byHost.set(host, tally);
  });
  console.log("\nURL checks by host (live / kept unverified / dropped dead):");
  for (const [host, t] of [...byHost].sort((a, b) => b[1].dead - a[1].dead)) {
    console.log(`  ${host}: ${t.live} / ${t.unverified} / ${t.dead}`);
  }
  return gifs.filter((_, i) => results[i] !== "dead");
}

/**
 * Caption every GIF the cache can't answer for this person, saving the cache after each batch.
 * A GIF nobody captioned yet goes to the vision model, which says what it shows and what it
 * answered; one already captioned for someone else needs only this person's situation, from a
 * text-only call.
 * @param gifs - Live GIFs.
 * @param file - Path of the caption cache.
 * @param userId - The person whose library this is.
 * @returns The caption for each GIF, in input order, undefined where it has none.
 */
async function captionGifs(
  gifs: ReadonlyArray<Omit<StoredGif, "vec">>,
  file: string,
  userId: string,
): Promise<Array<GifCaption | undefined>> {
  const model = args["caption-model"] ?? DEFAULT_VISION_MODEL;
  const maxUsd = Number(args["max-usd"]);
  if (!(maxUsd > 0)) throw new Error("--max-usd must be a positive number");
  const cache = readCaptionCache(file, model);
  const fresh = gifs.filter((g) => !cachedCaption(cache, g.url, userId));
  const situations = gifs.filter((g) => {
    const c = cachedCaption(cache, g.url, userId);
    return c && c.usedFor === undefined;
  });
  console.log(
    `\n${gifs.length - fresh.length - situations.length} GIFs already captioned, ${fresh.length} new, ${situations.length} captioned for someone else. Estimate with ${model}: ${costText(model, fresh.length * EST_IN_PER_GIF, fresh.length * EST_OUT_PER_GIF, 3)} (cap US$${maxUsd})`,
  );
  const save = (): void => writeFileSync(file, `${JSON.stringify(cache, null, 2)}\n`);
  if ((fresh.length || situations.length) && !args["skip-captions"]) {
    checkModelConfig(model, "--caption-model");
    const ai = createAiClient();
    console.log("Fetching frames...");
    const klipyKey = getOptional("KLIPY_API_KEY");
    const strips = await mapLimit(fresh, CHECK_CONCURRENCY, (g) => gifStrip(g.url, klipyKey));
    const ready = fresh.flatMap((g, i) => {
      const image = strips[i];
      return image ? [{ key: gifUrlKey(g.url), image, text: captionContext(g.context) }] : [];
    });
    // Not cached as failures: a page that timed out today may load next run, at no model cost
    console.log(`${ready.length} fetched, ${fresh.length - ready.length} could not be read`);
    const spent = await labelImages({
      ai,
      model,
      system: GIF_CAPTION_SYSTEM,
      items: ready,
      batch: CAPTION_BATCH,
      parse: parseGifCaption,
      entry: GIF_CAPTION_SCHEMA,
      maxUsd,
      onLabel: (key, caption) => storeCaption(cache, key, userId, caption),
      onReject: () => undefined,
      onBatch: save,
    });
    const text = await captionUsedFor(
      ai,
      model,
      situations.map((g) => ({
        key: gifUrlKey(g.url),
        shows: cachedCaption(cache, g.url, userId)!.shows,
        context: captionContext(g.context),
      })),
    );
    for (const [key, usedFor] of text.usedFor) storeCaption(cache, key, userId, { usedFor });
    save();
    const input = spent.input + text.input;
    const output = spent.output + text.output;
    console.log(
      `Caption tokens: ${input.toLocaleString()} in, ${output.toLocaleString()} out, ${costText(model, input, output)}`,
    );
  }
  return gifs.map((g) => {
    const c = cachedCaption(cache, g.url, userId);
    return c && { shows: c.shows, usedFor: c.usedFor ?? "" };
  });
}

void (async () => {
  if (!args.export || !args.user || !args.out) {
    console.error(
      "Usage: npx tsx scripts/build-gifs.ts --export <folder> --user <id|name> --out <folder> [--captions <file>] [--caption-model <provider:model>] [--max-usd 1] [--skip-captions]",
    );
    process.exit(1);
  }
  const exports = await readExports(args.export, { keepAttachments: true });
  const target = resolveTarget(exports, args.user);
  const targetNames = new Set<string>();
  for (const m of exports.flatMap((e) => e.messages)) {
    if (m.author.id !== target.id) continue;
    targetNames.add(m.author.name.toLowerCase());
    if (m.author.nickname?.trim()) targetNames.add(m.author.nickname.trim().toLowerCase());
  }

  // Same model and size as the example bank, so the bot can query both with one setting
  const embeddingModel = getOptional("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL);
  const requested = Number(
    getOptional("EMBEDDING_DIMENSIONS", String(DEFAULT_EMBEDDING_DIMENSIONS)),
  );
  if (!Number.isInteger(requested) || requested < 1) {
    throw new Error("EMBEDDING_DIMENSIONS must be a positive whole number");
  }
  // Fail on a missing key or unknown provider before checking every GIF link
  checkModelConfig(embeddingModel, "EMBEDDING_MODEL", "embed");

  const uses = exports.flatMap((e) => channelGifUses(e, target.id, targetNames));
  const merged = mergeUses(uses);
  const lasting = merged.filter((g) => !isDiscordCdnLink(g.url));
  console.log(
    `\n${target.name} (${target.id}): ${uses.length} GIF sends, ${merged.length} unique, ${merged.length - lasting.length} left out as expiring Discord CDN links`,
  );
  const live = await dropDead(lasting);
  mkdirSync(args.out, { recursive: true });
  const captionFile = args.captions ?? path.join(path.dirname(args.out), GIF_CAPTIONS_FILE);
  const captions = await captionGifs(live, captionFile, target.id);
  const captioned = live.map((g, i) => {
    const c = captions[i];
    return c ? { ...g, shows: c.shows, ...(c.usedFor ? { usedFor: c.usedFor } : {}) } : g;
  });
  console.log(`${captions.filter(Boolean).length} of ${live.length} GIFs captioned`);
  // Nothing to embed for a GIF with no caption, keywords or lines before it
  const alive = captioned.filter((g) => gifEmbedText(g));
  if (alive.length < captioned.length) {
    console.log(`Skipped ${captioned.length - alive.length} with no caption, keywords or context`);
  }
  if (!alive.length) throw new Error(`No live GIFs from ${target.name} in the export`);

  const { vectors, dimensions } = await embedAll(
    getAiClient(),
    embeddingModel,
    requested,
    alive.map(gifEmbedText),
  );
  const library: GifLibraryFile = {
    version: 1,
    embeddingModel,
    dimensions,
    builtAt: new Date().toISOString(),
    name: target.name,
    gifs: alive.map((g, i) => ({ ...g, vec: vectors[i]! })),
  };
  const file = path.join(args.out, "persona-gifs.json");
  writeFileSync(file, JSON.stringify(library));

  console.log(`\nKept ${alive.length} GIFs. Most used:`);
  for (const g of alive.slice(0, 10)) {
    console.log(
      `  ${String(g.uses).padStart(3)}x  ${g.keywords || "(no keywords)"}  ${g.shows ?? ""}  ${g.url}`,
    );
  }
  console.log(`Wrote ${file}`);
})().catch((err: unknown) => {
  console.error(err instanceof Error ? err.message : err);
  process.exit(1);
});
