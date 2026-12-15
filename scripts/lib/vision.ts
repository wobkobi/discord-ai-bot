// scripts/lib/vision.ts
// Shared by the scripts that caption images with a cheap vision model (emote and sticker labels,
// GIF captions): fetching, batched labelling with a spend cap, and the cost estimate.

import { type AiClient, modelTraits } from "@/services/ai/client";
import type { Block } from "@/types/block";

/** The cheapest vision model the repo uses; each script's --model overrides it. */
export const DEFAULT_VISION_MODEL = "openai:gpt-6-luna";
/**
 * gpt-6-luna list prices in US$ per million tokens, as audit-persona.ts uses; the estimate is
 * only as right as these for another model.
 */
const PRICE_IN = 0.1;
const PRICE_OUT = 0.5;
const FETCH_TIMEOUT_MS = 10_000;

/**
 * Dollars for some tokens at gpt-6-luna list prices.
 * @param input - Input tokens.
 * @param output - Output tokens.
 * @returns The cost.
 */
export function spendUsd(input: number, output: number): number {
  return (input * PRICE_IN + output * PRICE_OUT) / 1e6;
}

/**
 * Fetch a URL's body, giving up on a slow, failed or oversized response.
 * @param url - URL to fetch.
 * @param maxBytes - Largest body accepted.
 * @param headers - Extra request headers.
 * @returns The body and its bare content type, or null.
 */
export async function fetchBytes(
  url: string,
  maxBytes: number,
  headers: Record<string, string> = {},
): Promise<{ bytes: Buffer; type: string } | null> {
  try {
    const res = await fetch(url, { headers, signal: AbortSignal.timeout(FETCH_TIMEOUT_MS) });
    const size = Number(res.headers.get("content-length") ?? 0);
    if (!res.ok || size > maxBytes) {
      await res.body?.cancel();
      return null;
    }
    const bytes = Buffer.from(await res.arrayBuffer());
    if (bytes.byteLength > maxBytes) return null;
    const type = res.headers.get("content-type")?.split(";")[0]?.trim().toLowerCase() ?? "";
    return { bytes, type };
  } catch {
    return null;
  }
}

/**
 * Run `task` over every item with a few in flight at once.
 * @param items - Inputs.
 * @param concurrency - Tasks in flight.
 * @param task - Work per item.
 * @returns Results in input order.
 */
export async function mapLimit<T, R>(
  items: readonly T[],
  concurrency: number,
  task: (item: T) => Promise<R>,
): Promise<R[]> {
  const out = new Array<R>(items.length);
  let next = 0;
  const worker = async (): Promise<void> => {
    while (next < items.length) {
      const i = next++;
      out[i] = await task(items[i]!);
    }
  };
  await Promise.all(Array.from({ length: concurrency }, worker));
  return out;
}

/**
 * Tidy one free-text label: single spaces, and null when empty or over `maxWords` words.
 * @param raw - The model's value.
 * @param maxWords - Most words accepted.
 * @returns The label, or null when unusable.
 */
export function cleanLabel(raw: unknown, maxWords: number): string | null {
  if (typeof raw !== "string") return null;
  const words = raw.trim().replace(/\s+/g, " ").split(" ");
  return words[0] && words.length <= maxWords ? words.join(" ") : null;
}

/** What to label and how. */
export interface LabelJob<T> {
  ai: AiClient;
  model: string;
  /** Instructions; must ask for `{"labels": [...]}`, one entry per numbered item, in order. */
  system: string;
  /**
   * Images as data URLs, each with the key its label is stored under and any text the model
   * reads with it.
   */
  items: ReadonlyArray<{ key: string; image: string; text?: string }>;
  /** Items per request. */
  batch: number;
  /** Turn one entry of the answer into a label, or null when unusable. */
  parse: (raw: unknown) => T | null;
  /** Stop starting new requests once this much is spent. */
  maxUsd: number;
  /** Called with each usable label. */
  onLabel: (key: string, label: T) => void;
  /** Called for an image the provider rejects even on its own. */
  onReject: (key: string) => void;
  /** Called after each batch, to save progress. */
  onBatch: () => void;
}

/**
 * Label one request's worth of items.
 * @param job - The job.
 * @param part - The items.
 * @returns Labels in order (null where one came back unusable), and the tokens spent.
 */
async function labelRequest<T>(
  job: LabelJob<T>,
  part: LabelJob<T>["items"],
): Promise<{ labels: Array<T | null>; input: number; output: number }> {
  const content: Block[] = part.flatMap((item, i) => [
    { type: "text" as const, text: item.text ? `${i + 1}.\n${item.text}` : `${i + 1}.` },
    { type: "image_url" as const, image_url: { url: item.image } },
  ]);
  const effort = modelTraits(job.model).defaultEffort;
  const res = await job.ai.complete({
    model: job.model,
    messages: [
      { role: "system", content: job.system },
      { role: "user", content },
    ],
    json: true,
    ...(effort ? { effort } : {}),
    maxTokens: 80 * part.length + 200,
    // Every batch shares the system prompt
    cachePrefix: true,
  });
  let list: unknown;
  try {
    list = (JSON.parse(res.text || "null") as { labels?: unknown } | null)?.labels;
  } catch {
    list = null;
  }
  // A wrong-length answer can't be matched to its items, so the whole request is dropped
  const got = Array.isArray(list) && list.length === part.length ? list : [];
  const labels = part.map((_, i) => (i < got.length ? job.parse(got[i]) : null));
  return { labels, input: res.usage.input ?? 0, output: res.usage.output ?? 0 };
}

/**
 * Label every item in batches, saving after each. One image the provider rejects fails its
 * whole request, so a failed request is retried one item at a time and only an item that still
 * fails is reported. Unusable labels are left for a re-run.
 * @param job - The job.
 * @returns Tokens spent.
 */
export async function labelImages<T>(job: LabelJob<T>): Promise<{ input: number; output: number }> {
  let input = 0;
  let output = 0;
  const run = async (part: LabelJob<T>["items"]): Promise<void> => {
    try {
      const res = await labelRequest(job, part);
      input += res.input;
      output += res.output;
      part.forEach(({ key }, i) => {
        const label = res.labels[i];
        if (label) job.onLabel(key, label);
      });
      const missed = res.labels.filter((l) => !l).length;
      if (missed) console.warn(`  ${missed} unusable labels, left for a re-run`);
    } catch (err) {
      const [only] = part;
      if (part.length > 1 || !only) {
        console.warn(`  a batch failed (${(err as Error).message}); retrying one at a time`);
        for (const one of part) await run([one]);
      } else {
        console.warn(`  ${only.key} failed: ${(err as Error).message}`);
        job.onReject(only.key);
      }
    }
  };
  for (let start = 0; start < job.items.length; start += job.batch) {
    if (spendUsd(input, output) >= job.maxUsd) {
      console.warn(`Stopped at the US$${job.maxUsd} cap; re-run to label the rest`);
      break;
    }
    await run(job.items.slice(start, start + job.batch));
    job.onBatch();
    console.log(
      `  ${Math.min(start + job.batch, job.items.length)}/${job.items.length} done, US$${spendUsd(input, output).toFixed(4)} so far`,
    );
  }
  return { input, output };
}
