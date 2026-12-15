// src/services/exampleBank.ts
// The persona example bank: real exchanges by the cloned person with precomputed embeddings.
// Each persona-mode reply embeds the recent conversation and sends the most similar exchanges
// plus a few random ones, so the model sees how the person actually answers that kind of
// message.

import { normalise, type AiClient } from "@/services/ai/client";
import type { ExampleBankFile, ExampleExchange } from "@/types/exampleBank";
import logger from "@/utils/logger";
import { readFileSync } from "fs";

/** A loaded bank, with every vector packed into one row-major matrix. */
export interface ExampleBank {
  file: string;
  /** Model string ("provider:model") the vectors came from; see {@link embeddingSpec}. */
  embeddingModel: string;
  dimensions: number;
  name: string;
  examples: ExampleExchange[];
  /** examples.length rows of `dimensions` unit-length floats. */
  matrix: Float32Array;
}

/** How many examples a reply gets: the closest matches, then random picks for variety. */
export interface ExampleCounts {
  similar: number;
  random: number;
}

export const DEFAULT_EXAMPLE_COUNTS: Readonly<ExampleCounts> = Object.freeze({
  similar: 12,
  random: 4,
});

/**
 * Cap on the query embedding call. The SDK's own retries are off for it: a slow embedding
 * should cost the reply its similar examples, not seconds of waiting.
 */
const QUERY_EMBED_TIMEOUT_MS = 3000;

/**
 * The model string for a bank's `embeddingModel`. Banks built before any provider could be
 * chosen name a bare OpenAI model ("text-embedding-3-small"), so a name with no provider
 * prefix is read as OpenAI's and those banks keep working without a rebuild.
 * @param stored - The bank's embeddingModel field.
 * @returns A "provider:model" string.
 */
export function embeddingSpec(stored: string): string {
  return stored.includes(":") ? stored : `openai:${stored}`;
}

/**
 * Scale a vector to unit length and pack it as base64 little-endian Float32, the on-disk form.
 * Unit length lets similarity be a plain dot product.
 * @param vec - Raw embedding.
 * @returns The base64 string.
 */
export function encodeVector(vec: ArrayLike<number>): string {
  const out = normalise(Float32Array.from(vec));
  return Buffer.from(out.buffer, out.byteOffset, out.byteLength).toString("base64");
}

/**
 * Check the parsed file and pack its vectors. Every vector must decode to exactly
 * `dimensions` floats, or similarity scores would read across row boundaries, and every
 * reply and context line must be text, so a bad entry fails at startup rather than on the
 * reply that happens to pick it. Half an emoji (a lone surrogate, from banks cut mid-emoji)
 * becomes U+FFFD, since provider APIs reject the whole request over one.
 * @param raw - Parsed JSON.
 * @param file - Path named in errors.
 * @returns The bank.
 * @throws {Error} When the shape is wrong or a vector has the wrong length.
 */
export function parseExampleBank(raw: unknown, file: string): ExampleBank {
  const data = raw as Partial<ExampleBankFile> | null;
  if (
    !data ||
    data.version !== 1 ||
    typeof data.embeddingModel !== "string" ||
    !Number.isInteger(data.dimensions) ||
    data.dimensions! <= 0 ||
    !Array.isArray(data.examples) ||
    data.examples.length === 0
  ) {
    throw new Error(
      `Example bank ${file} is not a version 1 bank with examples; rebuild it with scripts/build-persona.ts`,
    );
  }
  const dims = data.dimensions!;
  const matrix = new Float32Array(data.examples.length * dims);
  const examples: ExampleExchange[] = data.examples.map((ex, row) => {
    const bytes = Buffer.from(ex.vec ?? "", "base64");
    if (bytes.byteLength !== dims * 4) {
      throw new Error(`Example bank ${file}: example ${row} has a vector of the wrong length`);
    }
    // Copied out byte by byte: a Buffer's offset into its pool need not be 4-byte aligned
    for (let i = 0; i < dims; i++) matrix[row * dims + i] = bytes.readFloatLE(i * 4);
    const context: unknown = ex.context ?? [];
    const textLine = (line: unknown): boolean =>
      typeof line === "object" &&
      line !== null &&
      typeof (line as { name?: unknown }).name === "string" &&
      typeof (line as { text?: unknown }).text === "string";
    if (
      typeof ex.reply !== "string" ||
      !ex.reply.trim() ||
      !Array.isArray(context) ||
      !context.every(textLine)
    ) {
      throw new Error(
        `Example bank ${file}: example ${row} needs a reply and name/text context lines`,
      );
    }
    const lines = context as ExampleExchange["context"];
    return {
      context: lines.map((l) => ({ name: l.name, text: l.text.toWellFormed() })),
      reply: ex.reply.toWellFormed(),
    };
  });
  return {
    file,
    embeddingModel: embeddingSpec(data.embeddingModel),
    dimensions: dims,
    name: typeof data.name === "string" ? data.name : "",
    examples,
    matrix,
  };
}

/**
 * Read and parse a bank file.
 * @param file - Absolute path.
 * @returns The bank.
 * @throws {Error} When the file is missing, unreadable or malformed; the message names the
 *   builder, since a missing bank almost always means it was never built.
 */
export function loadExampleBank(file: string): ExampleBank {
  let text: string;
  try {
    text = readFileSync(file, "utf-8");
  } catch (err) {
    throw new Error(
      `Persona mode needs an example bank at ${file}, but it could not be read. Build one with ` +
        "`npx tsx scripts/build-persona.ts --export <folder> --user <id|name> --out <folder>` " +
        "and copy persona-examples.json beside persona.json.",
      { cause: err },
    );
  }
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch (err) {
    throw new Error(
      `Example bank ${file} is not valid JSON; rebuild it with scripts/build-persona.ts`,
      {
        cause: err,
      },
    );
  }
  return parseExampleBank(raw, file);
}

let active: ExampleBank | null = null;

/**
 * The bank for this process, loaded on first call and cached.
 * @param file - Path to load when nothing is cached yet.
 * @returns The bank.
 * @throws {Error} From {@link loadExampleBank}.
 */
export function requireExampleBank(file: string): ExampleBank {
  if (!active) {
    active = loadExampleBank(file);
    logger.info(
      `📚 Example bank loaded: ${active.examples.length} exchanges by ${active.name || "the clone"} from ${file}`,
    );
  }
  return active;
}

/**
 * The bank this process has loaded, without loading one.
 * @returns The bank, or null before the first {@link requireExampleBank}.
 */
export function activeExampleBank(): ExampleBank | null {
  return active;
}

/**
 * Replace the cached bank, so the smoke test can run persona mode without a file.
 * @param bank - Bank to use, or null to load from disk again on next use.
 */
export function setExampleBank(bank: ExampleBank | null): void {
  active = bank;
}

/**
 * Close matches looked at per close example wanted, when a fit test picks among them. Wide
 * enough that a rare shape (a one-word reply, a long one) still finds close matches showing it:
 * with too few, the model copies the examples' usual length over the one the plan asked for.
 */
const FIT_POOL = 8;

/**
 * Pick examples for one reply: the `similar` rows closest to the query, then `random` others,
 * returned shuffled so the closest match does not always sit last, nearest the reply. With a
 * fit test, the closest {@link FIT_POOL} times as many are looked at and those that fit go
 * first, the closest others filling in when too few fit, and the random picks come from the
 * rows that fit when enough do. With no usable query vector
 * (embedding failed, or its length does not match the bank) every pick is random.
 * @param bank - The bank.
 * @param query - Unit-length query vector, or null when embedding failed.
 * @param counts - How many of each kind.
 * @param rng - Random source in [0, 1), swappable for tests.
 * @param fits - Whether an example's reply fits this reply's plan; none takes the closest.
 * @returns The chosen exchanges.
 */
export function selectExamples(
  bank: ExampleBank,
  query: Float32Array | null,
  counts: ExampleCounts = DEFAULT_EXAMPLE_COUNTS,
  rng: () => number = Math.random,
  fits?: (reply: string) => boolean,
): ExampleExchange[] {
  const n = bank.examples.length;
  const chosen = new Set<number>();
  const scoring = query !== null && query.length === bank.dimensions;
  if (query && !scoring) {
    logger.warn(
      `[exampleBank] Query vector has ${query.length} dimensions, the bank ${bank.dimensions}; using random examples`,
    );
  }
  if (query && scoring) {
    const dims = bank.dimensions;
    const scored: Array<{ row: number; score: number }> = [];
    for (let row = 0; row < n; row++) {
      let score = 0;
      const base = row * dims;
      for (let i = 0; i < dims; i++) score += bank.matrix[base + i]! * query[i]!;
      scored.push({ row, score });
    }
    scored.sort((a, b) => b.score - a.score);
    const pool = fits ? scored.slice(0, counts.similar * FIT_POOL) : scored;
    const preferred = fits
      ? [
          ...pool.filter(({ row }) => fits(bank.examples[row]!.reply)),
          ...pool.filter(({ row }) => !fits(bank.examples[row]!.reply)),
        ]
      : pool;
    for (const { row } of preferred.slice(0, counts.similar)) chosen.add(row);
  }
  const want = Math.min(
    n,
    chosen.size + (scoring ? counts.random : counts.similar + counts.random),
  );
  // Partial Fisher-Yates over the rows not yet chosen: exact for any bank size
  const unchosen = [...Array(n).keys()].filter((row) => !chosen.has(row));
  const fitting = fits ? unchosen.filter((row) => fits(bank.examples[row]!.reply)) : unchosen;
  const rest = fitting.length >= want - chosen.size ? fitting : unchosen;
  for (let i = 0; chosen.size < want; i++) {
    const j = i + Math.floor(rng() * (rest.length - i));
    [rest[i], rest[j]] = [rest[j]!, rest[i]!];
    chosen.add(rest[i]!);
  }
  const rows = [...chosen];
  for (let i = rows.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [rows[i], rows[j]] = [rows[j]!, rows[i]!];
  }
  return rows.map((row) => bank.examples[row]!);
}

/**
 * Embed the query and pick examples. Any embedding failure (timeout, outage, rate limit) falls
 * back to random picks: a reply never fails because retrieval did.
 * @param ai - Client for the embeddings call.
 * @param bank - The bank; its model and dimensions are used for the query too.
 * @param queryText - Recent conversation, flattened.
 * @param fits - Whether an example's reply fits this reply's plan; see {@link selectExamples}.
 * @returns The chosen exchanges.
 */
export async function pickExamples(
  ai: AiClient,
  bank: ExampleBank,
  queryText: string,
  fits?: (reply: string) => boolean,
): Promise<ExampleExchange[]> {
  let query: Float32Array | null = null;
  if (queryText.trim()) {
    try {
      const [vec] = await ai.embed({
        model: bank.embeddingModel,
        texts: [queryText],
        dimensions: bank.dimensions,
        timeoutMs: QUERY_EMBED_TIMEOUT_MS,
        maxRetries: 0,
      });
      // A vector of another length would score against the wrong columns
      if (vec?.length === bank.dimensions) query = vec;
      else
        logger.warn(
          `[exampleBank] Query vector has ${vec?.length} dimensions, bank has ${bank.dimensions}; using random examples`,
        );
    } catch (err) {
      logger.warn("[exampleBank] Query embedding failed; using random examples:", err);
    }
  }
  return selectExamples(bank, query, DEFAULT_EXAMPLE_COUNTS, Math.random, fits);
}
