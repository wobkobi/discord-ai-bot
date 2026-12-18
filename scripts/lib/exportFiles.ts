// scripts/lib/exportFiles.ts
// Shared by the persona builders: reading DiscordChatExporter files, and embedding text with the
// model and size the bot queries with.

import type { AiClient } from "@/services/ai/client";
import { encodeVector } from "@/services/exampleBank";
import { type DceExport, DceExportParser, type DceParserOptions } from "@/utils/dceExchanges";
import { createReadStream, readdirSync } from "fs";
import path from "path";

/** Embedding model when EMBEDDING_MODEL is unset; each file records which one it used. */
export const DEFAULT_EMBEDDING_MODEL = "openai:text-embedding-3-small";
/**
 * Vector length asked for when EMBEDDING_DIMENSIONS is unset: 512 of text-embedding-3-small's
 * 1536, a third of the file size for little loss in ranking. Only models that can shorten
 * their vectors honour it; each file records the length that came back.
 */
export const DEFAULT_EMBEDDING_DIMENSIONS = 512;
/**
 * Newest exchanges that count as the person now: the builder drafts from and counts phrases over
 * these, and the audit draws its tests from them.
 */
export const RECENT_EXCHANGES = 3000;
/** Inputs per embeddings request; far under the API's 2048-input and 300k-token caps. */
const EMBED_BATCH = 256;

/**
 * The export files in a folder listing, sorted by code point so every machine reads them in the
 * same order.
 * @param names - File names in the folder.
 * @returns The .json names, sorted.
 */
export function exportFileNames(names: readonly string[]): string[] {
  return names.filter((f) => f.toLowerCase().endsWith(".json")).sort();
}

/**
 * Stream one export file through {@link DceExportParser}. The stream's utf-8 decoding keeps a
 * character split across chunks whole.
 * @param file - Path to the export.
 * @param options - Which optional message fields to keep.
 * @returns The parsed export.
 * @throws {Error} Naming the file, when it is unreadable or not an export.
 */
async function readExport(file: string, options: DceParserOptions): Promise<DceExport> {
  const parser = new DceExportParser(options);
  try {
    for await (const chunk of createReadStream(file, { encoding: "utf-8" })) {
      parser.push(chunk as string);
    }
    return parser.finish();
  } catch (err) {
    throw new Error(`Could not read ${file}: ${(err as Error).message}`, { cause: err });
  }
}

/**
 * The exports with only the messages sent from a time on, for measuring what someone does now
 * rather than over every year the export covers.
 * @param exports - Parsed export files.
 * @param since - Earliest send time kept, in ms.
 * @returns Copies holding the later messages, in the same order.
 */
export function exportsSince(exports: readonly DceExport[], since: number): DceExport[] {
  return exports.map((e) => ({
    ...e,
    messages: e.messages.filter((m) => Date.parse(m.timestamp) >= since),
  }));
}

/**
 * Read every .json file in the export folder (not recursive), in file-name order: the directory
 * listing's order varies by file system, and the builders' samples depend on message order.
 * @param folder - Folder holding DiscordChatExporter JSON files.
 * @param options - Which optional message fields to keep.
 * @returns The parsed exports.
 * @throws {Error} When the folder has no export files, or one cannot be read.
 */
export async function readExports(
  folder: string,
  options: DceParserOptions = {},
): Promise<DceExport[]> {
  const files = exportFileNames(readdirSync(folder));
  const exports: DceExport[] = [];
  for (const f of files) {
    const parsed = await readExport(path.join(folder, f), options);
    console.log(`Read ${parsed.messages.length} messages from ${f}`);
    exports.push(parsed);
  }
  if (!exports.length) throw new Error(`No DiscordChatExporter JSON files in ${folder}`);
  return exports;
}

/**
 * Embed texts in batches, logging progress.
 * @param ai - Client.
 * @param model - Embedding model string.
 * @param requested - Vector length to ask for, where the model can shorten its vectors.
 * @param texts - Texts to embed; none may be empty, as the API rejects empty input.
 * @returns base64 vectors in input order, and their length.
 * @throws {Error} If the vectors do not all have one length, which no file can hold.
 */
export async function embedAll(
  ai: AiClient,
  model: string,
  requested: number,
  texts: string[],
): Promise<{ vectors: string[]; dimensions: number }> {
  const vectors: string[] = [];
  let dimensions = 0;
  for (let start = 0; start < texts.length; start += EMBED_BATCH) {
    const batch = texts.slice(start, start + EMBED_BATCH);
    const embedded = await ai.embed({ model, texts: batch, dimensions: requested });
    for (const vec of embedded) {
      dimensions ||= vec.length;
      if (vec.length !== dimensions) {
        throw new Error(`${model} returned vectors of ${dimensions} and ${vec.length} dimensions`);
      }
      vectors.push(encodeVector(vec));
    }
    console.log(`  embedded ${Math.min(start + EMBED_BATCH, texts.length)}/${texts.length}`);
  }
  return { vectors, dimensions };
}
