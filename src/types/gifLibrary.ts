// src/types/gifLibrary.ts
// Shape of persona-gifs.json, written by scripts/build-gifs.ts and read in persona mode when it
// sits beside the example bank.

import type { ExampleLine } from "@/types/exampleBank";

/** One GIF the person has sent, with its embedding. */
export interface StoredGif {
  /** The link or attachment URL as they sent it. */
  url: string;
  /** Words from the link slug, else the text sent with it; may be empty. */
  keywords: string;
  /** Up to 3 messages before the latest use, oldest first. */
  context: ExampleLine[];
  /** Messages it was sent in. */
  uses: number;
  /** ISO time of the latest use. */
  lastUsed: string;
  /** Unit-length little-endian Float32 vector of keywords plus context, base64-encoded. */
  vec: string;
}

/** The file on disk. */
export interface GifLibraryFile {
  version: 1;
  /** Embedding model the vectors came from; queries must use the same one. */
  embeddingModel: string;
  dimensions: number;
  builtAt: string;
  /** Username of the person the GIFs came from. */
  name: string;
  /** Most used first. */
  gifs: StoredGif[];
}
