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
  /** What happens in it, from a vision model; absent when it couldn't be captioned. */
  shows?: string;
  /** The situation it answered, inferred from the context; absent with `shows` or when unclear. */
  usedFor?: string;
  /**
   * Unit-length little-endian Float32 vector of the caption, keywords and context,
   * base64-encoded.
   */
  vec: string;
}

/** A GIF's caption, cached by its URL key so a rebuild only captions new GIFs. */
export interface GifCaption {
  /** 6-15 words on what happens in it. */
  shows: string;
  /** 4-10 words on the situation it answered; empty when the context doesn't say. */
  usedFor: string;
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
