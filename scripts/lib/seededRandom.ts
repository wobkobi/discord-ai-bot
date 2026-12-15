// scripts/lib/seededRandom.ts
// Repeatable randomness for the persona builders, so two runs over the same export pick the same
// samples and send the same prompts.

import { createHash } from "crypto";

/**
 * A random number source seeded from a string: sfc32 seeded with the first 128 bits of the
 * seed's SHA-256. The same seed always gives the same sequence.
 * @param seed - Any string, such as a user ID plus what the numbers are for.
 * @returns A function giving numbers in [0, 1), like Math.random.
 */
export function seededRandom(seed: string): () => number {
  const digest = createHash("sha256").update(seed).digest();
  let a = digest.readInt32LE(0);
  let b = digest.readInt32LE(4);
  let c = digest.readInt32LE(8);
  let d = digest.readInt32LE(12);
  return () => {
    // sfc32, a small fast counter generator; `| 0` keeps each step a 32-bit integer
    let t = (a + b) | 0;
    a = b ^ (b >>> 9);
    b = (c + (c << 3)) | 0;
    c = (c << 21) | (c >>> 11);
    d = (d + 1) | 0;
    t = (t + d) | 0;
    c = (c + t) | 0;
    return (t >>> 0) / 4294967296;
  };
}

/**
 * A shuffled copy (Fisher-Yates).
 * @param items - Items to shuffle; left unchanged.
 * @param random - Number source from {@link seededRandom}.
 * @returns The items in a new order.
 */
export function shuffled<T>(items: readonly T[], random: () => number): T[] {
  const copy = [...items];
  for (let i = copy.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [copy[i], copy[j]] = [copy[j]!, copy[i]!];
  }
  return copy;
}

/**
 * Pick `count` items without replacement.
 * @param items - Pool.
 * @param count - How many.
 * @param random - Number source from {@link seededRandom}.
 * @returns The sample, in shuffled order.
 */
export function sample<T>(items: readonly T[], count: number, random: () => number): T[] {
  return shuffled(items, random).slice(0, count);
}
