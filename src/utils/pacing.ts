// Draws message timing from a person's measured pacing (see Pacing in types/persona), so a
// reply's lines go out at the speed that person types rather than at a fixed rate.

import type { Pacing } from "@/types/persona";

/** Longest wait before one line, so a slow typist's long line doesn't stall the channel. */
export const MAX_GAP_MS = 20_000;
/** Longest the waits of one burst may add up to; later lines then go out at once. */
export const MAX_BURST_MS = 45_000;
/** Longest wait before the first message, on top of nothing: the model's own time counts. */
export const MAX_ANSWER_WAIT_MS = 20_000;

/**
 * A value drawn from nine cut points (deciles): a uniform position along them, interpolated
 * between the two around it, so draws stay between the 10th and 90th percentile.
 * @param deciles - Nine ascending cut points.
 * @param rng - Random source in [0, 1).
 * @returns The drawn value.
 */
export function drawFromDeciles(deciles: readonly number[], rng: () => number): number {
  const pos = rng() * (deciles.length - 1);
  const lo = Math.floor(pos);
  const hi = Math.min(lo + 1, deciles.length - 1);
  return deciles[lo]! + (deciles[hi]! - deciles[lo]!) * (pos - lo);
}

/**
 * How long to wait before sending one line of a burst: a draw from the band for its length.
 * @param pacing - The person's pacing.
 * @param line - The line about to go out.
 * @param rng - Random source in [0, 1).
 * @returns Milliseconds, at most {@link MAX_GAP_MS}.
 */
export function lineGapMs(pacing: Pacing, line: string, rng: () => number = Math.random): number {
  const band =
    pacing.gaps.find((b) => b.upTo === null || line.length <= b.upTo) ?? pacing.gaps.at(-1)!;
  return Math.min(MAX_GAP_MS, drawFromDeciles(band.deciles, rng) * 1000);
}

/**
 * How much longer to wait before the first message: a draw from how soon the person answers,
 * less the time already gone since the message arrived (mostly the model's), so a slow reply
 * isn't held up twice.
 * @param pacing - The person's pacing.
 * @param elapsedMs - Milliseconds since the message being answered was sent.
 * @param rng - Random source in [0, 1).
 * @returns Milliseconds still to wait, 0 when the draw has already passed.
 */
export function answerWaitMs(
  pacing: Pacing,
  elapsedMs: number,
  rng: () => number = Math.random,
): number {
  const drawn = Math.min(MAX_ANSWER_WAIT_MS, drawFromDeciles(pacing.answer.deciles, rng) * 1000);
  return Math.max(0, drawn - elapsedMs);
}
