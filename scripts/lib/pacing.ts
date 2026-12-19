// scripts/lib/pacing.ts
// Measures how a person paces their messages from DiscordChatExporter exports: the wait before
// each message that carries on a burst, by its length, and how soon they answer someone.

import type { MeasuredSeconds, Pacing, PacingBand } from "@/types/persona";
import { deciles, type DceExport } from "@/utils/dceExchanges";

/** Their messages closer together than this are one burst, as in buildExchanges. */
const BURST_GAP_MS = 60_000;
/** Longest wait after someone else's line that still counts as answering it. */
const ANSWER_WINDOW_MS = 5 * 60_000;
/** Length bands for burst gaps: a long line takes longer to type. The last band is open. */
const BAND_LIMITS: readonly (number | null)[] = [20, 60, null];
/** Fewest samples a band or the answer delay needs before its deciles mean anything. */
const MIN_SAMPLES = 20;

/**
 * Deciles of seconds, rounded to a tenth.
 * @param seconds - The measured values.
 * @returns The measurement, or undefined under {@link MIN_SAMPLES}.
 */
function measured(seconds: readonly number[]): MeasuredSeconds | undefined {
  if (seconds.length < MIN_SAMPLES) return undefined;
  return { n: seconds.length, deciles: deciles(seconds).map((s) => Math.round(s * 10) / 10) };
}

/**
 * Measure one person's pacing across exports. Each channel is read in order on its own: a
 * message of theirs under {@link BURST_GAP_MS} after their previous one is a burst gap, banded
 * by its length; one under {@link ANSWER_WINDOW_MS} after someone else's line is an answer delay.
 * @param exports - The exports.
 * @param targetId - Their user ID.
 * @returns The pacing, or undefined when too little was measured.
 */
export function measurePacing(exports: readonly DceExport[], targetId: string): Pacing | undefined {
  const gaps: number[][] = BAND_LIMITS.map(() => []);
  const answers: number[] = [];
  for (const e of exports) {
    for (let i = 1; i < e.messages.length; i++) {
      const m = e.messages[i]!;
      const prev = e.messages[i - 1]!;
      if (m.author.id !== targetId || prev.author.isBot) continue;
      const ms = Date.parse(m.timestamp) - Date.parse(prev.timestamp);
      if (ms < 0) continue;
      if (prev.author.id === targetId) {
        if (ms >= BURST_GAP_MS) continue;
        const band = BAND_LIMITS.findIndex((upTo) => upTo === null || m.content.length <= upTo);
        gaps[band]!.push(ms / 1000);
      } else if (ms < ANSWER_WINDOW_MS) answers.push(ms / 1000);
    }
  }
  const bands = BAND_LIMITS.flatMap((upTo, i): PacingBand[] => {
    const band = measured(gaps[i]!);
    return band ? [{ upTo, ...band }] : [];
  });
  const answer = measured(answers);
  return bands.length && answer ? { gaps: bands, answer } : undefined;
}
