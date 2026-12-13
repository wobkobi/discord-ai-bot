// scripts/lib/edgeStats.ts
// Rates of habits a polite model sands off, for the builder and the audit: slurs, and telling
// people to sleep or take care. Measured only; the bot never matches these words itself.

/**
 * Slurs, for measuring how often someone uses them: a bot that never sees the rate drifts to
 * none, which reads as a cleaned-up version of a person who does. Measured, never added.
 */
export const SLUR_RE =
  /\b(?:nigg(?:a|as|er|ers|uh|az)|n1gg\w*|fag(?:s|got|gots|git)?|retard(?:s|ed)?|tranny|trannies|spaz|chinks?|chinky|kikes?|coons?)\b/gi;

/** Telling someone to sleep, rest or look after themselves: the bot's model does it by reflex. */
export const MOTHER_RE =
  /\b(?:go (?:to )?(?:bed|sleep)|get (?:some )?(?:sleep|rest)|take care|drink (?:some )?water|(?:are )?(?:you|u) (?:ok|okay|alright)\b)/i;

/**
 * The most used matches of a global pattern, lowercased.
 * @param texts - Texts to search.
 * @param re - Global pattern.
 * @param max - Most forms returned.
 * @returns The forms, most used first.
 */
function topForms(texts: readonly string[], re: RegExp, max: number): string[] {
  const counts = new Map<string, number>();
  for (const t of texts) {
    for (const m of t.matchAll(re))
      counts.set(m[0].toLowerCase(), (counts.get(m[0].toLowerCase()) ?? 0) + 1);
  }
  return [...counts]
    .sort((a, b) => b[1] - a[1])
    .slice(0, max)
    .map(([form]) => form);
}

/** How often someone uses a slur or mothers people, from {@link edgeStats}. */
export interface EdgeStats {
  /** Share of replies with a slur ({@link SLUR_RE}). */
  slur: number;
  /** Their slurs, most used first, at most three. */
  slurForms: string[];
  /** Share of replies telling someone to sleep, rest or take care ({@link MOTHER_RE}). */
  mother: number;
}

/**
 * Measure slur and mothering rates over replies.
 * @param replies - Reply texts.
 * @returns The shares, and the slurs used most.
 */
export function edgeStats(replies: readonly string[]): EdgeStats {
  const share = (re: RegExp): number =>
    replies.length ? replies.filter((r) => r.search(re) >= 0).length / replies.length : 0;
  return {
    slur: share(SLUR_RE),
    slurForms: topForms(replies, SLUR_RE, 3),
    mother: share(MOTHER_RE),
  };
}
