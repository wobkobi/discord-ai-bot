// Picks the older exchanges that fill a bank's topics: the bank holds only the person's newest
// replies, and much of what they said about their own subjects is older. Pure.

import { mentionTest } from "@/services/topicNotes";
import type { TopicNote } from "@/types/persona";
import type { TimedExchange } from "@/utils/dceExchanges";

/** Most older exchanges kept per topic: several times what one reply can be shown. */
export const OLDER_PER_TOPIC = 15;

/**
 * The topic notes with words in a persona file.
 * @param sheet - The parsed file.
 * @returns The notes; empty when it has none.
 */
export function sheetTopicNotes(sheet: unknown): TopicNote[] {
  const notes = (sheet as { topicNotes?: unknown } | null)?.topicNotes;
  if (!Array.isArray(notes)) return [];
  return (notes as Array<Partial<TopicNote> | null>).flatMap((n) => {
    const words = Array.isArray(n?.words)
      ? n.words.filter((w) => typeof w === "string" && w.trim())
      : [];
    return words.length ? [{ words, note: n?.note ?? "" }] : [];
  });
}

/**
 * The older exchanges to add for each topic note: those where the person names the subject first,
 * then those where someone else does, newest first in each. An exchange on two topics is kept
 * once and counts towards both.
 * @param notes - The sheet's topic notes; one about a friend has no words and adds nothing.
 * @param exchanges - Every exchange of the person's, newest first.
 * @param inBank - Replies the bank already holds.
 * @param perTopic - Most to keep per note.
 * @returns The exchanges, newest first.
 */
export function pickOlderExchanges(
  notes: readonly TopicNote[],
  exchanges: readonly TimedExchange[],
  inBank: readonly string[],
  perTopic = OLDER_PER_TOPIC,
): TimedExchange[] {
  const held = new Set(inBank.map((reply) => reply.toLowerCase()));
  const spare = exchanges.filter((ex) => !held.has(ex.reply.toLowerCase()));
  const chosen = new Set<TimedExchange>();
  for (const { words } of notes) {
    if (!words?.length) continue;
    const names = mentionTest(words);
    const theirs = spare.filter((ex) => names(ex.reply));
    const others = spare.filter(
      (ex) => !names(ex.reply) && ex.context.some((line) => names(line.text)),
    );
    for (const ex of [...theirs, ...others].slice(0, perTopic)) chosen.add(ex);
  }
  return spare.filter((ex) => chosen.has(ex));
}
