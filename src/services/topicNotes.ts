// src/services/topicNotes.ts
// Picks which of a persona's topic notes one reply is shown. A model told about a game or a
// friend brings it up unprompted, so each note waits until the chat is on its subject. Pure.

import type { TopicNote } from "@/types/persona";

/** Most notes one reply is shown, so a busy chat can't turn them back into a standing list. */
export const MAX_TOPIC_NOTES = 3;

/** Links and pings, whose words nobody said: a GIF link spells out its subject in the URL. */
const LINK_OR_PING_RE = /https?:\/\/\S+|www\.\S+|@\S+/gi;

/**
 * Whether a text holds a word or phrase whole, ignoring case, apostrophe style and spacing. A
 * phrase also matches run together or hyphenated, as people type "onepiece" for "one piece".
 * @param text - The text to search.
 * @param word - The word or phrase.
 * @returns True when it is there, never as part of a longer word.
 */
function mentions(text: string, word: string): boolean {
  const escaped = word
    .trim()
    .replace(/[‘’`]/g, "'")
    .replace(/[.*+?^${}()|[\]\\]/g, "\\$&")
    .replace(/\s+/g, "[\\s-]*");
  return (
    escaped !== "" &&
    new RegExp(`(?<![\\p{L}\\p{N}])${escaped}(?![\\p{L}\\p{N}])`, "iu").test(
      text.replace(/[‘’`]/g, "'"),
    )
  );
}

/**
 * The notes the chat has brought up: those about the speaker first, then those whose words
 * appear outside a link or a ping, each in file order. Pass only what other people said: a note
 * the bot's own last reply could bring back would keep itself alive for the rest of the thread.
 * @param notes - The persona's notes.
 * @param said - The message being answered and the lines just before it, the bot's left out.
 * @param speakerId - User ID of the person being answered.
 * @returns Up to {@link MAX_TOPIC_NOTES} note texts.
 */
export function pickTopicNotes(
  notes: readonly TopicNote[],
  said: readonly string[],
  speakerId?: string,
): string[] {
  const text = said.join("\n").replace(LINK_OR_PING_RE, " ");
  const aboutSpeaker = notes.filter((n) => n.from !== undefined && n.from === speakerId);
  const onTopic = notes.filter(
    (n) => !aboutSpeaker.includes(n) && n.words?.some((w) => mentions(text, w)),
  );
  return [...aboutSpeaker, ...onTopic].slice(0, MAX_TOPIC_NOTES).map((n) => n.note);
}
