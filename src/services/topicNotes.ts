// src/services/topicNotes.ts
// Picks which of a persona's topic notes one reply is shown. A model told about a game or a
// friend brings it up unprompted, so each note waits until the chat is on its subject. The same
// words find the real exchanges on that subject. Pure.

import type { ExampleExchange } from "@/types/exampleBank";
import type { TopicNote } from "@/types/persona";

/** Most notes one reply is shown, so a busy chat can't turn them back into a standing list. */
export const MAX_TOPIC_NOTES = 3;

/** Links and pings, whose words nobody said: a GIF link spells out its subject in the URL. */
const LINK_OR_PING_RE = /https?:\/\/\S+|www\.\S+|@\S+/gi;

/**
 * A test for a text holding any of some words or phrases whole, ignoring case, apostrophe style
 * and spacing, and reading nothing from links and pings. A phrase also matches run together or
 * hyphenated, as people type "onepiece" for "one piece". Compiled once, so one test can run over
 * a whole example bank.
 * @param words - The words and phrases.
 * @returns The test; always false with no usable word.
 */
export function mentionTest(words: readonly string[]): (text: string) => boolean {
  const any = words
    .map((word) =>
      word
        .trim()
        .replace(/[‘’`]/g, "'")
        .replace(/[.*+?^${}()|[\]\\]/g, "\\$&")
        .replace(/\s+/g, "[\\s-]*"),
    )
    .filter(Boolean)
    .join("|");
  if (!any) return () => false;
  const re = new RegExp(`(?<![\\p{L}\\p{N}])(?:${any})(?![\\p{L}\\p{N}])`, "iu");
  return (text) => re.test(text.replace(LINK_OR_PING_RE, " ").replace(/[‘’`]/g, "'"));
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
  const aboutSpeaker = notes.filter((n) => n.from !== undefined && n.from === speakerId);
  const onTopic = notesNamedIn(notes, said).filter((n) => !aboutSpeaker.includes(n));
  return [...aboutSpeaker, ...onTopic].slice(0, MAX_TOPIC_NOTES).map((n) => n.note);
}

/**
 * The notes whose words appear in some text.
 * @param notes - The persona's notes.
 * @param said - What other people said.
 * @returns The notes, in file order.
 */
function notesNamedIn(notes: readonly TopicNote[], said: readonly string[]): TopicNote[] {
  const text = said.join("\n");
  return notes.filter((n) => n.words?.length && mentionTest(n.words)(text));
}

/**
 * A test for the real exchanges on whatever the chat has brought up, so a reply about a subject
 * is shown how the person really talks about it.
 * @param notes - The persona's notes.
 * @param said - What other people said, as {@link pickTopicNotes} takes it.
 * @returns Whether an exchange names one of those subjects, or undefined when none came up.
 */
export function onTopicTest(
  notes: readonly TopicNote[],
  said: readonly string[],
): ((exchange: ExampleExchange) => boolean) | undefined {
  const words = notesNamedIn(notes, said).flatMap((n) => n.words ?? []);
  if (!words.length) return undefined;
  const test = mentionTest(words);
  return ({ context, reply }) => test(reply) || context.some((line) => test(line.text));
}
