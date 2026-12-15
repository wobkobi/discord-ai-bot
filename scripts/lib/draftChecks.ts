// scripts/lib/draftChecks.ts
// Checks a drafted persona against the messages it was drawn from. The description is always in
// front of the bot, which works whatever it names into unrelated replies, so it may hold no
// phrase, topic, name or rate; and a trait seen on a day or two is a moment, not the person. Pure.

import type { JSONSchema7 } from "ai";
import { closedObject, listOf } from "./jsonShape";
import { properNames } from "./parrot";
import { countQuotes, phraseWords } from "./phraseStats";

/** Fewest distinct days of real messages behind a trait or a note. */
export const CHECK_MIN_DAYS = 3;

/** One claim the draft makes about the person, with the numbered exchanges that show it. */
export interface DraftedTrait {
  trait: string;
  evidence: number[];
}

/** A topic note as drafted: `from` is still a username. */
export interface DraftedNote {
  words: string[];
  from?: string;
  note: string;
  evidence: number[];
}

/** Everything the drafting model returns. */
export interface PersonaDraft {
  baseDescription: string;
  caricature: string;
  traits: DraftedTrait[];
  topicNotes: DraftedNote[];
}

/** Shape of the drafting model's answer, read by {@link readDraft}. */
export const DRAFT_SCHEMA: JSONSchema7 = closedObject({
  traits: listOf(
    closedObject({ trait: { type: "string" }, evidence: listOf({ type: "integer" }) }),
  ),
  baseDescription: { type: "string" },
  topicNotes: listOf(
    closedObject(
      {
        from: { type: "string" },
        words: listOf({ type: "string" }),
        note: { type: "string" },
        evidence: listOf({ type: "integer" }),
      },
      ["from"],
    ),
  ),
  caricature: { type: "string" },
});

/** What a draft is checked against. */
export interface CheckEvidence {
  /** When each numbered exchange shown to the model was sent, in ms. */
  shownAt: ReadonlyMap<number, number>;
  /** Start of the recent window, in ms: a trait with nothing since then is one they dropped. */
  since: number;
  /** The person's own messages, with when each was sent. */
  own: ReadonlyArray<{ text: string; at: number }>;
  /** Phrases they repeat, which only the example messages may carry. */
  phrases: readonly string[];
  /** Words the group uses that they don't: a note on one has no messages of theirs behind it. */
  groupWords: readonly string[];
  /** Text of --about, the person's own word, so a note on it needs no messages. */
  about: string;
  /** Usernames of the friends they talk to. */
  friends: readonly string[];
  /** Words the description may hold though they are on the phrase list: the slurs they use. */
  allowed: readonly string[];
}

/** One thing wrong with a draft. */
export interface DraftFlag {
  /** Which part, such as "baseDescription" or the trait itself. */
  where: string;
  problem: string;
}

/**
 * Words joined by single spaces with one at each end, so a phrase is found as whole words only.
 * @param text - Any text.
 * @returns Such as " hop on now ".
 */
function spaced(text: string): string {
  return ` ${phraseWords(text).join(" ")} `;
}

/**
 * What is wrong with when something happened: too few days, or none of them recent.
 * @param times - When each piece of evidence was sent, in ms.
 * @param since - Start of the recent window, in ms.
 * @returns The problem, or null when it holds up.
 */
function thin(times: readonly number[], since: number): string | null {
  const days = new Set(times.map((at) => new Date(at).toISOString().slice(0, 10))).size;
  if (days < CHECK_MIN_DAYS) {
    return `shown on ${days} ${days === 1 ? "day" : "days"}, under ${CHECK_MIN_DAYS}`;
  }
  return times.some((at) => at >= since) ? null : "not shown in their recent messages";
}

/**
 * Things a text that is always in the prompt must not name.
 * @param text - The description or the caricature.
 * @param draft - The draft it belongs to, for its notes' words.
 * @param evidence - The phrases, friends and allowed words.
 * @returns Each problem, worded for the model.
 */
function namedIn(text: string, draft: PersonaDraft, evidence: CheckEvidence): string[] {
  const words = spaced(text);
  const allowed = new Set(evidence.allowed.map((w) => phraseWords(w).join(" ")));
  const listed = (terms: readonly string[]): string[] => [
    ...new Set(
      terms
        .map((t) => phraseWords(t).join(" "))
        .filter((t) => t && !allowed.has(t) && words.includes(` ${t} `)),
    ),
  ];
  const quote = (terms: readonly string[]): string => terms.map((t) => `"${t}"`).join(", ");
  const friends = listed(evidence.friends);
  const topics = listed([...draft.topicNotes.flatMap((n) => n.words), ...properNames(text)]).filter(
    (t) => !friends.includes(t),
  );
  const phrases = listed(evidence.phrases).filter((p) => !topics.includes(p));
  const quotes = countQuotes(text, []).map((q) => q.quote);
  const emotes = text.match(/:\w{2,}:/g) ?? [];
  const rates = text.match(/\b1 in \d+|\b\d+(?:\.\d+)?\s?%/g) ?? [];
  return [
    phrases.length ? `uses phrases they repeat: ${quote(phrases)}` : "",
    topics.length ? `names subjects that belong in topicNotes: ${quote(topics)}` : "",
    friends.length ? `names friends, who belong in topicNotes: ${quote(friends)}` : "",
    quotes.length ? `quotes a line: ${quote(quotes)}` : "",
    emotes.length ? `names emotes: ${emotes.join(", ")}` : "",
    rates.length ? `gives a rate: ${rates.join(", ")}` : "",
  ].filter(Boolean);
}

/**
 * Check a draft. A trait, or a note about a friend, stands on the exchanges it cites; a note with
 * words stands on the person's own messages holding one, counted here rather than taken from the
 * model. Notes on what they stay out of, or on something from --about, need no messages.
 * @param draft - The draft.
 * @param evidence - What it is checked against.
 * @returns Every flag, the description's first; empty when it holds up.
 */
export function checkDraft(draft: PersonaDraft, evidence: CheckEvidence): DraftFlag[] {
  const cited = (numbers: readonly number[]): number[] =>
    numbers.flatMap((n) => evidence.shownAt.get(n) ?? []);
  const about = spaced(evidence.about);
  const group = new Set(evidence.groupWords);
  const exempt = (n: DraftedNote): boolean =>
    n.words.some((w) => {
      const term = phraseWords(w);
      return (
        term.length > 0 &&
        (about.includes(` ${term.join(" ")} `) ||
          term.some((t) => group.has(t.replaceAll("'", ""))))
      );
    });
  const own = evidence.own.map((m) => ({ at: m.at, words: spaced(m.text) }));
  const saidAt = (terms: readonly string[]): number[] => {
    const wanted = terms.map((t) => ` ${phraseWords(t).join(" ")} `).filter((t) => t.trim());
    return own.filter((m) => wanted.some((t) => m.words.includes(t))).map((m) => m.at);
  };
  return [
    ...(["baseDescription", "caricature"] as const).flatMap((where) =>
      namedIn(draft[where], draft, evidence).map((problem) => ({ where, problem })),
    ),
    ...draft.traits.flatMap((t) => {
      const problem = thin(cited(t.evidence), evidence.since);
      return problem ? [{ where: `trait "${t.trait}"`, problem }] : [];
    }),
    ...draft.topicNotes.flatMap((n) => {
      const where = `note on ${[...(n.from ? [n.from] : []), ...n.words].join(", ") || "nothing"}`;
      if (!n.from && !n.words.length) return [{ where, problem: "nothing brings it up" }];
      if (exempt(n)) return [];
      const problem = thin(n.from ? cited(n.evidence) : saidAt(n.words), evidence.since);
      return problem ? [{ where, problem }] : [];
    }),
  ];
}

/**
 * Read the model's answer as a draft. Curly quotes and long dashes go plain, since the bot copies
 * the sheet's typography, and an entry missing its text is dropped.
 * @param text - The answer, JSON.
 * @returns The draft.
 * @throws {SyntaxError} When the answer is not JSON.
 * @throws {Error} When it has no baseDescription.
 */
export function readDraft(text: string): PersonaDraft {
  const raw = JSON.parse(text || "{}") as Record<string, unknown>;
  const plain = (v: unknown): string =>
    typeof v === "string"
      ? v
          .replace(/[‘’]/g, "'")
          .replace(/[“”]/g, '"')
          .replace(/[ \t]*[–—][ \t]*/g, " - ")
          .trim()
      : "";
  const list = (v: unknown): Array<Record<string, unknown>> =>
    Array.isArray(v)
      ? v.filter((x): x is Record<string, unknown> => typeof x === "object" && x !== null)
      : [];
  const numbers = (v: unknown): number[] =>
    Array.isArray(v) ? v.map(Number).filter(Number.isInteger) : [];
  const baseDescription = plain(raw.baseDescription);
  if (!baseDescription) throw new Error("The model returned no baseDescription");
  return {
    baseDescription,
    // Asked for as lines, which some models send as an array
    caricature: plain(Array.isArray(raw.caricature) ? raw.caricature.join("\n") : raw.caricature),
    traits: list(raw.traits)
      .map((t) => ({ trait: plain(t.trait), evidence: numbers(t.evidence) }))
      .filter((t) => t.trait),
    topicNotes: list(raw.topicNotes)
      .map((n) => ({
        words: Array.isArray(n.words) ? n.words.map(plain).filter(Boolean) : [],
        ...(plain(n.from) ? { from: plain(n.from) } : {}),
        note: plain(n.note),
        evidence: numbers(n.evidence),
      }))
      .filter((n) => n.note),
  };
}
