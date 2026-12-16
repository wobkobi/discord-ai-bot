// src/utils/urlExtractor/previewText.ts
// Plain text out of a Discord link preview. Link fixers write theirs in markdown and end it with
// the post's like and reply counts. Shared by the live bot and the persona builder.

/** Invisible joiners and blanks link fixers pad their lines with. */
const PADDING_RE = /\p{Default_Ignorable_Code_Point}/gu;

/**
 * The run of counts a link fixer ends a post with, such as "💬 75 🔁 133 ❤ 2.1K", or the bare icon
 * or open bracket left where the text was cut short. Only a run reaching the end counts: a post
 * may use the same icons in its own words.
 */
const END_COUNTS_RE =
  /(?:[\s*]*(?:💬|🔁|❤|💜|👁|👀)\s*[\d.,]+[km]?)+[\s*[]*(?:💬|🔁|❤|💜|👁|👀)?[\s*\]]*$|[\s*[]*(?:💬|🔁)[\s\]]*$/iu;

/** The same run put before the text instead; two or more, so "❤ 2 cats" keeps its words. */
const START_COUNTS_RE = /^(?:[\s*]*(?:💬|🔁|❤|💜|👁|👀)\s*[\d.,]+[km]?\b){2,}[\s*]*/iu;

/**
 * Reduce preview text to one plain line: link markup becomes its label, bare links, escapes,
 * bold marks and quote arrows go, and so do the counts around the post.
 * @param text - A preview's title or description.
 * @returns The plain text, empty when nothing is left.
 */
export function plainPreview(text: string): string {
  return (
    text
      .replace(PADDING_RE, "")
      // A label keeps its words; the address may be cut off where the text was shortened
      .replace(/\[([^\]]*)\]\(\S*?(?:\)|$)/g, "$1")
      .replace(/https?:\/\/\S+/g, " ")
      .replace(/\\(_|[^\w\s]|$)/g, "$1")
      .replace(/\*\*|__|^\s*>\s?/gm, " ")
      .replace(/\s+/g, " ")
      .replace(END_COUNTS_RE, "")
      .replace(START_COUNTS_RE, "")
      .trim()
  );
}
