// Hides swears from the reply model as tokens like {S1}, so it stops softening them, and puts
// the real words back in its reply.

import type { PromptMessage } from "@/services/ai/client";

/**
 * Lookalikes typed in place of a letter ("sh1t", "a$$", "fvck", "f*ck"); a letter not listed
 * matches only itself. Digits stand in only for i and o: "4" for a or "5" for s would catch
 * names like "A55".
 */
const LOOKALIKE: Record<string, string> = {
  a: "a@",
  e: "e3",
  i: "i1!*",
  o: "o0",
  s: "s$",
  u: "uv*",
};

/** Dots, dashes or underscores between letters, as in "f.u.c.k" or "s-h-i-t". */
const GAP = String.raw`[.\-_]*`;

/**
 * A regex source for a word typed loosely: each letter stretched ("fuuuck"), swapped for a
 * lookalike, and split from the next by {@link GAP}.
 * @param word - The plain word, lower case.
 * @returns The regex source.
 */
function loose(word: string): string {
  return [...word]
    .map((c) => {
      const alts = LOOKALIKE[c];
      return alts ? `[${alts.replace(/[$*]/g, String.raw`\$&`)}]+` : `${c}+`;
    })
    .join(GAP);
}

/**
 * Slurs blocked outright, one regex source per word, as typed in chat: stretched, punctuated or
 * lookalike letters ("niiigger", "n.i.g.g.e.r", "n1gg3r") and plurals. Unlike the swear list,
 * patterns take no `\w*` wrapper, so "mong" and "tard" match whole words only and stay clear of
 * "mongoose" and "bastard". Neutral identity terms ("jew", "jewish") are left out and handled by
 * the flag-only list. Ambiguous words ("jap", "homo", "queer", "cracker") are left out too: they
 * are too common in ordinary speech to delete on sight.
 */
const SWEAR_PATTERNS = [
  String.raw`${loose("nigger")}s?`,
  String.raw`${loose("nigga")}s?`,
  String.raw`${loose("nibba")}s?`,
  String.raw`${loose("coon")}s?`,

  // Anti-Asian
  String.raw`${loose("chink")}s?`,
  String.raw`${loose("gook")}s?`,

  // Anti-Latino and Italian
  String.raw`${loose("spic")}s?`,
  String.raw`${loose("wetback")}s?`,
  String.raw`${loose("beaner")}s?`,
  String.raw`${loose("wop")}s?`,
  String.raw`${loose("dago")}s?`,

  // Anti-Middle Eastern and South Asian
  String.raw`${loose("paki")}s?`,
  String.raw`${loose("towelhead")}s?`,
  String.raw`${loose("raghead")}s?`,

  // Antisemitic
  String.raw`${loose("kike")}s?`,
  String.raw`${loose("yid")}s?`,

  // Homophobic and transphobic
  String.raw`${loose("fag")}(?:${loose("got")})?s?`,
  String.raw`${loose("dyke")}s?`,
  String.raw`${loose("trann")}(?:y|ie)s?`,
  String.raw`${loose("shemale")}s?`,
  String.raw`${loose("poof")}s?`,

  // Ableist
  String.raw`${loose("retard")}(?:ed|s)?`,
  String.raw`${loose("spaz")}s?`,
  String.raw`${loose("mong")}s?`,
  String.raw`${loose("tard")}s?`,
];

/**
 * Edges are lookarounds, not `\b`: a word that starts or ends on a symbol ("$hit", "a$$") has no
 * `\b` there.
 */
const SWEAR_RE = new RegExp(String.raw`(?<!\w)(?:${SWEAR_PATTERNS.join("|")})(?!\w)`, "i");

/**
 * The swears seen in one request, in order of first appearance: token {S1} is `forms[0]`. Each
 * form is the exact text typed ("Fuck", "FUCKIN", "fuuuck" are three forms), so the word goes
 * back the way it was typed.
 */
export interface SwearMask {
  forms: string[];
}

/**
 * Text passed through untouched (links, Discord emotes and mentions, `:emote:` names) in the
 * first group, or a swear in the second. Matching both in one pass means a swear inside a link
 * or an emote name is never reached.
 */
const MASK_RE = new RegExp(
  String.raw`(https?:\/\/\S+|<a?:\w+:\d+>|<[@#][!&]?\d+>|:\w+:)|(${SWEAR_RE.source})`,
  "gi",
);

/**
 * A token as the model writes it back, braces required but case and inner spaces loose
 * ("{s1}", "{ S1 }"). The optional trailing space is swallowed with an unknown token, so
 * "a {S9} b" becomes "a b".
 */
const TOKEN_RE = /\{\s*s\s*(\d+)\s*\}( ?)/gi;

/** Appended to the first system message whenever swears are masked; fixed text keeps the prompt cache stable. */
export const SWEAR_TOKEN_NOTE =
  "Swear words here are written as tokens such as {S1}: each token is one swear, spelt the way it was typed. To use one, write its token exactly, braces included.";

/**
 * Start an empty mask for one request.
 * @returns A mask with no swears yet.
 */
export function createSwearMask(): SwearMask {
  return { forms: [] };
}

/**
 * Replace each swear in a text with its token, adding new forms to the mask.
 * @param text - Any prompt text.
 * @param mask - The request's mask; grows as new forms are seen.
 * @returns The text with swears as tokens.
 */
export function maskText(text: string, mask: SwearMask): string {
  return text.replace(MASK_RE, (match: string, kept: string | undefined) => {
    if (kept) return kept;
    let index = mask.forms.indexOf(match);
    if (index === -1) index = mask.forms.push(match) - 1;
    return `{S${index + 1}}`;
  });
}

/**
 * Mask every text in a request, string content and text blocks alike; images and files are
 * left as they are.
 * @param messages - The request messages, in order, so token numbers follow first appearance.
 * @param mask - The request's mask.
 * @returns New messages; the input is not changed.
 */
export function maskMessages(messages: readonly PromptMessage[], mask: SwearMask): PromptMessage[] {
  return messages.map((message) => ({
    ...message,
    content:
      typeof message.content === "string"
        ? maskText(message.content, mask)
        : message.content.map((block) =>
            block.type === "text" ? { ...block, text: maskText(block.text, mask) } : block,
          ),
  }));
}

/**
 * Put the typed swears back in the model's reply. A suffix the model glued on stays ("{S2}ing"),
 * and a token the mask doesn't know is dropped with one following space.
 * @param text - The model's reply.
 * @param mask - The mask the request was sent with.
 * @returns The reply with real words.
 */
export function unmaskText(text: string, mask: SwearMask): string {
  return text.replace(TOKEN_RE, (_match: string, num: string, space: string) => {
    const form = mask.forms[Number(num) - 1];
    return form === undefined ? "" : form + space;
  });
}
