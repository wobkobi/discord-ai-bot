// Calling someone by name in a reply ("john you're wrong", "it's still time john", "yeah,
// john, it is"), as opposed to talking about them ("i told john"). The builder measures how
// often the person does it; the bot holds its replies to that share, as the model ends reply
// after reply with the name of whoever it answers.

import type { ShareWindow } from "@/services/promptFormat";

/** Links are stripped first: a name inside a URL is not someone being addressed. */
const URL_RE = /https?:\/\/\S+/g;

/**
 * A name as matched: lower case, letters, digits and single spaces, so "John🦙" and
 * "john" are the same name.
 * @param name - A username, nickname or name from the people list.
 * @returns The form, or "" when fewer than two letters are left.
 */
export function addressForm(name: string): string {
  const form = name
    .toLowerCase()
    .replace(/[^\p{L}\p{N} ]+/gu, " ")
    .replace(/\s+/g, " ")
    .trim();
  return (form.match(/\p{L}/gu)?.length ?? 0) >= 2 ? form : "";
}

/**
 * One name as a pattern body that can't match inside a longer word, an `@mention` ("@john") or a
 * possessive ("john's"): those name the person without speaking to them. Its words may be
 * joined by whatever {@link addressForm} turned into a space, so "tom_w" and "mary-jane" match
 * as they are written.
 * @param form - From {@link addressForm}.
 * @returns The pattern source.
 */
function namePattern(form: string): string {
  const words = form.split(" ").map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  return `(?<![\\p{L}\\p{N}@])(?<!\\p{L}['’])${words.join("[\\s_.'’-]+")}(?![\\p{L}\\p{N}]|['’]\\p{L})`;
}

/**
 * Whether a reply addresses someone by name. Any known name set off by a comma counts (", john"
 * closing a line, "john," opening one, ", john," inside one). A bare name opening or closing
 * a line counts only for the person being answered: "john is right" said to someone else
 * talks about John, while a reply to John that starts or ends with his name speaks to him.
 * @param reply - The reply.
 * @param names - Every known name of the people in the chat.
 * @param answered - Names of the person being answered; may be empty.
 * @returns True when it calls someone by name.
 */
export function addressesByName(
  reply: string,
  names: readonly string[],
  answered: readonly string[],
): boolean {
  const forms = [...new Set(names.map(addressForm).filter(Boolean))];
  const own = [...new Set(answered.map(addressForm).filter(Boolean))];
  if (!forms.length && !own.length) return false;
  const lines = reply
    .replace(URL_RE, "")
    .toLowerCase()
    .split("\n")
    .map((l) => l.trim())
    .filter(Boolean);
  const set = forms.map(
    (f) =>
      new RegExp(`^${namePattern(f)}\\s*,|,\\s*${namePattern(f)}\\s*(?:,|[^\\p{L}\\p{N}]*$)`, "u"),
  );
  const bare = own.map(
    (f) => new RegExp(`^${namePattern(f)}|${namePattern(f)}[^\\p{L}\\p{N}]*$`, "u"),
  );
  return lines.some((l) => set.some((re) => re.test(l)) || bare.some((re) => re.test(l)));
}

/** Replies to other people that must open or close with a display name to call it a word. */
const WORD_NAME_MIN_REPLIES = 2;

/**
 * Whether a display name reads as the person's own word: their replies to other people open
 * or close a line with it ({@link addressesByName}'s bare test) at least
 * {@link WORD_NAME_MIN_REPLIES} times. A display name is whatever its owner typed, so "bro" or
 * "idk" said to anyone is the person's word, not someone being named.
 * @param name - The display name.
 * @param repliesToOthers - The person's replies to anyone but the name's owner.
 * @returns True when it reads as a word.
 */
export function readsAsWord(name: string, repliesToOthers: Iterable<string>): boolean {
  const form = addressForm(name);
  if (!form) return false;
  // Built once here: addressesByName would build it again for every reply
  const edge = new RegExp(`^${namePattern(form)}|${namePattern(form)}[^\\p{L}\\p{N}]*$`, "u");
  let edges = 0;
  for (const reply of repliesToOthers) {
    const lines = reply.replace(URL_RE, "").toLowerCase().split("\n");
    if (lines.some((l) => edge.test(l.trim())) && ++edges >= WORD_NAME_MIN_REPLIES) return true;
  }
  return false;
}

/** An emoji as written in a name: a pictograph with its skin tone and joined parts, or a flag. */
const NAME_EMOJI_RE =
  /\p{Extended_Pictographic}(?:\p{Emoji_Modifier}|\uFE0F|\u200D\p{Extended_Pictographic})*|\p{Regional_Indicator}{2}/gu;

/**
 * One name as {@link namePattern} matches it, plus any emoji the name itself holds on either
 * side, so "John🦙" written in a reply comes off whole rather than leaving the llama behind.
 * @param name - A name as its owner wrote it.
 * @returns The pattern source, or "" when the name has no form.
 */
function namePatternWithEmoji(name: string): string {
  const form = addressForm(name);
  if (!form) return "";
  const emoji = [...new Set(name.match(NAME_EMOJI_RE) ?? [])].map((e) =>
    e.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"),
  );
  if (!emoji.length) return namePattern(form);
  const any = `(?:${emoji.join("|")})`;
  return `(?:${any}\\s*)*${namePattern(form)}(?:\\s*${any})*`;
}

/** Private-use characters standing in for a link while names are matched around it. */
const LINK_OPEN = "\uE000";
const LINK_CLOSE = "\uE001";

/**
 * Take a name off the start of the reply's first line and the end of its last, with the comma
 * that sets it off. A leading name goes only when a comma or the line's end follows it, since
 * "john is right" has him as its subject; a name anywhere else stays, and so does one inside a
 * link. An emoji that is part of the name goes with it. A line left with no letter, digit or
 * emoji is dropped.
 * @param reply - The reply.
 * @param answered - Names of the person being answered.
 * @returns The reply without the name, or unchanged when that would leave nothing.
 */
export function stripAddress(reply: string, answered: readonly string[]): string {
  const patterns = [...new Set(answered.map(namePatternWithEmoji).filter(Boolean))];
  if (!patterns.length) return reply;
  // Links are swapped for numbered slots, which read as a word to the name patterns
  const links: string[] = [];
  const masked = reply.replace(URL_RE, (url) => {
    links.push(url);
    return `${LINK_OPEN}${links.length - 1}${LINK_CLOSE}`;
  });
  // Case-insensitive, as the forms are lower case and the model capitalises names
  const name = `(?:${patterns.join("|")})`;
  const lines = masked.split("\n");
  const first = lines.findIndex((l) => /\p{L}/u.test(l));
  const last = lines.findLastIndex((l) => /\p{L}/u.test(l));
  if (first < 0) return reply;
  const before = lines[first]!;
  lines[first] = before.replace(new RegExp(`^(\\s*)${name}\\s*(?:,\\s*|$)`, "iu"), "$1");
  const led = lines[first] !== before;
  lines[last] = lines[last]!.replace(new RegExp(`[\\s,]*${name}(?=[^\\p{L}\\p{N}]*$)`, "iu"), "");
  const kept = lines.filter(
    (l, i) => (i !== first && i !== last) || /[\p{L}\p{N}\p{Extended_Pictographic}]/u.test(l),
  );
  // The sentence opened with a capital on the name, so its new first word takes one
  const opener = kept.findIndex((l) => /\p{L}/u.test(l));
  if (led && opener >= 0 && /^\s*\p{Lu}/u.test(before)) {
    kept[opener] = kept[opener]!.replace(
      /^(\s*)(\p{Ll})/u,
      (_m, lead: string, ch: string) => lead + ch.toUpperCase(),
    );
  }
  const out = kept.join("\n").replace(/\uE000(\d+)\uE001/g, (_m, i: string) => links[Number(i)]!);
  return /\p{L}/u.test(out.replace(URL_RE, "")) ? out : reply;
}

/**
 * Hold names to the person's measured share across a run of replies, the way commas are held:
 * a reply that calls the person answered by name keeps it only while the replies sent lately
 * are under theirs; past that the name comes off the start or end. The window is read, not
 * updated: the reply counts once it is sent, by what it holds then.
 * @param text - The reply.
 * @param answered - Names of the person being answered.
 * @param share - Share of the person's real replies that call someone by name.
 * @param window - Names in the persona's recently sent replies.
 * @returns The reply, with the name or without.
 */
export function matchNameShare(
  text: string,
  answered: readonly string[],
  share: number,
  window: ShareWindow,
): string {
  if (!addressesByName(text, answered, answered) || window.under(share)) return text;
  return stripAddress(text, answered);
}
