// scripts/lib/nameAddress.ts
// Calling someone by name in a reply ("john you're wrong", "it's still time john", "yeah,
// john, it is"), as opposed to talking about them ("i told john"). The audit compares how often
// the bot and the real person do it to whoever they answer.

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
