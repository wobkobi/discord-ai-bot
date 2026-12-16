// The titles of links a person posted. Some people share far more about a subject than they type,
// so the words of their messages alone miss it. Pure.

import { cleanContent, type DceExport, RELAY_RE } from "@/utils/dceExchanges";
import { plainPreview } from "@/utils/urlExtractor/previewText";

/** A shared link's title, with when it was posted. */
export interface SharedTitle {
  text: string;
  at: number;
}

/** Longest title kept; enough to say what it is about. */
const TITLE_MAX_CHARS = 120;

/** GIF and file hosts, whose embeds say what a picture shows and not what someone follows. */
const MEDIA_HOST_RE = /\/\/(?:[\w-]+\.)*(?:tenor|giphy|klipy|discordapp)\.(?:com|net)\//i;

/**
 * Titles of the links someone posted, a link bot's repost of theirs included. A social post's
 * title is only who wrote it, so the start of its text follows. Titles that differ only in numbers or
 * punctuation, as a daily series does, are kept once.
 * @param exports - Parsed exports, read with `keepAttachments`.
 * @param targetId - The person's user ID.
 * @returns The different titles, newest first.
 */
export function sharedTitles(exports: readonly DceExport[], targetId: string): SharedTitle[] {
  const messages = exports.flatMap((e) => e.messages);
  const names = new Set(
    messages
      .filter((m) => m.author.id === targetId)
      .flatMap((m) => [m.author.name, m.author.nickname ?? ""])
      .filter(Boolean)
      .map((n) => n.toLowerCase()),
  );
  const theirs = messages.filter((m) => {
    if (!m.embeds?.length) return false;
    if (m.author.id === targetId) return true;
    const sharer = m.author.isBot ? RELAY_RE.exec(cleanContent(m))?.[1] : undefined;
    return sharer !== undefined && names.has(sharer.trim().toLowerCase());
  });
  const seen = new Set<string>();
  return theirs
    .flatMap((m) =>
      m.embeds!.flatMap((e) => {
        // The page's own address comes first; its picture is often served from Discord's proxy
        if (MEDIA_HOST_RE.test(e.urls[0] ?? "")) return [];
        // "Some Name (@handle)" is how tweet previews are titled
        const bare = !e.title || /\(@\w+\)/.test(e.title);
        const text = [e.title, bare ? e.description : undefined]
          .map((part) => plainPreview(part ?? ""))
          .filter(Boolean)
          .join(": ")
          .slice(0, TITLE_MAX_CHARS)
          .replace(/[\uD800-\uDBFF]$/, "");
        return text ? [{ text, at: Date.parse(m.timestamp) }] : [];
      }),
    )
    .sort((a, b) => b.at - a.at)
    .filter(({ text }) => {
      const key = text.toLowerCase().replace(/[^\p{L}]+/gu, "");
      if (!key || seen.has(key)) return false;
      seen.add(key);
      return true;
    });
}
