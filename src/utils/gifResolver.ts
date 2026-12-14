// src/utils/gifResolver.ts
// Resolves the bot's own GIF references to direct, verified GIF URLs via the Giphy API.
// Tenor's public API is shut down, so its links are only recognised here, to be replaced.
// In persona mode a GifSource of the GIFs the person really sent is tried before Giphy.

import { getOptional } from "@/utils/env";
import logger from "@/utils/logger";
import { GifsResult, GiphyFetch, Rating } from "@giphy/js-fetch-api";

/** Rendition set attached to a Giphy result; `@giphy/js-types` is not a direct dependency. */
type GiphyImages = GifsResult["data"][number]["images"];
type GiphyRendition = GiphyImages["downsized"];

/** Content ceiling applied to every Giphy search. */
const GIPHY_RATING: Rating = "r";

/** Results to consider per search; the first that passes validation wins. */
const SEARCH_LIMIT = 5;

/**
 * Discord silently declines to embed very large remote GIFs, so anything above this
 * is downgraded to a smaller rendition rather than sent as-is.
 */
const MAX_EMBED_BYTES = 8 * 1024 * 1024;

/** Abort validation requests that hang rather than stalling the whole reply. */
const HEAD_TIMEOUT_MS = 5_000;

/** Give up on a Giphy search that hangs; the SDK takes no abort signal, so it is raced. */
const SEARCH_TIMEOUT_MS = 5_000;

/**
 * Total time all GIF searches and HEAD checks for one reply may take, across every
 * re-roll. Each search can cost two queries and up to {@link SEARCH_LIMIT} HEAD checks, so
 * without an overall budget a reply with several references could stall for minutes.
 */
export const GIF_LOOKUP_BUDGET_MS = 15_000;

/** Giphy rejects anything longer with HTTP 414, so queries are cut to fit. */
const MAX_QUERY_CHARS = 50;

/** Words kept by the narrowed retry when the full phrase returns nothing. */
const FALLBACK_QUERY_WORDS = 3;

let _client: GiphyFetch | undefined;

/**
 * Read the API key. An unset key is not an error: it switches GIF resolution off, so
 * searches return null and the resolvers strip GIF references they cannot verify.
 * @returns The configured key, or an empty string when GIFs are disabled.
 */
function apiKey(): string {
  return getOptional("GIPHY_API_KEY");
}

/**
 * Returns the shared Giphy client, constructing it on first use.
 * @returns The client, or null when no API key is configured.
 */
function getClient(): GiphyFetch | null {
  const key = apiKey();
  if (!key) return null;
  _client ??= new GiphyFetch(key);
  return _client;
}

/**
 * Strip the Giphy API key from text destined for logs. Fetch errors embed the full
 * request URL - key included - in their message, so raw errors must never be logged.
 * @param text - Error message or other text that may contain the key.
 * @returns The text with any key occurrences replaced.
 */
function redactKey(text: string): string {
  const key = apiKey();
  return key ? text.split(key).join("[redacted]") : text;
}

/**
 * Pick the largest rendition Discord will actually embed. `size` is a byte count as a
 * string and is occasionally absent, in which case the rendition is treated as unknown
 * and skipped in favour of one with a known, in-budget size. When nothing fits, the
 * smallest known size is used, and with no sizes at all the last candidate, which is the
 * smallest rendition by Giphy's design.
 * @param images - The rendition set from a Giphy result.
 * @returns The chosen rendition URL, or null when none is usable.
 */
function pickRendition(images: GiphyImages): string | null {
  const candidates: GiphyRendition[] = [images.original, images.downsized_medium, images.downsized];
  const sized = candidates
    .filter((r) => r?.url)
    .map((r) => ({ url: r.url, bytes: Number(r.size ?? NaN) }));
  const known = sized.filter(({ bytes }) => Number.isFinite(bytes) && bytes > 0);
  const inBudget = known.find(({ bytes }) => bytes <= MAX_EMBED_BYTES);
  if (inBudget) return inBudget.url;
  if (known.length) return known.reduce((a, b) => (b.bytes < a.bytes ? b : a)).url;
  return sized.at(-1)?.url ?? null;
}

/**
 * Milliseconds left before a deadline, floored at zero.
 * @param deadline - Epoch milliseconds.
 * @returns Remaining time.
 */
function remaining(deadline: number): number {
  return Math.max(0, deadline - Date.now());
}

/**
 * Confirm a URL really serves an image before it is put in front of users. Guards against
 * dead CDN entries and against Giphy handing back a non-image asset.
 * @param url - Candidate GIF URL.
 * @param deadline - Epoch milliseconds after which the check is abandoned.
 * @returns True when the URL responds OK with an image content type.
 */
async function isLiveImage(url: string, deadline: number): Promise<boolean> {
  const timeout = Math.min(HEAD_TIMEOUT_MS, remaining(deadline));
  if (timeout <= 0) return false;
  try {
    const res = await fetch(url, {
      method: "HEAD",
      signal: AbortSignal.timeout(timeout),
    });
    const contentType = res.headers.get("content-type") ?? "";
    if (res.ok && contentType.startsWith("image")) return true;
    logger.warn(`[gif] Rejected ${url} status=${res.status} ct=${contentType}`);
  } catch (err: unknown) {
    logger.warn(
      `[gif] HEAD check failed for ${url}: ${err instanceof Error ? err.message : String(err)}`,
    );
  }
  return false;
}

/**
 * Trim a phrase to Giphy's query ceiling, cutting on a word boundary so the last word is
 * not left as a fragment.
 * @param term - Raw search phrase.
 * @returns A phrase of at most {@link MAX_QUERY_CHARS} characters.
 */
function capLength(term: string): string {
  if (term.length <= MAX_QUERY_CHARS) return term;
  const cut = term.slice(0, MAX_QUERY_CHARS);
  const lastSpace = cut.lastIndexOf(" ");
  return (lastSpace > 0 ? cut.slice(0, lastSpace) : cut).trim();
}

/**
 * Run one Giphy search and return the first result that survives validation.
 * @param client - The Giphy client.
 * @param term - Search phrase, already within the length limit.
 * @param deadline - Epoch milliseconds after which the search and its checks are abandoned.
 * @returns A verified GIF URL, or null.
 */
async function searchOnce(
  client: GiphyFetch,
  term: string,
  deadline: number,
): Promise<string | null> {
  const timeout = Math.min(SEARCH_TIMEOUT_MS, remaining(deadline));
  if (timeout <= 0) return null;

  let results;
  let timer: NodeJS.Timeout | undefined;
  try {
    // The SDK cannot be aborted, so a hung request is abandoned (it settles in the
    // background) rather than cancelled
    const timedOut = new Promise<never>((_, reject) => {
      timer = setTimeout(() => reject(new Error(`timed out after ${timeout}ms`)), timeout);
    });
    ({ data: results } = await Promise.race([
      client.search(term, { rating: GIPHY_RATING, limit: SEARCH_LIMIT }),
      timedOut,
    ]));
  } catch (err: unknown) {
    logger.error(
      `[gif] Search failed for "${term}": ${redactKey(err instanceof Error ? err.message : String(err))}`,
    );
    return null;
  } finally {
    clearTimeout(timer);
  }

  for (const gif of results) {
    const url = pickRendition(gif.images);
    if (url && (await isLiveImage(url, deadline))) return url;
  }
  return null;
}

/**
 * Search Giphy and return the first result that survives validation. Long phrases - which
 * link slugs routinely produce - are capped to Giphy's limit, and a phrase that matches
 * nothing is retried on its first few words before giving up.
 * @param query - Keywords to search for.
 * @param deadline - Epoch milliseconds after which no further requests are made.
 * @returns A verified GIF URL, or null when nothing usable was found in time.
 */
export async function searchGif(
  query: string,
  deadline = Date.now() + GIF_LOOKUP_BUDGET_MS,
): Promise<string | null> {
  const client = getClient();
  if (!client) return null;

  const term = capLength(query.trim().replace(/\s+/g, " "));
  if (!term) return null;

  const hit = await searchOnce(client, term, deadline);
  if (hit) return hit;

  const narrowed = term.split(" ").slice(0, FALLBACK_QUERY_WORDS).join(" ");
  if (narrowed !== term) {
    const fallback = await searchOnce(client, narrowed, deadline);
    if (fallback) return fallback;
  }

  logger.warn(`[gif] No verified GIF for "${term}"`);
  return null;
}

/**
 * Turn a GIF page slug into search keywords. Slugs carry a trailing numeric ID and
 * usually a `-gif` suffix, neither of which help a search. Percent-encoded segments are
 * decoded and then dropped - they are typically non-Latin title text that only muddies
 * an English query.
 * @param slug - The slug segment of a GIF page URL.
 * @returns Space-separated keywords.
 */
export function slugToQuery(slug: string): string {
  let decoded = slug;
  try {
    decoded = decodeURIComponent(slug);
  } catch {
    // Malformed escapes are left as-is; the strip below removes them anyway
  }
  return decoded
    .replace(/-\d+$/, "")
    .replace(/-gif$/i, "")
    .split("-")
    .map((word) => word.toLowerCase().replace(/[^a-z0-9]/g, ""))
    .filter(Boolean)
    .join(" ");
}

/**
 * Matches the GIF page links the model may invent (Tenor, Giphy, Klipy); none are verifiable as
 * written, so each is re-searched and replaced with a direct URL or dropped. The slug (group 1) is
 * lazy so it ends where the rest can match: optional trailing slash, optional query or fragment
 * (consumed so no `?foo=bar` is left behind), then whitespace, end of text, or a character that
 * cannot appear in a slug. Backticks are written as \x60.
 */
const GIF_PAGE_PATTERN = String.raw`https?://(?:[\w-]+\.)?(?:tenor\.com/view/|giphy\.com/gifs/|klipy\.com/gifs/)([\w\-%]+?)/?(?:[?#][^\s<>"'*)\]\x60|]*?)?(?=[\s.,!?;:)\]*>"'\x60|]|$)`;

/** Matches the `[GIF: keywords]` placeholder the system prompt asks the model to emit. */
const GIF_PLACEHOLDER_PATTERN = String.raw`\[GIF:\s*([^\]]+)\]`;

/**
 * Where a reply's GIFs can come from besides Giphy: in persona mode, the GIFs the person has
 * really sent. Its links are real, so the resolvers leave them alone.
 */
export interface GifSource {
  /**
   * Pick a GIF for a placeholder's keywords.
   * @param query - The placeholder's keywords.
   * @param timeoutMs - Longest the pick may take, from the caller's GIF deadline.
   * @returns A URL, or null when nothing matches well enough.
   */
  pick(query: string, timeoutMs?: number): Promise<string | null>;
  /**
   * Whether a URL is one of the source's own.
   * @param url - URL as it appears in the reply.
   * @returns True for the source's URLs, whatever query or trailing slash they carry.
   */
  has(url: string): boolean;
}

/**
 * Key a GIF URL for comparison: lower-case host, no query, fragment or trailing slash. Tenor and
 * Giphy add tracking queries, so the same GIF is written several ways.
 * @param url - GIF URL.
 * @returns The key, or the trimmed input when it is not a URL.
 */
export function gifUrlKey(url: string): string {
  try {
    const u = new URL(url.trim());
    return `${u.host.toLowerCase()}${u.pathname.replace(/\/+$/, "")}`;
  } catch {
    return url.trim();
  }
}

/**
 * Build a fresh page-link matcher. These are global regexes, and a shared instance
 * carries `lastIndex` between calls - so `test()` in one function silently makes the
 * next `matchAll()` start mid-string and miss matches.
 * @returns A new global, case-insensitive matcher.
 */
function gifPageRe(): RegExp {
  return new RegExp(GIF_PAGE_PATTERN, "gi");
}

/**
 * Build a fresh placeholder matcher, for the same reason as {@link gifPageRe}.
 * @returns A new global, case-insensitive matcher.
 */
function gifPlaceholderRe(): RegExp {
  return new RegExp(GIF_PLACEHOLDER_PATTERN, "gi");
}

/**
 * True when the text still references a GIF the bot has not verified - either an
 * unresolved placeholder or a page link that was never swapped for a direct URL. Links from
 * `source` are real and do not count.
 * @param text - Reply text to inspect.
 * @param source - GIFs the person really sent, in persona mode.
 * @returns Whether an unverified GIF reference remains.
 */
export function hasUnresolvedGif(text: string, source?: GifSource): boolean {
  if (gifPlaceholderRe().test(text)) return true;
  return Array.from(text.matchAll(gifPageRe())).some((m) => !source?.has(m[0]));
}

/**
 * Collapse the whitespace left behind when a GIF reference is removed from a sentence.
 * @param text - Text with a reference already stripped.
 * @returns Tidied text.
 */
function tidy(text: string): string {
  return text
    .replace(/[ \t]{2,}/g, " ")
    .replace(/[ \t]+\n/g, "\n")
    .trim();
}

/**
 * Remove every GIF placeholder and model-written GIF page link without looking any of them
 * up. Used when lookups are off (no API key) or the per-reply time budget is spent, where
 * a re-roll could not verify anything either.
 * Links from `source` stay.
 * @param text - Reply text.
 * @param source - GIFs the person really sent, in persona mode.
 * @returns The text with all unverified GIF references removed.
 */
export function stripGifReferences(text: string, source?: GifSource): string {
  return tidy(
    text
      .replace(gifPlaceholderRe(), "")
      .replace(gifPageRe(), (link) => (source?.has(link) ? link : "")),
  );
}

/**
 * Replace `[GIF: keywords]` placeholders with GIF URLs: one from `source` when it has a close
 * match, else a verified Giphy search. Without a Giphy key, placeholders the source cannot
 * fill are stripped, since nothing else can be verified.
 * @param text - Reply text that may contain placeholders.
 * @param stripUnresolved - When true, placeholders with no result are removed; when
 *   false they are left in place so the caller can detect the failure and re-roll.
 * @param deadline - Epoch milliseconds after which no further lookups are made.
 * @param source - GIFs the person really sent, tried before Giphy; persona mode only.
 * @returns The text with placeholders resolved, removed, or left pending.
 */
export async function resolveGifPlaceholders(
  text: string,
  stripUnresolved: boolean,
  deadline = Date.now() + GIF_LOOKUP_BUDGET_MS,
  source?: GifSource,
): Promise<string> {
  const matches = Array.from(text.matchAll(gifPlaceholderRe()));
  if (!matches.length) return text;
  const giphy = Boolean(apiKey());
  if (!giphy && !source) return tidy(text.replace(gifPlaceholderRe(), ""));

  let result = text;
  for (const match of matches) {
    const query = (match[1] ?? "").trim();
    let url =
      source && remaining(deadline) > 0 ? await source.pick(query, remaining(deadline)) : null;
    if (!url && giphy) url = await searchGif(query, deadline);
    if (url) result = result.replace(match[0], url);
    else if (stripUnresolved || !giphy) result = result.replace(match[0], "");
  }
  return tidy(result);
}

/**
 * Replace tenor.com/view and giphy.com/gifs page links the model wrote itself with
 * verified direct GIF URLs, searching on the keywords carried in the link slug. Such
 * links are almost always invented and rarely resolve, so an unverified one must never
 * reach the channel - without an API key they are all stripped. Direct CDN links
 * (media.tenor.com, media.giphy.com) are already usable and are left untouched, and so are
 * links from `source`: a Tenor link the person really sent is kept as they sent it.
 * @param text - Reply text that may contain GIF page links.
 * @param stripUnresolved - When true, links with no result are removed; when false they
 *   are left in place so the caller can detect the failure and re-roll.
 * @param deadline - Epoch milliseconds after which no further lookups are made.
 * @param source - GIFs the person really sent, in persona mode.
 * @returns The text with page links resolved, removed, or left pending.
 */
export async function resolveGifLinks(
  text: string,
  stripUnresolved: boolean,
  deadline = Date.now() + GIF_LOOKUP_BUDGET_MS,
  source?: GifSource,
): Promise<string> {
  const matches = Array.from(text.matchAll(gifPageRe()), (m) => ({
    full: m[0],
    slug: m[1] ?? "",
  })).filter(({ full }) => !source?.has(full));
  if (!matches.length) return text;
  if (!apiKey()) return stripGifReferences(text, source);

  const replacements = new Map<string, string | null>();
  for (const { full, slug } of matches) {
    if (replacements.has(full)) continue;
    replacements.set(full, await searchGif(slugToQuery(slug), deadline));
  }

  let result = text;
  for (const [from, to] of replacements) {
    if (to) {
      result = result.replaceAll(from, to);
    } else {
      logger.warn(`[gif] Unresolvable model-written link: ${from}`);
      if (stripUnresolved) result = result.replaceAll(from, "");
    }
  }
  return tidy(result);
}
