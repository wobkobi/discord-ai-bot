// scripts/lib/gifLinks.ts
// What counts as a GIF in an export, shared by the GIF library builder and the persona builder's
// media rates so both count the same sends.

/**
 * Links with any trailing punctuation or markdown cut off. Discord's `<url>` (no embed) and
 * `||url||` (spoiler) wrappers end in characters a GIF URL never does.
 */
export const URL_RE = /https?:\/\/[^\s<>|]+/g;
const TRAILING_RE = /[)\].,!?*_~'"]+$/;
/** A markdown link, `[label](url)`; the export writes stickers this way. */
export const MARKDOWN_LINK_RE = /\[([^\]]*)\]\((https?:\/\/[^)\s]+)\)/g;

/**
 * Every link in a message's text, markdown links unwrapped and trailing punctuation cut off.
 * @param text - Cleaned message text.
 * @returns The links, in order.
 */
export function linksIn(text: string): string[] {
  return (text.replace(MARKDOWN_LINK_RE, "$2").match(URL_RE) ?? []).map((u) =>
    u.replace(TRAILING_RE, ""),
  );
}

/**
 * Whether a URL is a GIF the person could send again, and what kind.
 * @param url - A link from a message.
 * @returns "page" for a Tenor, Klipy or Giphy page (keywords in its slug), "media" for a direct
 *   GIF file, or null for anything else.
 */
export function gifLinkKind(url: string): "page" | "media" | null {
  let u: URL;
  try {
    u = new URL(url);
  } catch {
    return null;
  }
  const host = u.hostname.toLowerCase().replace(/^www\./, "");
  // Tenor pages may carry a locale segment: tenor.com/en-GB/view/...
  if (host === "tenor.com" && /^\/(?:[a-z]{2}(?:-[a-z]{2})?\/)?view\//i.test(u.pathname)) {
    return "page";
  }
  if ((host === "klipy.com" || host === "giphy.com") && u.pathname.startsWith("/gifs/")) {
    return "page";
  }
  if (host === "media.tenor.com" || host === "gif.fxtwitter.com" || host === "i.giphy.com") {
    return "media";
  }
  if (/^media\d*\.giphy\.com$/.test(host)) return "media";
  // Attachments only: server stickers also sit on the CDN, and the bot sends those as stickers.
  // A .gif only, as a .webp there is as often a still picture as an animation
  if (
    isDiscordCdnLink(url) &&
    /\.gif$/i.test(u.pathname) &&
    u.pathname.startsWith("/attachments/")
  ) {
    return "media";
  }
  return null;
}

/**
 * Whether a link is on Discord's CDN. Its attachment links are signed and stop working within a
 * day, so they count as sends but are never stored for the bot to send again.
 * @param url - A link.
 * @returns True for cdn.discordapp.com and media.discordapp.net.
 */
export function isDiscordCdnLink(url: string): boolean {
  try {
    const host = new URL(url).hostname.toLowerCase();
    return host === "cdn.discordapp.com" || host === "media.discordapp.net";
  } catch {
    return false;
  }
}

/** The host before `/tweet_video` keeps a lookalike path on another site from matching. */
const TWEET_GIF_RE =
  /(?:twimg\.com|fxtwitter\.com|vxtwitter\.com|fixupx\.com|fixvx\.com)\/tweet_video(?:_thumb)?\/([\w-]+)/;

/**
 * A Twitter GIF's media ID in any of the shapes a tweet embed carries it: fxtwitter's
 * `gif.fxtwitter.com/tweet_video/<ID>.webp`, vxtwitter's `gifconvert.vxtwitter.com/convert.mp4?url=
 * https://video.twimg.com/tweet_video/<ID>.mp4`, Discord's proxy of that mp4 (URL-encoded inside
 * an images-ext link) and the `pbs.twimg.com/tweet_video_thumb/<ID>.jpg` still. Photos (`/media/`)
 * and real videos (`/ext_tw_video/`, `/amplify_video/`) have other paths, so they never match.
 * @param url - A link from a message or one of its embeds.
 * @returns The ID, or null when the link isn't a Twitter GIF.
 */
export function tweetGifId(url: string): string | null {
  let decoded = url;
  try {
    decoded = decodeURIComponent(url);
  } catch {
    // A stray % leaves the link as it is; the plain shapes still match
  }
  return TWEET_GIF_RE.exec(decoded)?.[1] ?? null;
}

/**
 * The one link stored for a Twitter GIF, so every shape of it merges into one library entry.
 * @param id - Its media ID.
 * @returns fxtwitter's animated WebP, which Discord plays inline.
 */
export function tweetGifUrl(id: string): string {
  return `https://gif.fxtwitter.com/tweet_video/${id}.webp`;
}

/**
 * Twitter's own still of a GIF. It answers 404 or 403 once the tweet is gone, which fxtwitter
 * reports only as a 5xx error page.
 * @param id - Its media ID.
 * @returns The thumbnail's URL.
 */
export function tweetGifThumb(id: string): string {
  return `https://pbs.twimg.com/tweet_video_thumb/${id}.jpg`;
}

/**
 * Whether an attachment is a GIF: a .gif on Discord's CDN, or a .webp in one of a Twitter GIF's
 * shapes ({@link tweetGifId}). Any other .webp may be a still, so it counts as an image. A
 * --media export rewrites the URL to a local path, which {@link gifLinkKind} rejects, so those
 * never count.
 * @param attachment - One attachment as the export lists it.
 * @param attachment.url - Its URL.
 * @param attachment.fileName - Its file name.
 * @returns True when it is known to be animated.
 */
export function isGifAttachment(attachment: { url: string; fileName: string }): boolean {
  if (/\.webp$/i.test(attachment.fileName)) return tweetGifId(attachment.url) !== null;
  return /\.gif$/i.test(attachment.fileName) && gifLinkKind(attachment.url) === "media";
}
