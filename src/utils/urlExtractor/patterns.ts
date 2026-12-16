// src/utils/urlExtractor/patterns.ts
// Shared patterns for the extractors; kept apart from index.ts so extractors can import
// them without a circular dependency.

import { stripQuery } from "@/utils/discordHelpers";

/** Recognises image file extensions for inline detection. */
export const IMAGE_EXT_RE = /\.(png|jpe?g|webp|gif)(?:\?|$)/i;

/** A tweet's number on any site that shows it, or a YouTube video's ID in any form of its link. */
const POST_ID_RE =
  /\/status\/(\d+)|(?:youtu\.be\/|youtube\.com\/(?:shorts\/|live\/|watch\?(?:\S*?&)?v=))([\w-]+)/i;

/**
 * What tells one post or video from another, whichever site or form of link it is shared by.
 * @param url - Any link.
 * @returns The tweet number or video ID, or undefined for any other link.
 */
export function postId(url: string): string | undefined {
  const match = POST_ID_RE.exec(url);
  return match?.[1] ?? match?.[2];
}

/**
 * The key a link is marked as read under. Every YouTube watch link shares one address, so a post
 * or video goes by its ID and anything else by its address.
 * @param url - Any link.
 * @returns The key.
 */
export function linkKey(url: string): string {
  return postId(url) ?? stripQuery(url);
}
