// scripts/lib/imageFetch.ts
// Fetching an emote or sticker image for the label builder, telling an image that is gone for
// good apart from one that failed this time.

const FETCH_TIMEOUT_MS = 10_000;
const IMAGE_TYPE_RE = /^image\/(?:png|jpeg|webp|gif)$/;

/** What fetching one image found. */
export type ImageFetch =
  | { kind: "image"; dataUrl: string }
  /** The server said 404 or 410: the emote or sticker was deleted, so it is never asked again. */
  | { kind: "gone"; status: number }
  /** Anything else (a timeout, a network error, a 5xx, an odd body): asked again next run. */
  | { kind: "retry"; reason: string };

/**
 * Fetch an image as a data URL. Only a 404 or 410 counts as gone; Discord's CDN answers those
 * for a deleted emote or sticker, while a timeout or a 5xx says nothing about the image.
 * @param url - Image URL.
 * @param maxBytes - Largest body accepted.
 * @param fetchImpl - The fetch to use; the smoke test passes a fake one.
 * @returns The image, or why there is none.
 */
export async function fetchImage(
  url: string,
  maxBytes: number,
  fetchImpl: typeof fetch = fetch,
): Promise<ImageFetch> {
  try {
    const res = await fetchImpl(url, { signal: AbortSignal.timeout(FETCH_TIMEOUT_MS) });
    if (res.status === 404 || res.status === 410) {
      await res.body?.cancel();
      return { kind: "gone", status: res.status };
    }
    const size = Number(res.headers.get("content-length") ?? 0);
    if (!res.ok || size > maxBytes) {
      await res.body?.cancel();
      return { kind: "retry", reason: res.ok ? "too large" : `HTTP ${res.status}` };
    }
    const bytes = Buffer.from(await res.arrayBuffer());
    const type = res.headers.get("content-type")?.split(";")[0]?.trim().toLowerCase() ?? "";
    if (bytes.byteLength > maxBytes) return { kind: "retry", reason: "too large" };
    if (!IMAGE_TYPE_RE.test(type)) return { kind: "retry", reason: `not an image (${type})` };
    return { kind: "image", dataUrl: `data:${type};base64,${bytes.toString("base64")}` };
  } catch (err) {
    return { kind: "retry", reason: (err as Error).message };
  }
}
