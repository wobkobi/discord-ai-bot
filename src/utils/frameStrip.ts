// src/utils/frameStrip.ts
// Animated images as a strip of frames. Handed an animated GIF or WebP whole, the model reads
// only one still frame; three frames side by side from the start, middle and end read as motion
// and cost fewer input tokens. Shared by the bot's message inputs and the GIF library builder.

import type { Block } from "@/types/block";
import sharp, { type OutputInfo } from "sharp";

/** Each frame is scaled to fit this box, so a strip of three stays a small image. */
const FRAME_WIDTH = 200;
const FRAME_HEIGHT = 160;

/**
 * Where through the animation the frames are taken. A reaction GIF's point often comes late (the
 * laptop shuts at the end), so the first frame alone misses it.
 */
const FRAME_POINTS = [0.1, 0.5, 0.9];

/**
 * Most pixels one frame's canvas may have before the image is refused: a 4096 by 4096 canvas
 * decodes to 64 MB. The size comes from the header, which whoever made the file set, so a tiny
 * download can claim a canvas that would take gigabytes to decode.
 */
const MAX_FRAME_PIXELS = 4096 * 4096;

/** Told beside a strip, so the model reads its frames as one GIF playing out. */
export const GIF_FRAMES_NOTE =
  "[a GIF, shown as frames from start to end, left to right, in the image after this]";

/**
 * An image's frame count, read from its header alone before anything is decoded. Without
 * `animated` the header's size is one frame's canvas, which the pixel limit checks.
 * @param bytes - The image.
 * @returns The frames.
 * @throws {Error} When the header can't be read or one frame is over {@link MAX_FRAME_PIXELS}.
 */
async function framesIn(bytes: Buffer): Promise<number> {
  const meta = await sharp(bytes, { limitInputPixels: MAX_FRAME_PIXELS }).metadata();
  return meta.pages ?? 1;
}

/**
 * Frames spread through an animation, side by side in one JPEG, so the model sees how it plays
 * out for the price of one small image. A still image gives one frame. Frames are decoded one at
 * a time, so at most one full-size frame is held at once.
 * @param bytes - The GIF, animated WebP or still image.
 * @returns A data URL.
 * @throws {Error} When the image can't be decoded or its canvas is over {@link MAX_FRAME_PIXELS}.
 */
export async function frameStrip(bytes: Buffer): Promise<string> {
  const pages = await framesIn(bytes);
  const picks = [...new Set(FRAME_POINTS.map((p) => Math.round((pages - 1) * p)))];
  const frames: Array<{ data: Buffer; info: OutputInfo }> = [];
  for (const page of picks) {
    frames.push(
      await sharp(bytes, { page, limitInputPixels: MAX_FRAME_PIXELS })
        .resize({ width: FRAME_WIDTH, height: FRAME_HEIGHT, fit: "inside" })
        .png()
        .toBuffer({ resolveWithObject: true }),
    );
  }
  const gap = 6;
  const width = frames.reduce((sum, f) => sum + f.info.width, 0) + gap * (frames.length - 1);
  const height = Math.max(...frames.map((f) => f.info.height));
  let left = 0;
  const strip = await sharp({
    create: { width, height, channels: 3, background: "#ffffff" },
    limitInputPixels: MAX_FRAME_PIXELS,
  })
    .composite(
      frames.map((f) => {
        const placed = { input: f.data, left, top: 0 };
        left += f.info.width + gap;
        return placed;
      }),
    )
    .jpeg({ quality: 75 })
    .toBuffer();
  return `data:image/jpeg;base64,${strip.toString("base64")}`;
}

/**
 * An animated image as prompt blocks: the note, then the strip. A still image, one whose canvas
 * is over {@link MAX_FRAME_PIXELS}, or bytes that fail to decode give null, so the caller sends
 * the image the way it always has.
 * @param bytes - The downloaded GIF or WebP.
 * @returns The note and strip blocks, or null.
 */
export async function animatedBlocks(bytes: Buffer): Promise<Block[] | null> {
  try {
    if ((await framesIn(bytes)) < 2) return null;
    return [
      { type: "text", text: GIF_FRAMES_NOTE },
      { type: "image_url", image_url: { url: await frameStrip(bytes) } },
    ];
  } catch {
    return null;
  }
}
