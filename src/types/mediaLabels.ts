// src/types/mediaLabels.ts
// Shape of media-labels.json, written by scripts/build-media-labels.ts: a few words on what each
// custom emote and sticker shows, so the bot knows what one whose name says nothing looks like.

/** One labelled emote or sticker. */
export interface MediaLabel {
  kind: "emote" | "sticker";
  /** Name as last seen in the export; the bot matches the live roster by name. */
  name: string;
  /** 2-6 words on what the image shows. */
  label: string;
}

/** The file on disk. */
export interface MediaLabelFile {
  version: 1;
  /** Model that wrote the labels. */
  model: string;
  /** Labels keyed by emote or sticker ID. */
  labels: Record<string, MediaLabel>;
  /** IDs whose image could not be fetched or labelled, so a re-run skips them. */
  unavailable: string[];
}
