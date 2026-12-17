// src/config/botMode.ts
// Picks which of the three reply modes the bot runs in: a fine-tuned model, the base model
// with persona text, or the base model with neither.

import { getOptional } from "@/utils/env";

/**
 * - finetune: FINE_TUNED_MODEL_NAME with the short system prompt it was trained on.
 * - persona: the base model with the persona sheet and examples of the clone's real replies.
 * - plain: the base model with neither.
 */
export type BotMode = "finetune" | "persona" | "plain";

/** Every accepted BOT_MODE value, in the order they are listed in errors. */
export const BOT_MODES: readonly BotMode[] = ["finetune", "persona", "plain"];

/**
 * Read BOT_MODE (case-insensitive) afresh on every call, so it can be exercised with
 * different values. Unset or blank means plain.
 * @returns The resolved mode.
 * @throws {Error} When BOT_MODE is set to a value other than the three modes.
 */
export function resolveBotMode(): BotMode {
  const raw = getOptional("BOT_MODE").trim();
  if (!raw) return "plain";
  const mode = raw.toLowerCase();
  if (!(BOT_MODES as readonly string[]).includes(mode)) {
    throw new Error(`BOT_MODE is "${raw}"; it must be one of ${BOT_MODES.join(", ")}`);
  }
  return mode as BotMode;
}

/** Last resolved mode and the raw BOT_MODE value it came from. */
let cached: { raw: string; mode: BotMode } | null = null;

/**
 * The active mode for runtime code. Resolution is cached against the raw BOT_MODE value,
 * so a test that changes the environment still sees the new mode.
 * @returns The active mode.
 * @throws {Error} When BOT_MODE is set to an unknown value.
 */
export function getBotMode(): BotMode {
  const raw = process.env.BOT_MODE ?? "";
  if (cached?.raw !== raw) cached = { raw, mode: resolveBotMode() };
  return cached.mode;
}

/**
 * Whether the reply model can take images and files. A fine-tune has vision only when
 * FINE_TUNED_SUPPORTS_VISION says so; any other model has it unless AI_SUPPORTS_VISION is
 * "false", for text-only local models. Without vision, images would only fail the request.
 * @returns True when images and files may be sent.
 */
export function modelHasVision(): boolean {
  return getBotMode() === "finetune"
    ? getOptional("FINE_TUNED_SUPPORTS_VISION") === "true"
    : getOptional("AI_SUPPORTS_VISION").trim().toLowerCase() !== "false";
}
