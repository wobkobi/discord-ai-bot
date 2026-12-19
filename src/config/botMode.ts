// src/config/botMode.ts
// Picks which of the three reply modes the bot runs in: a fine-tuned model, the base model
// with persona text, or the base model with neither.

import { getOptional } from "@/utils/env";
import logger from "@/utils/logger";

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

/** Set once the missing FINE_TUNE_NAME warning has been logged. */
let warnedFineTuneName = false;

/**
 * The name a fine-tune was trained to answer as: FINE_TUNE_NAME, or the bot's display name with
 * a one-time warning. It must be the name the training set was built with (the cloned user's
 * label by default), since it fills the system line and every mention of the bot.
 * @param botName - The bot's Discord display name.
 * @returns The trained name.
 */
export function fineTuneName(botName: string): string {
  const configured = getOptional("FINE_TUNE_NAME").trim();
  if (configured) return configured;
  if (!warnedFineTuneName) {
    warnedFineTuneName = true;
    logger.warn(
      `[botMode] FINE_TUNE_NAME is not set; using the bot name "${botName}". Set it to the name the training set was built with.`,
    );
  }
  return botName;
}

/**
 * What the model calls the bot: the trained name in finetune mode, where training never saw the
 * Discord display name, and the display name otherwise.
 * @param displayName - The bot's Discord display name.
 * @returns The name for the bot's turns and for `@` mentions of it.
 */
export function promptBotName(displayName: string): string {
  return getBotMode() === "finetune" ? fineTuneName(displayName) : displayName;
}

/**
 * Whether the server's stickers are offered to the model. A fine-tune only gets them once one is
 * trained on them (FINE_TUNE_STICKERS=true), since a roster it never saw is noise to it.
 * @returns True when the sticker roster goes in the prompt.
 */
export function stickersOffered(): boolean {
  return getBotMode() !== "finetune" || getOptional("FINE_TUNE_STICKERS") === "true";
}
