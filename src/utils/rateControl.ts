// src/utils/rateControl.ts
// Per-guild message cooldowns, interjection probabilities and the gap between interjections.

import { defaultCooldownConfig, effectiveGuildConfig, guildConfigs } from "@/config/index";
import { GuildConfig } from "@/types/guild";
import logger from "@/utils/logger";

/**
 * Retrieves the effective cooldown configuration for a given guild or DM.
 * @param guildId - The ID of the guild, or null when in a DM.
 * @returns The cooldown settings to apply (useCooldown, cooldownTime, perUserCooldown).
 */
export function getCooldownConfig(guildId: string | null): GuildConfig["cooldown"] {
  if (!guildId) return defaultCooldownConfig;
  return guildConfigs.get(guildId)?.cooldown ?? defaultCooldownConfig;
}

/**
 * Computes the context key used to track an active cooldown.
 * @param guildId - The ID of the guild, or null when in a DM.
 * @param userId - The ID of the user invoking the command.
 * @returns A string key (either userId or guildId) under which the cooldown is stored.
 */
export function getCooldownContext(guildId: string | null, userId: string): string {
  const { perUserCooldown } = getCooldownConfig(guildId);
  return !guildId || perUserCooldown ? userId : guildId;
}

/** Largest delay setTimeout accepts (2^31 - 1 ms). */
const MAX_TIMEOUT_MS = 2_147_483_647;

/**
 * Clamp a delay into the range setTimeout honours. Node treats a delay above
 * {@link MAX_TIMEOUT_MS} (or a negative or NaN one) as 1ms, so an oversized cooldown would
 * expire at once instead of lasting longer.
 * @param ms - Requested delay in milliseconds.
 * @returns A delay between 0 and {@link MAX_TIMEOUT_MS}.
 */
export function clampTimeoutMs(ms: number): number {
  if (Number.isNaN(ms)) return 0;
  return Math.min(Math.max(ms, 0), MAX_TIMEOUT_MS);
}

const activeCooldowns = new Set<string>();

/**
 * Checks whether a cooldown is currently active for the given context key.
 * @param key - The cooldown context key (userId or guildId).
 * @returns True if a cooldown is active; false otherwise.
 */
export function isCooldownActive(key: string): boolean {
  return activeCooldowns.has(key);
}

/**
 * Begins a cooldown period for a given user or guild. No-ops if cooldowns are disabled or one is already active.
 * @param guildId - The ID of the guild, or null when in a DM.
 * @param userId - The ID of the user invoking the command.
 */
export function manageCooldown(guildId: string | null, userId: string): void {
  const { useCooldown, cooldownTime } = getCooldownConfig(guildId);
  if (!useCooldown) return;

  const key = getCooldownContext(guildId, userId);
  if (activeCooldowns.has(key)) return;

  activeCooldowns.add(key);
  logger.debug(`[rateControl] Started cooldown for ${key} (${cooldownTime}s)`);
  setTimeout(
    () => {
      activeCooldowns.delete(key);
      logger.debug(`[rateControl] Cleared cooldown for ${key}`);
    },
    clampTimeoutMs(cooldownTime * 1000),
  );
}

/** Human messages a channel needs since this bot last spoke before an interjection can roll. */
export const INTERJECTION_MIN_MESSAGES = 5;

/**
 * Retrieves the random interjection probability for a given guild or DM.
 * @param guildId - The ID of the guild, or null when in a DM.
 * @returns A number between 0 and 1 representing the chance that the bot will interject.
 */
export function getInterjectionChance(guildId: string | null): number {
  const rate = effectiveGuildConfig(guildId).interjectionRate;
  // A rate of 0 means off. Dividing by it gives Infinity, which no roll can reach, so every
  // message would interject.
  return rate > 0 ? 1 / rate : 0;
}

/** When each channel last had an interjection queued, in epoch ms. A restart clears it. */
const lastInterjectionAt = new Map<string, number>();

/**
 * Whether a channel is past the guild's minimum gap since its last interjection.
 * @param guildId - The ID of the guild, or null when in a DM.
 * @param channelId - The channel the interjection would go to.
 * @param now - Current time in epoch ms.
 * @returns True when another interjection may be queued.
 */
export function interjectionGapOpen(
  guildId: string | null,
  channelId: string,
  now = Date.now(),
): boolean {
  const last = lastInterjectionAt.get(channelId);
  if (last === undefined) return true;
  return now - last >= effectiveGuildConfig(guildId).interjectionGapMinutes * 60_000;
}

/**
 * Record that a channel has an interjection queued, starting its gap.
 * @param channelId - The channel interjected in.
 * @param now - Current time in epoch ms.
 */
export function noteInterjection(channelId: string, now = Date.now()): void {
  lastInterjectionAt.set(channelId, now);
}
