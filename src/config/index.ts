// src/config/index.ts
// Defines, loads and persists per-guild settings: the reply cooldown, how often and how close
// together the bot interjects, and the persona style.

import { DATA_DIR, GUILD_CONFIG_FILE } from "@/config/paths";
import { GuildConfig, GuildCooldownConfig } from "@/types/guild";
import { PERSONA_STYLES, type PersonaStyle } from "@/types/persona";
import { writeFileAtomic } from "@/utils/fileUtils";
import logger from "@/utils/logger";
import fs from "fs/promises";

/** Default cooldown: on, 2.5s, per-user. */
export const defaultCooldownConfig: GuildCooldownConfig = {
  useCooldown: true,
  cooldownTime: 2.5,
  perUserCooldown: true,
};

/** Default interjection rate: once in 100 messages. */
export const defaultInterjectionRate = 100;

/** Most frequent rate /settings accepts: 1 in 25, so an admin cannot make the bot flood a channel. */
export const MIN_INTERJECTION_RATE = 25;

/** Default least gap between two interjections in one channel, in minutes. */
export const defaultInterjectionGapMinutes = 10;

/** Default persona style: the person as they are. */
export const defaultPersonaStyle: PersonaStyle = "real";

/** Longest gap /settings accepts: one day. */
export const MAX_INTERJECTION_GAP_MINUTES = 1440;

/** In-memory cache of all guilds' settings. */
export const guildConfigs = new Map<string, GuildConfig>();

/**
 * Narrow an unknown value to a plain object.
 * @param value - Value to test.
 * @returns True when the value is a non-null, non-array object.
 */
function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/**
 * The settings a guild without a saved entry runs on.
 * @returns A fresh config holding every default.
 */
export function defaultGuildConfig(): GuildConfig {
  return {
    cooldown: { ...defaultCooldownConfig },
    interjectionRate: defaultInterjectionRate,
    interjectionGapMinutes: defaultInterjectionGapMinutes,
    personaStyle: defaultPersonaStyle,
  };
}

/**
 * The settings in force for a guild: its saved entry, else the defaults.
 * @param guildId - The guild, or null in a DM.
 * @returns The config to apply.
 */
export function effectiveGuildConfig(guildId: string | null): GuildConfig {
  return (guildId ? guildConfigs.get(guildId) : undefined) ?? defaultGuildConfig();
}

/**
 * Build a valid config from one guild's saved entry. Each bad field falls back to its
 * default on its own, so one hand-edited typo does not reset the whole guild. A field the
 * entry lacks takes its default too, which is how an older entry gains the gap.
 * @param guildId - Guild the entry belongs to, for the warning.
 * @param raw - Parsed JSON for that guild.
 * @returns A config with every field present and well-typed.
 */
export function sanitiseGuildConfig(guildId: string, raw: unknown): GuildConfig {
  const bad: string[] = [];
  const entry = isRecord(raw) ? raw : {};
  if (!isRecord(raw)) bad.push("entry");
  const cd = isRecord(entry.cooldown) ? entry.cooldown : {};
  if (entry.cooldown !== undefined && !isRecord(entry.cooldown)) bad.push("cooldown");

  const pickBool = (field: "useCooldown" | "perUserCooldown", value: unknown): boolean => {
    if (typeof value === "boolean") return value;
    if (value !== undefined) bad.push(`cooldown.${field}`);
    return defaultCooldownConfig[field];
  };

  let cooldownTime = defaultCooldownConfig.cooldownTime;
  if (
    typeof cd.cooldownTime === "number" &&
    Number.isFinite(cd.cooldownTime) &&
    cd.cooldownTime >= 0
  ) {
    cooldownTime = cd.cooldownTime;
  } else if (cd.cooldownTime !== undefined) {
    bad.push("cooldown.cooldownTime");
  }

  // 0 is the off switch. Any other rate is the N of a 1-in-N chance, so it must be at least 1
  // to stay a probability. A lower one takes the default rather than a clamp to 1, which
  // would turn a hand-typed -1 meant as "off" into an interjection at every chance.
  let interjectionRate = defaultInterjectionRate;
  const rate = entry.interjectionRate;
  if (typeof rate === "number" && Number.isFinite(rate) && (rate === 0 || rate >= 1)) {
    interjectionRate = rate;
  } else if (rate !== undefined) {
    bad.push("interjectionRate");
  }

  let interjectionGapMinutes = defaultInterjectionGapMinutes;
  const gap = entry.interjectionGapMinutes;
  if (typeof gap === "number" && Number.isFinite(gap) && gap >= 0) {
    interjectionGapMinutes = gap;
  } else if (gap !== undefined) {
    bad.push("interjectionGapMinutes");
  }

  const style = PERSONA_STYLES.find((s) => s === entry.personaStyle);
  if (!style && entry.personaStyle !== undefined) bad.push("personaStyle");

  const config: GuildConfig = {
    cooldown: {
      useCooldown: pickBool("useCooldown", cd.useCooldown),
      cooldownTime,
      perUserCooldown: pickBool("perUserCooldown", cd.perUserCooldown),
    },
    interjectionRate,
    interjectionGapMinutes,
    personaStyle: style ?? defaultPersonaStyle,
  };
  if (bad.length) {
    logger.warn(
      `[config] Guild ${guildId} has invalid settings, using defaults for: ${bad.join(", ")}`,
    );
  }
  return config;
}

/**
 * Load all guild configs from disk. Falls back to defaults if file missing or malformed.
 * @returns Promise that resolves once all configs have been loaded into the in-memory cache.
 */
export async function loadGuildConfigs(): Promise<void> {
  try {
    const raw = await fs.readFile(GUILD_CONFIG_FILE, "utf-8");
    const parsed: unknown = JSON.parse(raw);
    if (!isRecord(parsed)) {
      logger.warn("[config] Guild config file is not a JSON object; using defaults");
      return;
    }
    for (const [guildId, cfg] of Object.entries(parsed)) {
      guildConfigs.set(guildId, sanitiseGuildConfig(guildId, cfg));
    }
    logger.info("✅ Loaded all guild configurations");
  } catch (err: unknown) {
    if ((err as NodeJS.ErrnoException).code === "ENOENT") {
      logger.warn("[config] No guild config file found; using defaults");
    } else {
      logger.error("[config] Failed to load guild configurations:", err);
    }
  }
}

/** Tail of the write queue, so saves land on disk in the order they were requested. */
let saveQueue: Promise<void> = Promise.resolve();

/**
 * Save all guild configs back to disk in one JSON file. The snapshot is serialised
 * synchronously at call time and writes are queued, so two overlapping saves cannot leave
 * the older snapshot on disk.
 * @returns Promise that resolves once this snapshot has been written; rejects if the write fails.
 */
export function saveGuildConfigs(): Promise<void> {
  const snapshot = JSON.stringify(Object.fromEntries(guildConfigs), null, 2);
  const write = saveQueue.then(async () => {
    try {
      await fs.mkdir(DATA_DIR, { recursive: true });
      await writeFileAtomic(GUILD_CONFIG_FILE, snapshot);
      logger.info("✅ Saved all guild configurations");
    } catch (err: unknown) {
      logger.error("[config] Failed to save guild configurations:", err);
      throw err;
    }
  });
  // Keep the queue alive after a failure so later saves still run
  saveQueue = write.catch(() => {});
  return write;
}

/**
 * Replace one guild's settings and write them to disk. When the write fails, memory is put
 * back to what is on disk before the error is passed on.
 * @param guildId - The guild to update.
 * @param next - The new settings, or null to drop the entry so the guild runs on defaults.
 * @returns Promise that resolves once saved; rejects if the write fails.
 */
export async function updateGuildConfig(guildId: string, next: GuildConfig | null): Promise<void> {
  const previous = guildConfigs.get(guildId);
  if (next) guildConfigs.set(guildId, next);
  else guildConfigs.delete(guildId);
  try {
    await saveGuildConfigs();
  } catch (err: unknown) {
    // Roll back only if this change is still the one in memory; a later command's wins
    if (guildConfigs.get(guildId) === (next ?? undefined)) {
      if (previous) guildConfigs.set(guildId, previous);
      else guildConfigs.delete(guildId);
    }
    throw err;
  }
}
