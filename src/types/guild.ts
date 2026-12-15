// src/types/guild.ts
import type { PersonaStyle } from "@/types/persona";

/** Guild-level cooldown configuration. */
export interface GuildCooldownConfig {
  useCooldown: boolean;
  cooldownTime: number;
  perUserCooldown: boolean;
}

export interface GuildConfig {
  cooldown: GuildCooldownConfig;
  /** N of the "1 in N" chance rolled per unmentioned message; 0 turns interjections off. */
  interjectionRate: number;
  /** Least minutes between two interjections in one channel; 0 means no minimum. */
  interjectionGapMinutes: number;
  /** Whether a persona bot plays the real person here or turns them up. */
  personaStyle: PersonaStyle;
}
