// src/commands/settings.ts
// Slash command to view and change this server's settings: the reply cooldown, how often and how
// close together the bot interjects, and the persona style. Restricted to the bot owner or
// server admins.

import { getBotMode } from "@/config/botMode";
import {
  defaultCooldownConfig,
  defaultGuildConfig,
  defaultInterjectionGapMinutes,
  defaultInterjectionRate,
  defaultPersonaStyle,
  effectiveGuildConfig,
  MAX_INTERJECTION_GAP_MINUTES,
  MIN_INTERJECTION_RATE,
  updateGuildConfig,
} from "@/config/index";
import { replyModels } from "@/services/replyService";
import type { GuildConfig } from "@/types/guild";
import { PERSONA_STYLES, type PersonaStyle } from "@/types/persona";
import { getOptional } from "@/utils/env";
import logger from "@/utils/logger";
import { isOwner } from "@/utils/owner";
import { INTERJECTION_MIN_MESSAGES } from "@/utils/rateControl";
import { botVersion, shortCommit } from "@/utils/version";
import {
  ChatInputCommandInteraction,
  EmbedBuilder,
  InteractionContextType,
  MessageFlags,
  PermissionFlagsBits,
  SlashCommandBuilder,
} from "discord.js";

/** Longest cooldown accepted: one day, well inside what setTimeout can schedule. */
const MAX_COOLDOWN_SECONDS = 86_400;

/** Discord's blurple, for the settings embed. */
const EMBED_COLOUR = 0x5865f2;

/** Each persona style as the command and the embed word it. */
const STYLE_WORDS: Record<PersonaStyle, string> = { real: "real", "turned-up": "turned up" };

/**
 * Slash command registration data for /settings. Hidden from non-administrators by default;
 * the owner-or-admin check in {@link execute} is still the real gate.
 */
export const data = new SlashCommandBuilder()
  .setName("settings")
  .setDescription("View or change how the bot behaves in this server (owner/admin only)")
  .setContexts(InteractionContextType.Guild)
  .setDefaultMemberPermissions(PermissionFlagsBits.Administrator)
  .addSubcommand((sub) => sub.setName("view").setDescription("Show this server's current settings"))
  .addSubcommand((sub) =>
    sub
      .setName("cooldown")
      .setDescription("Set the wait between replies; with no options, shows the current one")
      .addNumberOption((opt) =>
        opt
          .setName("time")
          .setDescription("Seconds to wait between replies (0 turns the cooldown off)")
          .setMinValue(0)
          .setMaxValue(MAX_COOLDOWN_SECONDS),
      )
      .addBooleanOption((opt) =>
        opt
          .setName("peruser")
          .setDescription("True: each user has their own cooldown. False: the server shares one"),
      ),
  )
  .addSubcommand((sub) =>
    sub
      .setName("interjection")
      .setDescription("Set how often the bot joins in uninvited; with no options, shows it")
      .addIntegerOption((opt) =>
        opt
          .setName("rate")
          .setDescription(
            `N for a 1 in N chance per message: 0 for off, otherwise ${MIN_INTERJECTION_RATE} or more`,
          )
          .setMinValue(0),
      )
      .addIntegerOption((opt) =>
        opt
          .setName("gap")
          .setDescription("Least minutes between two interjections in a channel (0 for no minimum)")
          .setMinValue(0)
          .setMaxValue(MAX_INTERJECTION_GAP_MINUTES),
      ),
  )
  .addSubcommand((sub) =>
    sub
      .setName("persona")
      .setDescription("Set how a persona bot plays its person; with no options, shows it")
      .addStringOption((opt) =>
        opt
          .setName("style")
          .setDescription("The person as they really are, or with their attitude turned up to 11")
          .addChoices(PERSONA_STYLES.map((s) => ({ name: STYLE_WORDS[s], value: s }))),
      ),
  )
  .addSubcommand((sub) =>
    sub
      .setName("reset")
      .setDescription("Put settings back to their defaults")
      .addStringOption((opt) =>
        opt
          .setName("setting")
          .setDescription("Which setting to reset (everything when left out)")
          .addChoices(
            { name: "everything", value: "all" },
            { name: "cooldown", value: "cooldown" },
            { name: "interjection", value: "interjection" },
            { name: "persona", value: "persona" },
          ),
      ),
  );

/**
 * Format a duration in seconds as a human-friendly string.
 * @param seconds - The duration in seconds to format.
 * @returns A string such as `"1 minute"`, `"2 hours"`, or `"75 seconds"`.
 */
function formatDuration(seconds: number): string {
  if (seconds % 3600 === 0) {
    const hrs = seconds / 3600;
    return `${hrs} hour${hrs !== 1 ? "s" : ""}`;
  }
  if (seconds % 60 === 0) {
    const mins = seconds / 60;
    return `${mins} minute${mins !== 1 ? "s" : ""}`;
  }
  return `${seconds} second${seconds !== 1 ? "s" : ""}`;
}

/** One guild's settings as the embed words them. */
export interface SettingsText {
  cooldown: string;
  interjections: string;
  persona: string;
}

/**
 * Word a guild's settings for the embed.
 * @param config - The settings to describe.
 * @returns One phrase per setting, such as "2.5 seconds, per user", "1 in 100 per message" and
 *   "real".
 */
export function describeSettings(config: GuildConfig): SettingsText {
  const { useCooldown, cooldownTime, perUserCooldown } = config.cooldown;
  const cooldown =
    useCooldown && cooldownTime > 0
      ? `${formatDuration(cooldownTime)}, ${perUserCooldown ? "per user" : "shared by the server"}`
      : "off";

  let interjections = "off";
  if (config.interjectionRate > 0) {
    interjections = `1 in ${config.interjectionRate} per message`;
    if (config.interjectionGapMinutes > 0) {
      interjections += `, at most one every ${formatDuration(config.interjectionGapMinutes * 60)}`;
    }
  }
  return { cooldown, interjections, persona: STYLE_WORDS[config.personaStyle] };
}

/**
 * The before-and-after lines for a change, one per setting whose wording moved.
 * @param before - Settings before the command.
 * @param after - Settings after it.
 * @returns Lines such as "**Cooldown:** off > 5 seconds, per user"; empty when nothing moved.
 */
export function changeLines(before: GuildConfig, after: GuildConfig): string[] {
  const was = describeSettings(before);
  const now = describeSettings(after);
  const lines: string[] = [];
  if (was.cooldown !== now.cooldown) lines.push(`**Cooldown:** ${was.cooldown} > ${now.cooldown}`);
  if (was.interjections !== now.interjections) {
    lines.push(`**Interjections:** ${was.interjections} > ${now.interjections}`);
  }
  if (was.persona !== now.persona) lines.push(`**Persona:** ${was.persona} > ${now.persona}`);
  return lines;
}

/**
 * A setting's phrase with how it compares to the default.
 * @param current - The phrase for the guild's value.
 * @param fallback - The phrase for the default value.
 * @returns The phrase marked "(default)", or followed by a line naming the default.
 */
function withDefault(current: string, fallback: string): string {
  return current === fallback ? `${current} (default)` : `${current}\nDefault: ${fallback}`;
}

/**
 * What is running, for the embed footer: version and build, mode and reply model. Each part
 * falls back on its own, since a footer is not worth failing the command over.
 * @returns A line such as "v3.7.0 (build abc1234) · persona mode · openai:gpt-6-luna".
 */
function runningLine(): string {
  const commit = shortCommit(getOptional("GIT_SHA")) ?? "local";
  const parts = [`v${botVersion()} (build ${commit})`];
  try {
    parts.push(`${getBotMode()} mode`, replyModels().model);
  } catch (err: unknown) {
    logger.warn("[settings] Could not read the mode or model for the footer:", err);
  }
  return parts.join(" · ");
}

/**
 * Build the settings embed every subcommand answers with, so a change shows the resulting state.
 * @param guildName - Server name for the title.
 * @param config - The settings now in force.
 * @param note - Text above the fields, such as the before-and-after lines; "" for none.
 * @returns The embed.
 */
function settingsEmbed(guildName: string, config: GuildConfig, note: string): EmbedBuilder {
  const text = describeSettings(config);
  const defaults = describeSettings(defaultGuildConfig());
  const embed = new EmbedBuilder()
    .setColor(EMBED_COLOUR)
    .setTitle(`Settings for ${guildName}`)
    .addFields(
      {
        name: "Cooldown",
        value: `${withDefault(text.cooldown, defaults.cooldown)}\n*How long the bot waits before it answers again.*`,
      },
      {
        name: "Interjections",
        value: `${withDefault(text.interjections, defaults.interjections)}\n*Joining in unmentioned, once ${INTERJECTION_MIN_MESSAGES} messages have passed since a bot last spoke.*`,
      },
      {
        name: "Persona",
        value: `${withDefault(text.persona, defaults.persona)}\n*How a persona bot plays its person: as they are, or with their attitude turned up.*`,
      },
    )
    .setFooter({ text: runningLine() });
  if (note) embed.setDescription(note);
  return embed;
}

/** What a subcommand asks for: new settings, null to drop the entry, or a refusal. */
type Change = { next: GuildConfig | null } | { error: string };

/**
 * Work out the settings a subcommand asks for, without saving anything. Options left out
 * keep their current value.
 * @param interaction - The command interaction, for its subcommand and options.
 * @param current - The settings now in force.
 * @returns The change, or undefined when the subcommand only views.
 */
function requestedChange(
  interaction: ChatInputCommandInteraction,
  current: GuildConfig,
): Change | undefined {
  const options = interaction.options;
  switch (options.getSubcommand()) {
    case "cooldown": {
      const time = options.getNumber("time");
      const perUser = options.getBoolean("peruser");
      if (time === null && perUser === null) return undefined;
      if (time !== null && (time < 0 || time > MAX_COOLDOWN_SECONDS)) {
        return { error: `⏱️ Cooldown time must be between 0 and ${MAX_COOLDOWN_SECONDS} seconds.` };
      }
      const cooldownTime = time ?? current.cooldown.cooldownTime;
      return {
        next: {
          ...current,
          cooldown: {
            useCooldown: time === null ? current.cooldown.useCooldown : time > 0,
            cooldownTime,
            perUserCooldown: perUser ?? current.cooldown.perUserCooldown,
          },
        },
      };
    }
    case "interjection": {
      const rate = options.getInteger("rate");
      const gap = options.getInteger("gap");
      if (rate === null && gap === null) return undefined;
      // Discord can only enforce one range, so "0 or at least the floor" is checked here
      if (rate !== null && rate !== 0 && rate < MIN_INTERJECTION_RATE) {
        return {
          error: `❌ Rate must be 0 (off) or at least ${MIN_INTERJECTION_RATE} (a 1 in ${MIN_INTERJECTION_RATE} chance).`,
        };
      }
      if (gap !== null && (gap < 0 || gap > MAX_INTERJECTION_GAP_MINUTES)) {
        return { error: `❌ Gap must be between 0 and ${MAX_INTERJECTION_GAP_MINUTES} minutes.` };
      }
      return {
        next: {
          ...current,
          interjectionRate: rate ?? current.interjectionRate,
          interjectionGapMinutes: gap ?? current.interjectionGapMinutes,
        },
      };
    }
    case "persona": {
      const style = PERSONA_STYLES.find((s) => s === options.getString("style"));
      return style ? { next: { ...current, personaStyle: style } } : undefined;
    }
    case "reset": {
      const setting = options.getString("setting") ?? "all";
      if (setting === "cooldown") {
        return { next: { ...current, cooldown: { ...defaultCooldownConfig } } };
      }
      if (setting === "interjection") {
        return {
          next: {
            ...current,
            interjectionRate: defaultInterjectionRate,
            interjectionGapMinutes: defaultInterjectionGapMinutes,
          },
        };
      }
      if (setting === "persona") {
        return { next: { ...current, personaStyle: defaultPersonaStyle } };
      }
      return { next: null };
    }
    default:
      return undefined;
  }
}

/**
 * Executes the /settings command: checks the caller, applies any change, then answers with
 * the settings now in force.
 * @param interaction - The ChatInputCommandInteraction context.
 * @returns Promise that resolves when the reply is sent.
 */
export async function execute(interaction: ChatInputCommandInteraction): Promise<void> {
  const isAdmin = interaction.memberPermissions?.has(PermissionFlagsBits.Administrator);
  if (!isOwner(interaction.user.id) && !isAdmin) {
    await interaction.reply({
      content: "🚫 You must be a server administrator or the bot owner to use this.",
      flags: MessageFlags.Ephemeral,
    });
    return;
  }

  const guildId = interaction.guildId;
  if (!guildId) {
    await interaction.reply({
      content: "❌ This command can only be used in a server.",
      flags: MessageFlags.Ephemeral,
    });
    return;
  }

  const before = effectiveGuildConfig(guildId);
  const change = requestedChange(interaction, before);
  if (change && "error" in change) {
    await interaction.reply({ content: change.error, flags: MessageFlags.Ephemeral });
    return;
  }

  let note = "";
  if (change) {
    try {
      await updateGuildConfig(guildId, change.next);
    } catch {
      await interaction.reply({
        content: "⚠️ Could not save the settings. Nothing was changed.",
        flags: MessageFlags.Ephemeral,
      });
      return;
    }
    const after = effectiveGuildConfig(guildId);
    const lines = changeLines(before, after);
    // A change the wording hides (the scope of a cooldown that is off) is still a save
    if (lines.length) note = `✅ ${lines.join("\n✅ ")}`;
    else if (JSON.stringify(before) === JSON.stringify(after)) note = "Nothing to change.";
    else note = "✅ Saved.";
    logger.info(
      `[settings] Guild ${guildId} ${interaction.options.getSubcommand()} by ${interaction.user.id}: ${JSON.stringify(after)}`,
    );
  }

  await interaction.reply({
    embeds: [
      settingsEmbed(interaction.guild?.name ?? "this server", effectiveGuildConfig(guildId), note),
    ],
    flags: MessageFlags.Ephemeral,
  });
}
