// src/commands/stop.ts
// Slash command to safely shut down the bot; restricted to the owner only.

import logger from "@/utils/logger";
import { isOwner, ownerConfigured } from "@/utils/owner";
import { shutdown, SHUTDOWN_TIMEOUT_MS } from "@/utils/shutdown";
import { ChatInputCommandInteraction, MessageFlags, SlashCommandBuilder } from "discord.js";

/**
 * Slash command registration data for /stop. Hidden from non-administrators by default;
 * the owner check in {@link execute} is still the real gate.
 */
export const data = new SlashCommandBuilder()
  .setName("stop")
  .setDescription("Safely stop the bot (Owner only)")
  .setDefaultMemberPermissions(0);

/**
 * Executes the /stop command. Validates ownership, acknowledges, then runs the same
 * {@link shutdown} path as SIGTERM: in-flight replies finish, conversations are flushed,
 * the client is destroyed and the process exits.
 * @param interaction - The ChatInputCommandInteraction context for this command.
 * @returns A promise that resolves only when the caller is refused or a shutdown is already under way; otherwise the process exits first.
 */
export async function execute(interaction: ChatInputCommandInteraction): Promise<void> {
  if (!ownerConfigured()) {
    await interaction.reply({
      content: "⚠️ Bot owner is not configured.",
      flags: MessageFlags.Ephemeral,
    });
    return;
  }

  if (!isOwner(interaction.user.id)) {
    await interaction.reply({
      content: "🚫 You are not allowed to shut me down.",
      flags: MessageFlags.Ephemeral,
    });
    return;
  }

  logger.info(`[stop] Authorised shutdown by ownerId=${interaction.user.id}`);
  // The owner asked to stop, so a failed acknowledgement must not cancel the shutdown
  try {
    await interaction.reply({
      content: "🛑 Shutting down. Goodbye!",
      flags: MessageFlags.Ephemeral,
    });
  } catch (err) {
    logger.warn("[stop] Could not acknowledge /stop; shutting down anyway:", err);
  }
  await shutdown(interaction.client, 0, SHUTDOWN_TIMEOUT_MS);
}
