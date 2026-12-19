// src/commands/ask.ts
// Slash command to privately ask the AI assistant a question.

import { trackReply } from "@/controllers/messageController";
import { getAiClient } from "@/services/ai/client";
import { finishPersonaReply } from "@/services/characterService";
import { labelOf, namesFor, notePeople } from "@/services/peopleService";
import {
  MEMORY_REPLY_MAX_CHARS,
  MEMORY_USER_MAX_CHARS,
  replaceGifUrls,
  truncateForMemory,
} from "@/services/promptFormat";
import { generateReply } from "@/services/replyService";
import { updateUserMemory } from "@/store/userMemory";
import type { ChatMessage } from "@/types/index";
import {
  apiSafeName,
  guildEmoteNames,
  replaceEmojiShortcodes,
  resolveReactTag,
  resolveStickerTag,
} from "@/utils/discordHelpers";
import { inChannelTurn, sendChunked } from "@/utils/discordSend";
import logger from "@/utils/logger";
import {
  getCooldownConfig,
  getCooldownContext,
  isCooldownActive,
  manageCooldown,
} from "@/utils/rateControl";
import { extractInputs } from "@/utils/urlExtractor/index";
import {
  ChatInputCommandInteraction,
  Collection,
  GuildMember,
  Message,
  MessageFlags,
  SlashCommandBuilder,
} from "discord.js";

/**
 * Slash command definition for /ask.
 */
export const data = new SlashCommandBuilder()
  .setName("ask")
  .setDescription("Ask the bot a question privately")
  .addStringOption((opt) =>
    opt.setName("question").setDescription("Your question for the assistant").setRequired(true),
  );

/**
 * Execute the /ask command. The work is registered as an in-flight reply, so a shutdown
 * waits for the answer (and its memory write) before flushing and exiting.
 * @param interaction - The ChatInputCommandInteraction context.
 * @returns Resolves once the assistant's reply is sent or an error is handled.
 */
export function execute(interaction: ChatInputCommandInteraction): Promise<void> {
  return trackReply(answer(interaction));
}

/**
 * Extract inputs, generate an AI reply, and send it ephemerally.
 * @param interaction - The ChatInputCommandInteraction context.
 * @returns Resolves once the assistant's reply is sent or an error is handled.
 */
async function answer(interaction: ChatInputCommandInteraction): Promise<void> {
  const userId = interaction.user.id;
  const question = interaction.options.getString("question", true).trim();

  // Same cooldown rules as the message path; slash commands are otherwise uncapped
  const guildId = interaction.guildId ?? null;
  const { useCooldown, cooldownTime } = getCooldownConfig(guildId);
  if (useCooldown && isCooldownActive(getCooldownContext(guildId, userId))) {
    await interaction.reply({
      content: `⏳ Cooldown: ${cooldownTime.toFixed(2)}s`,
      flags: MessageFlags.Ephemeral,
    });
    return;
  }
  if (useCooldown) manageCooldown(guildId, userId);

  await interaction.deferReply({ flags: MessageFlags.Ephemeral });

  // Minimal Message stand-in for extractInputs; every collection it reads must exist
  const fakeMessage = {
    content: question,
    attachments: new Collection<string, unknown>(),
    stickers: new Collection<string, unknown>(),
  } as unknown as Message;

  const speaker = interaction.user.username;
  // Server nickname when the member is cached, then the raw API nickname, then global name
  const member = interaction.member;
  const shownAs =
    (member instanceof GuildMember ? member.displayName : member?.nick) ??
    interaction.user.globalName ??
    speaker;
  // Outside a server there is no member, so the stored nickname is left as it was
  notePeople([
    {
      id: interaction.user.id,
      username: speaker,
      nickname: member ? (shownAs !== speaker ? shownAs : null) : undefined,
    },
  ]);

  // The model knows them by their label, which a rename never changes
  const label = labelOf(userId, speaker);

  // The interaction ID is a real snowflake, so memory rendering can read its time like any
  // message ID; the question rides in the history so it gets the same speaker label
  const messageId = interaction.id;
  const convoHistory = new Map<string, ChatMessage>([
    [
      messageId,
      {
        id: messageId,
        role: "user",
        name: apiSafeName(label),
        displayName: label,
        userId,
        content: question,
      },
    ],
  ]);

  try {
    const { blocks, genericUrls } = await extractInputs(fakeMessage);

    const { text, mathBuffers, failed } = await generateReply(
      convoHistory,
      messageId,
      getAiClient(),
      userId,
      {
        botName: interaction.client.user.displayName,
        scope: "ask",
        blocks,
        genericUrls,
        emoteNames: interaction.guild ? guildEmoteNames(interaction.guild) : [],
        nicknames: [{ username: speaker, nickname: shownAs, called: namesFor(userId) }],
      },
    );
    const files = mathBuffers.map((buf, idx) => ({ attachment: buf, name: `maths-${idx}.png` }));
    // Ephemeral replies cannot carry stickers or react, so neither is offered and any stray
    // tag is stripped
    const { text: untagged } = resolveReactTag(resolveStickerTag(text, null).text, null);
    const resolved = interaction.guild
      ? replaceEmojiShortcodes(untagged, interaction.guild)
      : untagged;
    const unstyled = resolved || untagged;
    // An error notice is the bot's voice, not the clone's, so it is never restyled
    const output = failed ? unstyled : finishPersonaReply(unstyled);
    // editReply fills the deferred reply; anything past Discord's limits follows as more
    // ephemeral messages. Through the channel's send lock, like every other reply there.
    const sent = await inChannelTurn(interaction.channelId, () =>
      sendChunked(
        output,
        files,
        (payload) => interaction.editReply(payload),
        (payload) => interaction.followUp({ ...payload, flags: MessageFlags.Ephemeral }),
      ),
    );
    if (sent.length === 0) {
      await interaction.editReply({ content: "⚠️ The reply came back empty." });
      return;
    }
    // An error message is shown but never remembered as something the bot said
    if (failed) return;
    // Both halves of the exchange - the question is the part worth remembering. The "ask"
    // scope keeps private questions out of guild and DM replies.
    await updateUserMemory(userId, {
      timestamp: interaction.createdTimestamp,
      role: "user",
      name: speaker,
      messageId,
      scope: "ask",
      content: truncateForMemory(question, MEMORY_USER_MAX_CHARS),
    });
    // Matches messageController: memory records the sent text so dropped emotes are not replayed
    await updateUserMemory(userId, {
      timestamp: Date.now(),
      role: "assistant",
      messageId: sent[0]?.id,
      scope: "ask",
      content: truncateForMemory(replaceGifUrls(output), MEMORY_REPLY_MAX_CHARS),
    });
  } catch (err) {
    logger.error("[ask] Unexpected error in /ask command:", err);
    await interaction.editReply({ content: "⚠️ Something went wrong." });
  }
}
