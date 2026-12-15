// src/index.ts
// Entry point: discovers and registers slash commands, initialises memory stores, loads
// per-guild configurations, sets up message and interaction handlers, and manages
// graceful shutdown.

import { getBotMode } from "@/config/botMode";
import { loadGuildConfigs } from "@/config/index";
import { botLocale } from "@/config/locale";
import { handleNewMessage, run } from "@/controllers/messageController";
import { getAiClient } from "@/services/ai/client";
import { checkModelConfig } from "@/services/ai/providers";
import { catchUpExampleBank } from "@/services/bankCatchUp";
import { cloneUserId, personaExamplesFile, serverMediaLabels } from "@/services/characterService";
import { requireExampleBank } from "@/services/exampleBank";
import { gifLibraryFor } from "@/services/gifLibrary";
import { notePeople, sightingOf } from "@/services/peopleService";
import { replyModels } from "@/services/replyService";
import { initialiseCloneMemory } from "@/store/cloneMemory";
import { initialiseUserMemory, migrateUserMemoryFiles } from "@/store/userMemory";
import { isBotReady, markBotReady } from "@/utils/botState";
import { getOptional, getRequired } from "@/utils/env";
import logger from "@/utils/logger";
import { CRASH_SHUTDOWN_TIMEOUT_MS, shutdown, SHUTDOWN_TIMEOUT_MS } from "@/utils/shutdown";
import { botVersion, shortCommit } from "@/utils/version";
import {
  ChatInputCommandInteraction,
  Client,
  Collection,
  GatewayIntentBits,
  Interaction,
  Message,
  MessageFlags,
  Partials,
  Routes,
  SlashCommandBuilder,
} from "discord.js";
import { existsSync, readdirSync } from "fs";
import { join, resolve } from "path";
import { fileURLToPath, pathToFileURL } from "url";

// Determine environment and command path
const BOT_TOKEN = getRequired("BOT_TOKEN");

// Resolved before login so an unknown BOT_MODE, a fine-tune mode with no model named, a
// model string naming no provider or missing its key, or a persona with no example bank
// stops the bot here rather than failing every message after it reports ready
logger.info(`🎭 Bot mode: ${getBotMode()}`);
logger.info(`🌏 Locale: ${botLocale() ?? "model default"}`);
{
  // OPENAI_MODEL was renamed; a .env still setting it would otherwise run the default model
  // without a word
  if (process.env.OPENAI_MODEL) {
    logger.warn(
      `OPENAI_MODEL is no longer read - set AI_MODEL=openai:${process.env.OPENAI_MODEL} instead`,
    );
  }
  const { model, baseModel } = replyModels();
  checkModelConfig(baseModel, "AI_MODEL");
  if (model !== baseModel) checkModelConfig(model, "FINE_TUNED_MODEL_NAME");
  logger.info(`🧠 Model: ${model}`);
}
if (getBotMode() === "persona") {
  const bank = requireExampleBank(personaExamplesFile);
  checkModelConfig(bank.embeddingModel, "the example bank's embeddingModel", "embed");
  // Loaded now so their log lines show at startup rather than on the first reply
  gifLibraryFor(personaExamplesFile);
  serverMediaLabels();
}
const __filename = fileURLToPath(import.meta.url);
const isRunningTS = __filename.endsWith(".ts");
const buildCommandsPath = join(resolve(), "build", "commands");
const commandsPath =
  !isRunningTS && existsSync(buildCommandsPath)
    ? buildCommandsPath
    : join(resolve(), "src", "commands");
const extension = !isRunningTS && existsSync(buildCommandsPath) ? ".js" : ".ts";

logger.info(`🔍 Loading commands from ${commandsPath}`);

// Structure of a slash-command module
interface SlashCommandModule {
  // Slash command builder data
  data: SlashCommandBuilder;
  // Handler for executing the command interaction
  execute: (interaction: ChatInputCommandInteraction) => Promise<void>;
}

declare module "discord.js" {
  interface Client {
    // Collection of registered slash commands by name
    commands: Collection<string, SlashCommandModule>;
  }
}

void (async () => {
  // The image bakes in GIT_SHA, so a restart that kept the old image can be told apart
  // from one that pulled a new build. Unset when running from a plain checkout.
  const commit = shortCommit(getOptional("GIT_SHA")) ?? "local (no GIT_SHA)";
  logger.info(`🏷️ Version: v${botVersion()} (build ${commit})`);

  // Load per-guild configurations (cooldown and interjection settings)
  try {
    await loadGuildConfigs();
    logger.info("✅ Guild configurations loaded");
  } catch (err) {
    logger.warn("⚠️ Could not load guild configurations; using defaults", err);
  }

  // Initialise Discord client with required intents and partials
  const client = new Client({
    intents: [
      GatewayIntentBits.Guilds,
      GatewayIntentBits.GuildMessages,
      GatewayIntentBits.MessageContent,
      GatewayIntentBits.DirectMessages,
      // Without this the emoji cache is seeded once at startup and never updated, so emotes
      // added, renamed or deleted while the bot runs resolve to dead IDs.
      GatewayIntentBits.GuildExpressions,
    ],
    partials: [Partials.Channel],
    // Model output can echo @everyone, @here or a role mention typed by a user; only user
    // mentions and the reply ping are allowed to notify anyone
    allowedMentions: { parse: ["users"], repliedUser: true },
  });
  // Set before login so command registration can use client.rest
  client.rest.setToken(BOT_TOKEN);
  client.commands = new Collection<string, SlashCommandModule>();

  // Dynamically load slash command modules from commandsPath
  const commandFiles = readdirSync(commandsPath).filter((f) => f.endsWith(extension));
  for (const file of commandFiles) {
    try {
      const url = pathToFileURL(join(commandsPath, file)).href;
      const mod = (await import(url)) as Partial<SlashCommandModule>;
      if (mod.data instanceof SlashCommandBuilder && typeof mod.execute === "function") {
        client.commands.set(mod.data.name, {
          data: mod.data,
          execute: mod.execute,
        });
      } else {
        logger.warn(`⚠️ ${file} does not export a valid SlashCommandModule.`);
      }
    } catch (err) {
      logger.error(`❌ Failed to load ${file}:`, err);
    }
  }
  logger.info(`✅ Loaded ${client.commands.size} slash command(s):`);
  for (const name of client.commands.keys()) {
    logger.info(`    • ${name}`);
  }

  /**
   * Register slash commands globally.
   * @returns Promise that resolves when commands are registered.
   */
  async function registerGlobalCommands(): Promise<void> {
    const clientId = getOptional("CLIENT_ID");
    if (!clientId) {
      logger.warn("[index] CLIENT_ID not set; skipping slash-command registration.");
      return;
    }

    const payload = Array.from(client.commands.values()).map((c) => c.data.toJSON());
    try {
      logger.info("🌐 Registering global slash commands...");
      await client.rest.put(Routes.applicationCommands(clientId), { body: payload });
      logger.info("✅ Slash commands registered.");
    } catch (err) {
      logger.error("[index] Failed to register global commands:", err);
      // Don't re-throw; let the bot keep running without commands
    }
  }

  const ai = getAiClient();

  let messageHandler: (message: Message) => Promise<void>;

  // Set up event listeners for client readiness, messages, and interactions
  // Each startup step is guarded so a failure is logged instead of escaping as an unhandled
  // rejection, and the bot still goes ready: ignoring every message is worse than running
  // with one step degraded.
  client.once("clientReady", async () => {
    logger.info(`🤖 Logged in as ${client.user!.tag}`);
    messageHandler = handleNewMessage(ai, client);
    logger.info("🔄 Message handler initialised.");

    if (getBotMode() === "persona" && cloneUserId) {
      // Background, not awaited: replies use the bank as built until the caught-up one swaps in
      void catchUpExampleBank(client, ai, cloneUserId, personaExamplesFile).catch(
        (err: unknown) => {
          logger.warn("[index] Could not add new messages to the example bank:", err);
        },
      );
    }
    // Seed the people list with whoever is cached at login. Without the privileged GuildMembers
    // intent that is only a few people; the rest are added as they post or get mentioned.
    notePeople(
      [...client.guilds.cache.values()].flatMap((guild) =>
        [...guild.members.cache.values()]
          .filter((member) => !member.user.bot)
          .map((member) => sightingOf(member.user, member)),
      ),
    );
    try {
      await registerGlobalCommands();
      initialiseUserMemory();
      initialiseCloneMemory();
    } catch (err) {
      logger.error("[index] Startup step failed after login:", err);
    }
    // Background, not awaited: it holds each user lock only for that file, and the renderer
    // reads legacy entries meanwhile, so readiness does not have to wait for every file
    void migrateUserMemoryFiles().catch((err: unknown) => {
      logger.error("[index] Memory migration failed:", err);
    });
    try {
      await run(client);
    } catch (err) {
      logger.error("[index] Conversation preload failed:", err);
    }
    markBotReady();
    logger.info("✅ Bot is now ready to handle messages.");
  });

  // Bot messages are passed through: the handler uses them to reset the interjection count
  client.on("messageCreate", async (message) => {
    if (!isBotReady()) return;
    try {
      await messageHandler(message);
    } catch (err) {
      logger.error("🛑 Error in message handler:", err);
    }
  });

  client.on("interactionCreate", async (interaction: Interaction) => {
    if (!interaction.isChatInputCommand()) return;
    const command = client.commands.get(interaction.commandName);
    if (!command) return;

    // Before startup finishes or once shutdown has begun, decline everything except /stop:
    // a reply started mid-shutdown could be cut off by the exit, and /stop's own shutdown
    // call is a no-op when one is already under way
    if (!isBotReady() && interaction.commandName !== "stop") {
      try {
        await interaction.reply({
          content: "⏳ I'm starting up or shutting down - try again in a moment.",
          flags: MessageFlags.Ephemeral,
        });
      } catch (err) {
        logger.warn(`[index] Could not decline /${interaction.commandName}:`, err);
      }
      return;
    }

    try {
      await command.execute(interaction);
    } catch (err) {
      logger.error(`🛑 Error executing /${interaction.commandName}:`, err);
      const replyOptions = {
        content: "⚠️ There was an error.",
        flags: MessageFlags.Ephemeral,
      } as const;
      // The interaction may have expired or already been answered; a failed error reply
      // must not escape as an unhandled rejection.
      try {
        if (interaction.deferred || interaction.replied) {
          await interaction.followUp(replyOptions);
        } else {
          await interaction.reply(replyOptions);
        }
      } catch (replyErr) {
        logger.error(
          `[index] Failed to send error reply for /${interaction.commandName}:`,
          replyErr,
        );
      }
    }
  });

  // Rejections are logged only. An uncaught exception leaves the process in an unknown
  // state, so exit non-zero and let Docker's restart policy bring up a clean one.
  // `docker stop` sends SIGTERM, and as PID 1 with no handler Node would ignore it until
  // Docker kills it after 10 seconds.
  process.on("unhandledRejection", (reason) => {
    logger.error("Unhandled promise rejection:", reason);
  });
  process.on("uncaughtException", (err) => {
    logger.error("Uncaught exception, exiting:", err);
    void shutdown(client, 1, CRASH_SHUTDOWN_TIMEOUT_MS);
  });
  for (const signal of ["SIGINT", "SIGTERM"] as const) {
    process.on(signal, () => {
      logger.info(`🛑 ${signal} received, shutting down...`);
      void shutdown(client, 0, SHUTDOWN_TIMEOUT_MS);
    });
  }

  // Start the bot by logging in
  client
    .login(BOT_TOKEN)
    .then(() => logger.info("🚀 Login successful."))
    .catch((err) => logger.error("❌ Login failed:", err));
})();
