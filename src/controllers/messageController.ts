// src/controllers/messageController.ts
// Manages incoming Discord messages: applies rate limits, tracks conversation threads,
// updates long-term memory, triggers AI reply generation, and persists chat state.

import { getBotMode, promptBotName, stickersOffered } from "@/config/botMode";
import type { AiClient } from "@/services/ai/client";
import { followCloneMessage } from "@/services/bankCatchUp";
import {
  cloneCircle,
  cloneMediaRates,
  cloneUserId,
  finishPersonaReply,
  personaExamplesFile,
  personaFollowUps,
  personaLineCap,
  personaPacing,
  personaReplyShare,
  refreshPersona,
} from "@/services/characterService";
import {
  chainThroughLeft,
  clearLeft,
  followUpState,
  noteFollowUp,
  pingKind,
  rollFollowUp,
  settleFollowUp,
  type FollowUpDecision,
  type PingKind,
} from "@/services/conversationState";
import { gifLibraryFor, libraryGifsIn } from "@/services/gifLibrary";
import {
  aboutFor,
  labelOf,
  loadPeople,
  namesFor,
  notePeople,
  peopleNamedIn,
  sightingOf,
  type Sighting,
} from "@/services/peopleService";
import {
  botAnswered,
  formatChannelHistoryLine,
  keepChannelHistory,
  linkMentions,
  MEMORY_REPLY_MAX_CHARS,
  MEMORY_USER_MAX_CHARS,
  replaceGifUrls,
  resolveMentions,
  trimRunaways,
  truncateForMemory,
  userLabel,
  type HistoryMessage,
} from "@/services/promptFormat";
import { RECENT_OWN_KEEP, rollPlainMessage, rollReaction } from "@/services/replyRoll";
import { generateReply, type Nickname, type RepliedTo } from "@/services/replyService";
import { historySpeaker } from "@/services/speakers";
import { updateCloneMemory } from "@/store/cloneMemory";
import { updateUserMemory } from "@/store/userMemory";
import type { Block } from "@/types/block";
import type { ChatMessage, ConversationContext } from "@/types/chat";
import { isBotReady } from "@/utils/botState";
import { RELAY_RE } from "@/utils/dceExchanges";
import {
  createChatMessage,
  displayNameOf,
  guildEmoteNames,
  guildStickerNames,
  isUntaggedBroadcast,
  mapOutsideCode,
  mentionNamesOf,
  reactionAlone,
  replaceEmojiShortcodes,
  resolveReactTag,
  resolveStickerTag,
} from "@/utils/discordHelpers";
import { replyChunked, typingPause } from "@/utils/discordSend";
import { loadConversations, saveConversations } from "@/utils/fileUtils";
import logger from "@/utils/logger";
import { answerWaitMs, lineGapMs } from "@/utils/pacing";
import {
  clampTimeoutMs,
  getCooldownConfig,
  getCooldownContext,
  getInterjectionChance,
  INTERJECTION_MIN_MESSAGES,
  interjectionGapOpen,
  isCooldownActive,
  manageCooldown,
  noteInterjection,
} from "@/utils/rateControl";
import { fetchedImageBlocks } from "@/utils/urlExtractor/extractInlineImages";
import { extractInputs } from "@/utils/urlExtractor/index";
import { Client, Message, MessageType } from "discord.js";

/**
 * Maximum number of messages a thread holds before it is reset. Nothing is lost: every
 * exchange is already in long-term memory, which renders the dropped turns once their
 * message IDs leave the thread.
 */
const MESSAGE_LIMIT = 10;

/** Channel messages fetched for a fresh thread; promptFormat trims them to its budget. */
const CHANNEL_HISTORY_FETCH = 20;

/** Recent history lines checked for the sender before a plain message counts as a new exchange. */
const NEW_EXCHANGE_LOOKBACK = 6;

/** Maximum threads kept in memory per context before the oldest are dropped. */
const THREAD_LIMIT = 100;

const histories = new Map<string, Map<string, ConversationContext>>();
const idMaps = new Map<string, Map<string, string>>();

/** Per channel, the bot's last {@link RECENT_OWN_KEEP} sent replies, oldest first; memory only. */
const recentOwn = new Map<string, string[]>();

/**
 * Remember a reply the bot sent, for the repeat guard in that channel.
 * @param channelId - Channel it went to.
 * @param text - The text as sent.
 */
function rememberOwn(channelId: string, text: string): void {
  if (!text.trim()) return;
  const kept = recentOwn.get(channelId) ?? [];
  kept.push(text);
  recentOwn.set(channelId, kept.slice(-RECENT_OWN_KEEP));
}

/** The persona's own GIFs kept per channel, so none posts twice running. */
const RECENT_GIFS_KEEP = 5;

/** Per channel, URLs of the last {@link RECENT_GIFS_KEEP} library GIFs sent, oldest first. */
const recentGifs = new Map<string, string[]>();

/**
 * Remember the library GIFs a sent reply carried, so the next picks in that channel skip them.
 * @param channelId - Channel it went to.
 * @param text - The text as sent.
 */
function rememberGifs(channelId: string, text: string): void {
  const library = getBotMode() === "persona" ? gifLibraryFor(personaExamplesFile) : null;
  const sent = library ? libraryGifsIn(library, text) : [];
  if (!sent.length) return;
  const kept = [...(recentGifs.get(channelId) ?? []), ...sent];
  recentGifs.set(channelId, kept.slice(-RECENT_GIFS_KEEP));
}

/**
 * Per context, the ID of each follow-up chunk of a multi-message reply mapped to the reply's
 * first chunk. History holds one assistant entry per reply, keyed by the first chunk, so a
 * reply to chunk 2+ has its replyToId rewritten through this map or the chain walk would
 * stop there. Held in memory only: after a restart a reply to a follow-up chunk is not
 * found in the ID map either, so it starts a fresh thread.
 */
const chunkAliases = new Map<string, Map<string, string>>();

/**
 * Fetch a context's chunk alias map, creating it on first use.
 * @param contextKey - Guild ID, or user ID for a DM.
 * @returns The context's alias map from {@link chunkAliases}.
 */
function aliasesFor(contextKey: string): Map<string, string> {
  let aliases = chunkAliases.get(contextKey);
  if (!aliases) {
    aliases = new Map();
    chunkAliases.set(contextKey, aliases);
  }
  return aliases;
}

/** In-flight loads per context key, so two quick messages share one disk read. */
const pendingLoads = new Map<string, Promise<void>>();

/**
 * Drop the least recently used threads and their message-ID mappings once a context
 * exceeds {@link THREAD_LIMIT}, keeping long-running instances memory-bounded. Map insertion
 * order doubles as recency because {@link touchThread} re-inserts a thread on every use.
 * Dropped thread IDs are collected first so the ID map is swept once, not once per thread,
 * which matters when a large saved file is trimmed on load.
 * @param convMap - Thread map for one context.
 * @param convIds - Message-ID to thread-ID map for the same context.
 * @param aliases - Chunk alias map for the same context; entries for dropped IDs go too.
 */
function pruneThreads(
  convMap: Map<string, ConversationContext>,
  convIds: Map<string, string>,
  aliases: Map<string, string>,
): void {
  if (convMap.size <= THREAD_LIMIT) return;
  const dropped = new Set<string>();
  for (const threadId of convMap.keys()) {
    if (convMap.size <= THREAD_LIMIT) break;
    convMap.delete(threadId);
    dropped.add(threadId);
  }
  for (const [msgId, threadId] of convIds) {
    if (!dropped.has(threadId)) continue;
    convIds.delete(msgId);
    aliases.delete(msgId);
  }
}

/**
 * Fetch a thread, creating it if missing, and move it to the most recent end of the map
 * so {@link pruneThreads} evicts by last use rather than by creation.
 * @param convMap - Thread map for one context.
 * @param convIds - Message-ID to thread-ID map for the same context.
 * @param aliases - Chunk alias map for the same context.
 * @param threadId - Thread to fetch.
 * @returns The thread's conversation context.
 */
function touchThread(
  convMap: Map<string, ConversationContext>,
  convIds: Map<string, string>,
  aliases: Map<string, string>,
  threadId: string,
): ConversationContext {
  const existing = convMap.get(threadId);
  if (existing) {
    convMap.delete(threadId);
    convMap.set(threadId, existing);
    return existing;
  }
  const created: ConversationContext = { messages: new Map() };
  convMap.set(threadId, created);
  pruneThreads(convMap, convIds, aliases);
  return created;
}

/**
 * Make sure a context's saved threads are in memory before it is used. Without this, a
 * context that was not preloaded (any DM) would start empty and the next save would
 * overwrite its file. Concurrent callers for the same key await the same load.
 * @param contextKey - Guild ID, or user ID for a DM.
 * @returns Promise that resolves once the context is present in memory.
 */
async function ensureContextLoaded(contextKey: string): Promise<void> {
  if (histories.has(contextKey)) return;
  let pending = pendingLoads.get(contextKey);
  if (!pending) {
    pending = loadConversations(contextKey, histories, idMaps)
      .then(() =>
        pruneThreads(histories.get(contextKey)!, idMaps.get(contextKey)!, aliasesFor(contextKey)),
      )
      .finally(() => pendingLoads.delete(contextKey));
    pendingLoads.set(contextKey, pending);
  }
  await pending;
}

/** Contexts whose threads changed since they were last written to disk. */
const dirtyContexts = new Set<string>();

/** Tail of the save queue, so overlapping saves of one file land in request order. */
let saveQueue: Promise<void> = Promise.resolve();

let saveTimer: NodeJS.Timeout | undefined;

/**
 * Write every dirty context, one file per call so a failure is pinned to its own context.
 * Each key leaves the dirty set before its write starts: saveConversations snapshots the
 * threads synchronously, so a change made while the write is in flight marks the key dirty
 * again and is picked up next time. A failed key goes back in the set for the next save.
 * @returns Promise that resolves once every dirty context is written; rejects if any write failed.
 */
function saveDirtyContexts(): Promise<void> {
  const run = saveQueue.then(async () => {
    const failures: unknown[] = [];
    for (const key of [...dirtyContexts]) {
      const convs = histories.get(key);
      dirtyContexts.delete(key);
      if (!convs) continue;
      try {
        await saveConversations(new Map([[key, convs]]));
      } catch (err) {
        dirtyContexts.add(key);
        failures.push(err);
      }
    }
    if (failures.length) {
      throw new AggregateError(
        failures,
        `Failed to save ${failures.length} conversation context(s)`,
      );
    }
  });
  // Keep the queue alive after a failure so later saves still run
  saveQueue = run.catch(() => {});
  return run;
}

/** Debounce window between the last change and the save. */
const SAVE_DEBOUNCE_MS = 5000;

/** Wait before retrying a failed save; long enough that a persistent disk fault cannot spin. */
const SAVE_RETRY_MS = 30_000;

/**
 * Debounces conversation persistence, writing dirty contexts once `delayMs` passes with no
 * further change. A failed save leaves its keys dirty and schedules a retry after
 * {@link SAVE_RETRY_MS}, unless a newer change has already scheduled a save of its own.
 * @param delayMs - Wait before writing.
 */
function scheduleSave(delayMs = SAVE_DEBOUNCE_MS): void {
  clearTimeout(saveTimer);
  saveTimer = setTimeout(() => {
    saveTimer = undefined;
    saveDirtyContexts().catch((err) => {
      logger.error("[messageController] Failed to save conversations; retrying later:", err);
      if (!saveTimer && dirtyContexts.size > 0) scheduleSave(SAVE_RETRY_MS);
    });
  }, delayMs);
}

/**
 * Record that a context's threads changed and schedule a debounced save.
 * @param contextKey - Guild ID, or user ID for a DM.
 */
function markDirty(contextKey: string): void {
  dirtyContexts.add(contextKey);
  scheduleSave();
}

/**
 * Cancel any pending debounced save and write every dirty context now. Called on shutdown
 * so the last few seconds of replies are not lost to the debounce window.
 * @returns Promise that resolves once every dirty context has been written; rejects if any write failed.
 */
export async function flushConversations(): Promise<void> {
  clearTimeout(saveTimer);
  saveTimer = undefined;
  await saveDirtyContexts();
}

/** Reply workflows currently running, so shutdown can wait for them before flushing. */
const inFlightReplies = new Set<Promise<void>>();

/**
 * Register a reply workflow in {@link inFlightReplies} until it settles. Used for message
 * replies here and for /ask, so shutdown waits on both.
 * @param task - The running reply.
 * @returns The same promise, for the caller to await.
 */
export function trackReply(task: Promise<void>): Promise<void> {
  inFlightReplies.add(task);
  const done = (): void => {
    inFlightReplies.delete(task);
  };
  // Two-argument then, not finally: finally would re-raise a rejection on a promise no one awaits
  task.then(done, done);
  return task;
}

/**
 * Wait for every reply workflow running right now to finish or fail. The caller applies
 * its own deadline.
 * @returns Promise that resolves once all current replies have settled.
 */
export async function waitForInFlightReplies(): Promise<void> {
  await Promise.allSettled([...inFlightReplies]);
}

/** Tail of each thread's queue, keyed by context and thread; removed once the queue drains. */
const threadTails = new Map<string, Promise<void>>();

/**
 * Run work for one thread after any earlier work for the same thread has finished.
 * Without this, two replies into one thread could both pass the {@link MESSAGE_LIMIT} check,
 * and one reset would wipe the other's in-flight user message.
 * @param key - Context-qualified thread key.
 * @param fn - Work to run while holding the thread.
 * @returns Whatever `fn` resolves to.
 */
async function withThreadLock<T>(key: string, fn: () => Promise<T>): Promise<T> {
  const previous = threadTails.get(key) ?? Promise.resolve();
  let release!: () => void;
  const held = new Promise<void>((resolveHeld) => {
    release = resolveHeld;
  });
  // The tail only ever resolves (held is never rejected), so a failed reply cannot jam the queue
  const tail = previous.then(() => held);
  threadTails.set(key, tail);
  await previous;
  try {
    return await fn();
  } finally {
    release();
    if (threadTails.get(key) === tail) threadTails.delete(key);
  }
}

/** How many of the channel's cached messages count as recent speakers the bot may ping. */
const RECENT_SPEAKER_SCAN = 50;

/**
 * Everyone a reply could name, keyed by user ID, so {@link linkMentions} can turn "@Name"
 * back into a real mention: the author being answered, anyone their message mentions,
 * every speaker in the thread, and the authors of the channel's latest cached messages.
 * The cache already holds what the bot has seen (channel history fetches land there too),
 * so this costs no API call. Bots, the bot itself included, are left out.
 * @param message - Message being answered.
 * @param conversation - The thread the reply belongs to.
 * @param botId - The bot's own user ID.
 * @returns Names each user can go by.
 */
function mentionTargets(
  message: Message,
  conversation: ConversationContext,
  botId: string,
): Map<string, Set<string>> {
  const people = new Map<string, Set<string>>();
  const add = (id: string, ...names: (string | null | undefined)[]): void => {
    if (id === botId || message.client.users.cache.get(id)?.bot) return;
    const known = people.get(id) ?? new Set<string>();
    for (const name of names) if (name) known.add(name);
    people.set(id, known);
  };
  add(
    message.author.id,
    displayNameOf(message),
    message.author.globalName,
    message.author.username,
  );
  for (const user of message.mentions.users.values()) add(user.id, user.globalName, user.username);
  for (const member of message.mentions.members?.values() ?? []) add(member.id, member.displayName);
  for (const turn of conversation.messages.values()) {
    if (turn.userId) add(turn.userId, turn.displayName, turn.name);
  }
  const recent = [...message.channel.messages.cache.values()]
    .filter((msg) => !msg.author.bot)
    .sort((a, b) => b.createdTimestamp - a.createdTimestamp)
    .slice(0, RECENT_SPEAKER_SCAN);
  for (const msg of recent) {
    add(msg.author.id, displayNameOf(msg), msg.author.globalName, msg.author.username);
  }
  // Their label (the name the model knows them by) and what friends call them, so "@Sam"
  // pings the right one too
  for (const [id, known] of people) {
    const label = loadPeople().get(id)?.label;
    if (label) known.add(label);
    for (const name of namesFor(id)) known.add(name);
  }
  return people;
}

/**
 * Other names of the people {@link mentionTargets} finds, then of anyone from the people
 * list named in the thread or channel history, so "emma said" ties to Emma even when she
 * isn't in the conversation, then in persona mode the clone's most-named friends. Nicknames
 * come from the member cache, or the people list's last sighting for someone not cached; real
 * names and about notes come from the people list. People known only by username are left out.
 * @param message - Message being answered.
 * @param conversation - The thread the reply belongs to.
 * @param botId - The bot's own user ID.
 * @param channelHistory - Channel history the model will see, if any.
 * @returns Each person's username and other names, the author first.
 */
async function nicknamesOf(
  message: Message,
  conversation: ConversationContext,
  botId: string,
  channelHistory?: string,
): Promise<Nickname[]> {
  const ids = new Set(mentionTargets(message, conversation, botId).keys());
  const said = [...conversation.messages.values()].map((t) => t.content);
  if (channelHistory) said.push(channelHistory);
  for (const id of peopleNamedIn(said.join("\n"))) if (id !== botId) ids.add(id);
  // Then the people the clone names most, after those present so the cap drops them first
  if (getBotMode() === "persona") {
    for (const id of cloneCircle(loadPeople())) if (id !== botId) ids.add(id);
  }
  const out: Nickname[] = [];
  for (const id of ids) {
    const member = message.guild?.members.cache.get(id);
    // Someone only named in the text may not be cached yet; the fetch caches them for later
    const user =
      member?.user ??
      message.client.users.cache.get(id) ??
      (await message.client.users.fetch(id).catch(() => null));
    // The people file remembers the last username and nickname seen, for people not cached
    const stored = loadPeople().get(id);
    const current = user?.username ?? stored?.username;
    if (!current) continue;
    // Named by their label, the same name their history lines and turns carry
    const username = labelOf(id, current);
    let nickname = stored?.nickname;
    if (member) nickname = member.displayName !== current ? member.displayName : undefined;
    if (nickname === username) nickname = undefined;
    const called = namesFor(id);
    const about = aboutFor(id);
    if (nickname || called.length || about) out.push({ username, nickname, called, about });
  }
  return out;
}

/**
 * Everyone a message shows: its author and the people it mentions, bots left out, with
 * server nicknames when the message came from a server.
 * @param message - Any incoming message.
 * @returns Sightings for the people list.
 */
function peopleSeenIn(message: Message): Sighting[] {
  const seen: Sighting[] = [];
  if (!message.author.bot) seen.push(sightingOf(message.author, message.member));
  for (const user of message.mentions.users.values()) {
    if (!user.bot) seen.push(sightingOf(user, message.mentions.members?.get(user.id)));
  }
  return seen;
}

/**
 * Relabel a thread's turns with each speaker's label, so a turn saved before the people list
 * had one doesn't read as a second person. Speakers with no label and not in the user cache
 * keep the stored name.
 * @param conversation - The thread about to be sent.
 * @param client - Client whose user cache holds current usernames.
 */
function refreshSpeakerLabels(conversation: ConversationContext, client: Client): void {
  for (const turn of conversation.messages.values()) {
    if (!turn.userId) continue;
    const current = client.users.cache.get(turn.userId)?.username ?? turn.displayName;
    if (current) turn.displayName = labelOf(turn.userId, current);
  }
}

const interjectionTimers = new Map<string, NodeJS.Timeout>();

/** Human messages in each channel since this bot last spoke there; other bots neither count nor reset it. */
const messagesSinceBot = new Map<string, number>();

/** What the follow-up roll decided for a message, and the message of theirs left before it. */
interface FollowUpPlan extends FollowUpDecision {
  /** How the message reached the bot. */
  kind: PingKind;
  /** ID of their last message, when the bot left it unanswered. */
  leftId?: string;
}

/**
 * Performs the full reply workflow for a single incoming message. A message the follow-up roll
 * left gets no typing, no cooldown and no model call: it is only recorded in its thread. What
 * came of an answered one is recorded once known, whether the workflow returns or throws.
 * @param message - The Discord message to reply to.
 * @param client - The Discord client instance.
 * @param ai - Client for model calls.
 * @param interject - True if this is a spontaneous interjection rather than a direct reply.
 * @param followUp - Persona mode: what the follow-up roll decided; absent answers as usual.
 */
async function doReply(
  message: Message,
  client: Client,
  ai: AiClient,
  interject: boolean,
  followUp?: FollowUpPlan,
): Promise<void> {
  let sent = false;
  try {
    sent = await replyWorkflow(message, client, ai, interject, followUp);
  } finally {
    if (followUp) {
      const { channelId, id, createdTimestamp: at } = message;
      settleFollowUp({ channelId, userId: message.author.id, id, at }, followUp, sent);
    }
  }
  // Spoken to again since, so their next message isn't treated as following one left on read
  if (sent && interject) clearLeft(message.channelId, message.author.id);
}

/**
 * The reply workflow behind {@link doReply}.
 * @param message - The Discord message to reply to.
 * @param client - The Discord client instance.
 * @param ai - Client for model calls.
 * @param interject - True if this is a spontaneous interjection rather than a direct reply.
 * @param followUp - Persona mode: what the follow-up roll decided; absent answers as usual.
 * @returns Whether the bot's reply (or an interjection's reaction) went out.
 */
async function replyWorkflow(
  message: Message,
  client: Client,
  ai: AiClient,
  interject: boolean,
  followUp?: FollowUpPlan,
): Promise<boolean> {
  // A fine-tune saw a ping of the person it was trained on as "@name" in every record, so the
  // ping stays in under that name; other modes drop it, as the prompt already says who is asked
  const finetune = getBotMode() === "finetune";
  const botPing = finetune ? `@${promptBotName(client.user!.displayName)}` : "";
  const cleanContent = message.content
    .replace(new RegExp(`<@!?${client.user!.id}>`, "g"), botPing)
    .trim();
  const left = followUp?.outcome === "left";

  if (!left && message.channel.isTextBased() && "sendTyping" in message.channel) {
    message.channel.sendTyping().catch(() => {});
  }

  const userId = message.author.id;
  const guildId = message.guild?.id ?? null;

  // A left message sends nothing, so there is nothing to cool down
  if (!left) {
    const { useCooldown, cooldownTime } = getCooldownConfig(guildId);
    const cdKey = getCooldownContext(guildId, userId);
    if (useCooldown && isCooldownActive(cdKey)) {
      // An interjection was never asked for, so a cooldown warning would be noise
      if (interject) return false;
      const warn = await message.reply(`⏳ Cooldown: ${cooldownTime.toFixed(2)}s`);
      setTimeout(() => warn.delete().catch(() => {}), clampTimeoutMs(cooldownTime * 1000));
      return false;
    }
    if (useCooldown) manageCooldown(guildId, userId);
  }

  const contextKey = guildId ?? userId;
  await ensureContextLoaded(contextKey);

  const convIds = idMaps.get(contextKey)!;
  // A fine-tune was trained on one turn after fresh channel history, never on a long thread, so
  // in finetune mode every message starts its own; earlier replies show up in the history
  const replyToId = message.reference?.messageId;
  const threadId =
    !finetune && replyToId && convIds.has(replyToId)
      ? convIds.get(replyToId)!
      : `${message.channel.id}-${message.id}`;

  // The cooldown check stays above so a cooled-down message is answered without queueing
  let sent = false;
  await withThreadLock(`${contextKey}:${threadId}`, async () => {
    if (left) recordUserTurn(message, client, contextKey, threadId, cleanContent);
    else {
      sent = await replyInThread(
        message,
        client,
        ai,
        interject,
        contextKey,
        threadId,
        cleanContent,
        followUp,
      );
    }
  });
  return sent;
}

/** A message recorded as a user turn, and where it went. */
interface RecordedTurn {
  conversation: ConversationContext;
  convIds: Map<string, string>;
  aliases: Map<string, string>;
  userChat: ChatMessage;
  /** The text as the model sees it, mentions resolved. */
  promptContent: string;
}

/**
 * Record a message as a user turn in its thread and mark the context for saving. A left
 * message stops here, so the next reply sees what the bot missed; long-term memory gets
 * nothing for it. Callers hold the thread's lock.
 * @param message - The message.
 * @param client - The Discord client instance.
 * @param contextKey - Guild ID, or user ID for a DM.
 * @param threadId - Thread the message belongs to.
 * @param cleanContent - Message text with the bot's own mention stripped.
 * @param leftId - ID of their message the bot left before this one, to chain through it.
 * @returns The thread and the turn.
 */
function recordUserTurn(
  message: Message,
  client: Client,
  contextKey: string,
  threadId: string,
  cleanContent: string,
  leftId?: string,
): RecordedTurn {
  const convIds = idMaps.get(contextKey)!;
  const aliases = aliasesFor(contextKey);
  convIds.set(message.id, threadId);

  const conversation = touchThread(histories.get(contextKey)!, convIds, aliases, threadId);
  refreshSpeakerLabels(conversation, client);

  // Mentions become "@Name" here, once, so the thread, memory and prompt all hold the same
  // readable text; the message's mention collections are gone once it leaves this handler
  const promptContent = resolveMentions(cleanContent, mentionNamesOf(message));
  const userChat = createChatMessage(message, "user", client.user!.displayName);
  userChat.content = promptContent;
  // A reply to a follow-up chunk points at the first chunk, where the assistant turn lives
  if (userChat.replyToId)
    userChat.replyToId = aliases.get(userChat.replyToId) ?? userChat.replyToId;
  chainThroughLeft(conversation.messages, userChat, leftId);
  conversation.messages.set(message.id, userChat);
  markDirty(contextKey);
  return { conversation, convIds, aliases, userChat, promptContent };
}

/** Longest text quoted from the message someone replied to. */
const REPLIED_TO_MAX_CHARS = 600;

/**
 * A name a link-fixing bot may credit: Discord's own length, and nothing that could end the
 * bracketed label it goes in, since any webhook can write one.
 */
const RELAYED_NAME_RE = /^[^[\]\n]{1,32}$/;

/**
 * Make an old message's pictures safe to send. The provider fetches a picture given by address
 * itself, and one dead address (a deleted sticker, an expired link) fails the whole reply.
 * @param original - The message, freshly fetched, so its attachments' own links are good.
 * @param blocks - What was read from it.
 * @returns The blocks, with any other picture downloaded, or dropped when it won't load.
 */
async function withLivePictures(original: Message, blocks: readonly Block[]): Promise<Block[]> {
  const fresh = new Set(original.attachments.map((a) => a.url));
  const checked = await Promise.all(
    blocks.map(async (b) =>
      b.type !== "image_url" || b.image_url.url.startsWith("data:") || fresh.has(b.image_url.url)
        ? [b]
        : ((await fetchedImageBlocks(b.image_url.url)) ?? []),
    ),
  );
  return checked.flat();
}

/**
 * Read the message someone replied to, so "thoughts?" under a picture reaches the model with the
 * picture. The bot's own messages are left out, since the thread holds them. A link-fixing bot's
 * repost is credited to whoever shared the link.
 * @param message - The reply.
 * @param botId - The bot's user ID.
 * @returns Who posted it, its text and what it shows, or undefined when it replies to nothing
 *   the bot can read.
 */
export async function readRepliedTo(
  message: Message,
  botId: string,
): Promise<RepliedTo | undefined> {
  // A forward also carries a reference, but answers nobody
  const id = message.reference?.messageId;
  if (message.type !== MessageType.Reply || !id) return undefined;
  // Saves fetching the most common case; the fetched author settles it when this is missing
  if (message.mentions.repliedUser?.id === botId) return undefined;
  try {
    // Never from the cache: attachment links expire within a day, and a dead one fails the reply
    const original = await message.channel.messages.fetch({ message: id, force: true });
    if (original.author.id === botId) return undefined;
    const content = resolveMentions(original.content, mentionNamesOf(original));
    const relay = original.author.bot ? RELAY_RE.exec(content) : null;
    const sharer = relay?.[1]?.trim() ?? "";
    const { blocks } = await extractInputs(original);
    return {
      id: original.id,
      authorId: original.author.id,
      speaker: userLabel(
        RELAYED_NAME_RE.test(sharer)
          ? sharer
          : labelOf(original.author.id, original.author.username),
      ),
      text: (relay ? relay[2]! : content).trim().slice(0, REPLIED_TO_MAX_CHARS).toWellFormed(),
      blocks: await withLivePictures(original, blocks),
    };
  } catch (err) {
    logger.warn(`[messageController] Could not read what ${message.id} replies to:`, err);
    return undefined;
  }
}

/**
 * The part of the reply workflow that reads and writes one thread. Callers hold the
 * thread's lock, so the history, the thread reset and ID mappings never interleave
 * with another reply into the same thread.
 * @param message - The Discord message to reply to.
 * @param client - The Discord client instance.
 * @param ai - Client for model calls.
 * @param interject - True if this is a spontaneous interjection rather than a direct reply.
 * @param contextKey - Guild ID, or user ID for a DM.
 * @param threadId - Thread the message belongs to.
 * @param cleanContent - Message text with the bot's own mention stripped.
 * @param followUp - Persona mode: the follow-up roll's decision, and the message left.
 * @returns Whether the bot's reply, or an interjection's reaction, went out.
 */
async function replyInThread(
  message: Message,
  client: Client,
  ai: AiClient,
  interject: boolean,
  contextKey: string,
  threadId: string,
  cleanContent: string,
  followUp?: FollowUpPlan,
): Promise<boolean> {
  const userId = message.author.id;
  const finetune = getBotMode() === "finetune";
  const botName = promptBotName(client.user!.displayName);
  // The cloned person's lines read as "You" in finetune mode, as in its training records
  const speakers = {
    botId: client.user!.id,
    ...(finetune && cloneUserId ? { cloneId: cloneUserId } : {}),
    answeringId: userId,
  };
  const { conversation, convIds, aliases, userChat, promptContent } = recordUserTurn(
    message,
    client,
    contextKey,
    threadId,
    cleanContent,
    followUp?.leftId,
  );

  // Channel history is only used by replyService on new threads; skip the fetch otherwise
  let channelHistory: string | undefined;
  let historyMessages: HistoryMessage[] | undefined;
  let historyReplyTo: string | null | undefined;
  if (conversation.messages.size <= 1) {
    try {
      const fetched = await message.channel.messages.fetch({ limit: CHANNEL_HISTORY_FETCH });
      const now = Date.now();
      const newestFirst = Array.from(fetched.values())
        .filter((msg) => msg.id !== message.id)
        .sort((a, b) => b.createdTimestamp - a.createdTimestamp);
      const lines: HistoryMessage[] = [];
      for (const msg of newestFirst) {
        const speaker = historySpeaker(msg.author.id, msg.author.username, speakers);
        const content = resolveMentions(msg.content, mentionNamesOf(msg));
        const line = formatChannelHistoryLine({
          timestamp: msg.createdTimestamp,
          speaker,
          content,
          hasAttachment: msg.attachments.size > 0 || msg.stickers.size > 0,
          now,
        });
        const replyToId = msg.reference?.messageId;
        if (line) {
          lines.push({
            id: msg.id,
            authorId: msg.author.id,
            speaker,
            content,
            line,
            ...(replyToId ? { replyToId } : {}),
          });
        }
      }
      historyMessages = keepChannelHistory(lines);
      channelHistory = historyMessages.map((m) => m.line).join("\n") || undefined;
      // Only a reply into the kept lines is named. A plain message is a new exchange only in
      // a guild, from someone asking (not an interjection) with no line, and no bot answer to
      // them, in the last few: a DM or a follow-up without the reply button carries on, so it
      // gets no note.
      const refId = message.reference?.messageId;
      const kept = historyMessages;
      const start = Math.max(0, kept.length - NEW_EXCHANGE_LOOKBACK);
      const recentlyTalking = kept
        .slice(start)
        .some(
          (m, i) =>
            m.authorId === userId ||
            (m.speaker === "You" && botAnswered(kept, start + i) === userId),
        );
      if (refId) historyReplyTo = historyMessages.find((m) => m.id === refId)?.line;
      else if (message.guild && !interject && !recentlyTalking) {
        historyReplyTo = null;
      }
    } catch (err) {
      logger.error("[messageController] Failed to fetch channel history:", err);
    }
  }

  const [{ blocks, genericUrls }, readReply] = await Promise.all([
    extractInputs(message),
    readRepliedTo(message, client.user!.id),
  ]);
  // A fine-tune never saw a quoted reply to its own person: in training that line only shows in
  // the history, which the reply note points at. Judged by the fetched author, since
  // repliedUser is missing when the reply doesn't ping
  const repliedTo =
    finetune && cloneUserId && readReply?.authorId === cloneUserId ? undefined : readReply;

  if (conversation.messages.size >= MESSAGE_LIMIT) {
    // Reset the thread but keep the message being answered - clearing it too would
    // hand generateReply an empty prompt. Old ID mappings die with the history.
    conversation.messages.clear();
    conversation.messages.set(message.id, userChat);
    for (const [msgId, tid] of convIds) {
      if (tid !== threadId || msgId === message.id) continue;
      convIds.delete(msgId);
      aliases.delete(msgId);
    }
    markDirty(contextKey);
  }

  const scope = message.guild ? message.guild.id : "dm";
  // A fine-tune never learnt to choose a reaction, so its joining in is sometimes one at the
  // person's measured rate, drawn here instead of by the model
  if (finetune && interject) {
    const emoji = rollReaction(cloneMediaRates());
    const rolled = emoji ? resolveReactTag(`[REACT: ${emoji}]`, message.guild).reaction : undefined;
    if (rolled) return reactInstead(message, rolled, userChat.displayName, promptContent, scope);
  }
  const { text, mathBuffers, failed, unsendable } = await generateReply(
    conversation.messages,
    message.id,
    ai,
    userId,
    {
      botName,
      scope,
      channelHistory,
      historyMessages,
      historyReplyTo,
      blocks,
      genericUrls,
      ...(repliedTo ? { repliedTo } : {}),
      emoteNames: message.guild ? guildEmoteNames(message.guild) : [],
      stickerNames: message.guild && stickersOffered() ? guildStickerNames(message.guild) : [],
      interject,
      nicknames: await nicknamesOf(message, conversation, client.user!.id, channelHistory),
      recentOwn: recentOwn.get(message.channelId) ?? [],
      recentGifs: recentGifs.get(message.channelId) ?? [],
    },
  );

  // Nobody asked for an interjection, so a failure notice would be an unprompted error
  if (failed && interject) {
    logger.warn(`[messageController] Interjection on ${message.id} failed; staying silent`);
    return false;
  }
  // replyService has logged why; nothing is sent, and no fallback text stands in
  if (unsendable) return false;

  const attachments = mathBuffers.map((buf, i) => ({ attachment: buf, name: `math-${i}.png` }));
  // A sticker tag is pulled out before emotes resolve, so its name is never read as text.
  // An error notice carries no tag, so this is a no-op on a failed reply.
  // The reaction tag comes out at the same point, so a :name: inside it is not resolved
  // as an emote in the text.
  const { text: stickerless, sticker } = resolveStickerTag(text, message.guild);
  const { text: untagged, reaction: tagged } = resolveReactTag(stickerless, message.guild);
  const resolved = message.guild ? replaceEmojiShortcodes(untagged, message.guild) : untagged;
  // A reply that was nothing but unresolvable emotes resolves to an empty string, which the
  // Discord API rejects; send the unresolved text rather than throwing away the whole reply.
  // A sticker on its own is a whole reply, so empty text is kept when one is attached.
  let output = resolved || (sticker ? "" : untagged);
  // A reaction stands in for a reply and never rides along with one. Only an interjection is
  // offered one; replyService strips the tag from a reply to someone who spoke to the bot.
  const reaction = interject ? reactionAlone(tagged, output, !!sticker) : undefined;

  if (reaction) return reactInstead(message, reaction, userChat.displayName, promptContent, scope);

  // Persona typing habits, and a fine-tune's runaway loops cut (outside code, where repeated
  // lines are real), applied before anything is stored so history matches what was sent
  if (!failed) {
    output = finishPersonaReply(output);
    if (finetune) output = mapOutsideCode(output, trimRunaways);
  }

  // Only the sent text carries <@id> tags; history and memory keep "@Name", since stored
  // mention tags are stripped from the prompt and the model would lose who was named
  const people = mentionTargets(message, conversation, client.user!.id);
  // Code is left alone (an @Test annotation is not a person), and one set across the pieces
  // keeps each person to one ping per reply
  const linked = new Set<string>();
  const linkedOutput = mapOutsideCode(output, (prose) => linkMentions(prose, people, linked));
  // A cloned person's lines (persona or fine-tune) go out as separate messages at their own
  // pace, the way they send a burst, after about as long as they take to answer; some answers
  // go out plain rather than as a Discord reply, at their rate
  const clone = !failed && getBotMode() !== "plain";
  const pacing = clone ? personaPacing() : undefined;
  if (pacing) {
    const wait = answerWaitMs(pacing, Date.now() - message.createdTimestamp);
    const channel = message.channel;
    await typingPause(wait, () =>
      channel.isSendable() ? channel.sendTyping() : Promise.resolve(),
    );
  }
  const sent = await replyChunked(
    message,
    linkedOutput,
    attachments,
    sticker?.id,
    clone ? personaLineCap() : false,
    clone && rollPlainMessage(personaReplyShare()),
    pacing ? (line) => lineGapMs(pacing, line) : undefined,
  );
  const [first] = sent;
  if (!first) {
    logger.warn(`[messageController] Empty reply for message ${message.id}; nothing sent`);
    return false;
  }
  // An error message is shown to the user but is not the bot's turn: recording it would
  // feed a "couldn't reach" notice back to the model as something it said
  if (failed) return false;

  // Map every sent chunk to the thread; history keeps one assistant entry with the full
  // text (even when a failed follow-up cut the send short) keyed by the first chunk, so a
  // long reply uses one MESSAGE_LIMIT slot. The alias leads a reply to chunk 2+ back to it.
  for (const part of sent) {
    convIds.set(part.id, threadId);
    if (part.id !== first.id) aliases.set(part.id, first.id);
  }
  // The sticker is noted in the text so the model sees what it sent and does not repeat it.
  // Only when it actually went out: a rejected sticker is dropped on send, and noting it
  // anyway would keep a dead name in history for the model to pick again.
  const stickerSent = !!sticker && (sent.at(-1)?.stickers.size ?? 0) > 0;
  rememberOwn(message.channelId, output);
  rememberGifs(message.channelId, output);
  const recorded = [output, stickerSent ? `[sticker: ${sticker.name}]` : ""]
    .filter(Boolean)
    .join("\n")
    .trim();
  // The answer chains to the message it answered even when it went out plain, with no reference
  conversation.messages.set(first.id, {
    ...createChatMessage(first, "assistant", botName),
    content: recorded,
    replyToId: message.id,
  });
  markDirty(contextKey);

  // Store what was actually sent, not the raw completion: an emote the guild does not have is
  // dropped on the way out, and recording the shortcode anyway would feed the invented name
  // back through long-term memory and teach the model to keep using it. GIF URLs become
  // "[GIF]" so the model never sees a CDN link it could copy.
  await rememberExchange(message, userChat.displayName, promptContent, scope, {
    timestamp: first.createdTimestamp,
    messageId: first.id,
    content: replaceGifUrls(recorded),
  });
  return true;
}

/**
 * React to a message in place of a reply. With no sent message there is no thread turn to key
 * the reaction on, so memory alone records it; the entry has no message ID, so the renderer
 * always shows it and the model knows it reacted. A failed react (missing permission, emote
 * deleted, message gone) leaves the interjection silent, as nobody asked for it.
 * @param message - Message reacted to.
 * @param reaction - The resolved reaction.
 * @param reaction.id - What `message.react` takes.
 * @param reaction.label - How it reads in text.
 * @param displayName - Author's display name, labelling their half in memory.
 * @param promptContent - The author's text as the model saw it.
 * @param scope - Guild ID or "dm".
 * @returns Whether the reaction went on.
 */
async function reactInstead(
  message: Message,
  reaction: { id: string; label: string },
  displayName: string | undefined,
  promptContent: string,
  scope: string,
): Promise<boolean> {
  try {
    await message.react(reaction.id);
  } catch (err) {
    logger.warn(`[messageController] Could not react ${reaction.label} to ${message.id}:`, err);
    return false;
  }
  logger.info(`👍 Reacted ${reaction.label} to ${message.id} without a reply`);
  await rememberExchange(message, displayName, promptContent, scope, {
    timestamp: Date.now(),
    content: `[reacted: ${reaction.label}]`,
  });
  return true;
}

/**
 * Record both halves of an exchange in the author's long-term memory: storing only the reply
 * leaves memory with no record of anything the user actually said. The message IDs let the
 * renderer skip turns still in the thread, and the scope keeps a DM fact out of guild replies.
 * @param message - Message that was answered.
 * @param displayName - Author's display name, labelling their half.
 * @param promptContent - The author's text as the model saw it; skipped when empty.
 * @param scope - Guild ID or "dm".
 * @param reply - The bot's half: when it happened, the sent message's ID if any, and its text.
 * @param reply.timestamp - When the reply was sent or the reaction added.
 * @param reply.messageId - ID of the sent reply; absent for a reaction-only reply.
 * @param reply.content - Reply text as recorded in history.
 */
async function rememberExchange(
  message: Message,
  displayName: string | undefined,
  promptContent: string,
  scope: string,
  reply: { timestamp: number; messageId?: string; content: string },
): Promise<void> {
  const userId = message.author.id;
  if (promptContent) {
    await updateUserMemory(userId, {
      timestamp: message.createdTimestamp,
      role: "user",
      name: displayName,
      messageId: message.id,
      scope,
      content: truncateForMemory(promptContent, MEMORY_USER_MAX_CHARS),
    });
  }
  await updateUserMemory(userId, {
    timestamp: reply.timestamp,
    role: "assistant",
    messageId: reply.messageId,
    scope,
    content: truncateForMemory(reply.content, MEMORY_REPLY_MAX_CHARS),
  });
}

/**
 * Keep up with how the clone talks. Every server message of theirs the bot can see becomes a
 * recent-message candidate, tagged with its server (so it only counts there) and ID (so a message
 * already in the prompt isn't counted twice). In persona mode it also schedules a bank
 * catch-up, which adds their new replies as examples.
 * @param message - A message from the clone.
 * @param client - Logged-in client, for the catch-up.
 * @param ai - Client for the catch-up's embeddings.
 */
function learnFromClone(message: Message, client: Client, ai: AiClient): void {
  const text = resolveMentions(
    message.content.replace(new RegExp(`<@!?${client.user!.id}>`, "g"), "").trim(),
    mentionNamesOf(message),
  );
  // Server messages only: DM scopes aren't per person, so a DM to the bot could otherwise be
  // counted in someone else's DM
  if (text && message.guild) {
    void updateCloneMemory(message.author.id, {
      timestamp: message.createdTimestamp,
      messageId: message.id,
      scope: message.guild.id,
      content: text,
    });
  }
  if (getBotMode() === "persona" && message.guild) {
    followCloneMessage(message, client, ai, cloneUserId, personaExamplesFile);
  }
}

/**
 * In persona mode with measured follow-ups, decide whether a message that reached the bot is
 * answered or left on read. A left one is recorded now, as nothing will be sent; an answered
 * one only once the reply went out, by {@link settleFollowUp}. A typed @ is always answered (see
 * {@link rollFollowUp}). A failure here answers as usual.
 * @param message - A DM, or a message that pinged the bot.
 * @param client - The logged-in client.
 * @returns The decision, or undefined to answer as usual.
 */
function decideFollowUp(message: Message, client: Client): FollowUpPlan | undefined {
  try {
    refreshPersona();
    const followUps = personaFollowUps();
    if (!followUps) return undefined;
    const botId = client.user!.id;
    const kind = pingKind(
      {
        content: message.content,
        inGuild: !!message.guild,
        repliedUserId: message.mentions.repliedUser?.id ?? null,
      },
      botId,
    );
    const now = Date.now();
    const state = followUpState(message.channelId, message.author.id, now);
    const decision = rollFollowUp({
      kind,
      followUps,
      run: state.run,
      left: !!state.left,
    });
    if (decision.outcome === "left") {
      noteFollowUp(
        message.channelId,
        message.author.id,
        "left",
        message.id,
        message.createdTimestamp,
      );
      // The depth and kind only: the message text never reaches the log
      logger.info(`🙈 Left ${message.id} on read (${kind}, depth ${decision.depth})`);
    }
    const plan: FollowUpPlan = { ...decision, kind };
    return state.left ? { ...plan, leftId: state.left.messageId } : plan;
  } catch (err) {
    logger.warn(`[messageController] Follow-up roll failed for ${message.id}; answering:`, err);
    return undefined;
  }
}

/**
 * Creates and returns the `messageCreate` event handler.
 * @param ai - Client for model calls.
 * @param client - The Discord client instance.
 * @returns A function to handle `messageCreate` events.
 */
export function handleNewMessage(
  ai: AiClient,
  client: Client,
): (message: Message) => Promise<void> {
  return async (message: Message): Promise<void> => {
    const chanId = message.channel.id;
    notePeople(peopleSeenIn(message));
    if (message.author.id === cloneUserId) learnFromClone(message, client, ai);
    // Only this bot's own messages reset its interjection counter, so a busy bot beside it
    // can't keep it from ever reaching the minimum; other bots' messages don't count either
    if (message.author.id === client.user?.id) messagesSinceBot.set(chanId, 0);
    else if (!message.author.bot) {
      messagesSinceBot.set(chanId, (messagesSinceBot.get(chanId) ?? 0) + 1);
    }

    if (message.author.bot || isUntaggedBroadcast(message, client.user?.id) || !isBotReady()) {
      return;
    }

    const key = `${chanId}_${message.author.id}`;

    // DM: always handled; a persona with measured follow-ups may leave it on read
    if (!message.guild) {
      try {
        await trackReply(doReply(message, client, ai, false, decideFollowUp(message, client)));
      } catch (err) {
        logger.error("[messageController] Error in DM reply workflow:", err);
        await message.reply("⚠️ Sorry, I hit a snag generating that reply.");
      }
      return;
    }

    // Role pings count only for a direct mention: a role the bot happens to hold would
    // otherwise trigger replies. A reply to the bot with ping on still counts, because
    // discord.js puts the replied-to user in mentions.users and ignoreRepliedUser is off.
    const mentioned = message.mentions.has(client.user!.id, {
      ignoreRoles: true,
      ignoreEveryone: true,
    });

    // A real mention wins over a queued interjection, which would otherwise swallow it
    if (mentioned) {
      clearTimeout(interjectionTimers.get(key));
      interjectionTimers.delete(key);
      try {
        await trackReply(doReply(message, client, ai, false, decideFollowUp(message, client)));
      } catch (err) {
        logger.error("[messageController] Error in reply workflow:", err);
        await message.reply("⚠️ Sorry, I hit a snag generating that reply.");
      }
      return;
    }

    if (!interjectionTimers.has(key)) {
      const userCount = messagesSinceBot.get(chanId) ?? 0;
      if (
        userCount < INTERJECTION_MIN_MESSAGES ||
        !interjectionGapOpen(message.guild.id, chanId) ||
        Math.random() >= getInterjectionChance(message.guild.id)
      ) {
        return;
      }
      // Start the count and the gap again so a busy channel cannot queue several
      // interjections at once, from this user or another
      messagesSinceBot.set(chanId, 0);
      noteInterjection(chanId);
    }

    // Debounce: further messages from the same user within 2s push the interjection back
    // and make it answer their latest message instead.
    clearTimeout(interjectionTimers.get(key));
    const timer = setTimeout(async () => {
      interjectionTimers.delete(key);
      if (!isBotReady()) return;
      try {
        await trackReply(doReply(message, client, ai, true));
      } catch (err) {
        logger.error("[messageController] Error in interjection reply:", err);
      }
    }, 2000);
    interjectionTimers.set(key, timer);
  };
}

/**
 * Preloads saved conversation threads for all guilds the bot is in. A guild whose file
 * cannot be read is logged and skipped rather than failing the whole preload, which would
 * keep the bot from ever marking itself ready; that context retries on its next message.
 * @param client - The Discord client instance.
 * @returns Promise that resolves once every guild has loaded or failed.
 */
export async function run(client: Client): Promise<void> {
  const guildIds = Array.from(client.guilds.cache.keys());
  const results = await Promise.allSettled(guildIds.map((g) => ensureContextLoaded(g)));
  let failed = 0;
  results.forEach((result, i) => {
    if (result.status === "rejected") {
      failed++;
      logger.error(
        `[messageController] Failed to preload conversations for guild ${guildIds[i]}:`,
        result.reason,
      );
    }
  });
  logger.info(
    failed ? `⚠️ Preload complete with ${failed} failed guild(s)` : "✅ Preload complete",
  );
}
