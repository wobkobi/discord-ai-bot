// src/services/bankCatchUp.ts
// In persona mode, read what was posted in the bank's channels since it was built (or last
// caught up), turn the clone's new messages into exchanges the same way the builder does, and
// add them to the bank. It runs at boot and again a while after the clone goes quiet, so the
// bank keeps growing without a fresh export.

import type { AiClient } from "@/services/ai/client";
import {
  embeddingSpec,
  encodeVector,
  parseExampleBank,
  setExampleBank,
} from "@/services/exampleBank";
import { labelOf, notePeople, PEOPLE_FILE, sightingOf } from "@/services/peopleService";
import type { BankSource, ExampleBankFile, StoredExample } from "@/types/exampleBank";
import {
  buildExchanges,
  type DceMessage,
  exchangeText,
  newestId,
  type TimedExchange,
} from "@/utils/dceExchanges";
import { withKeyLock, writeFileAtomic } from "@/utils/fileUtils";
import logger from "@/utils/logger";
import { type Client, type Message, MessageType } from "discord.js";
import { readFile } from "fs/promises";

/** Messages per request; the API's maximum. */
const PAGE_SIZE = 100;
/**
 * Pages read per channel per boot (10,000 messages). A longer gap stops here, saves its
 * place, and carries on at the next boot.
 */
const MAX_PAGES = 100;
/** Inputs per embeddings request, as in the builder. */
const EMBED_BATCH = 256;
/**
 * Wait after the clone's last message before catching up. Long enough that a burst is over
 * and the replies to it are in, so one run (and one embeddings call) covers the whole stretch.
 */
const FOLLOW_DELAY_MS = 10 * 60_000;
/** How far back a channel new to the bank is read, so the clone's first reply there has context. */
const NEW_CHANNEL_LOOKBACK_MS = 60 * 60_000;
/** Longest wait for a catch-up, so a clone who never goes quiet for {@link FOLLOW_DELAY_MS} still gets one. */
const FOLLOW_MAX_WAIT_MS = 60 * 60_000;

/** A channel the clone posted in, with its server so only the bank's own servers are followed. */
export interface NewSource extends BankSource {
  guildId: string;
}
/** Discord's epoch, the zero point of a snowflake's timestamp. */
const DISCORD_EPOCH = 1_420_070_400_000n;

/**
 * The smallest snowflake for a moment, so reading "after" it starts at that time.
 * @param ms - Time in ms since the Unix epoch.
 * @returns The snowflake as a string.
 */
function snowflakeAt(ms: number): string {
  return ((BigInt(Math.floor(ms)) - DISCORD_EPOCH) << 22n).toString();
}

/**
 * Put a fetched message in the export's shape, so {@link buildExchanges} treats live and
 * exported messages alike. People carry their labels (see labelOf in peopleService), so cleaning
 * turns raw <@id> tags into "@label" as the export's do; a tag Discord left out of the mention
 * list is looked up in the user cache.
 * @param msg - A fetched message.
 * @returns The message as the export would have it.
 */
export function toDceMessage(msg: Message): DceMessage {
  const mentions = [...msg.mentions.users.values()].map((u) => ({
    id: u.id,
    name: labelOf(u.id, u.username),
    isBot: u.bot,
  }));
  for (const [, id] of msg.content.matchAll(/<@!?(\d+)>/g)) {
    const user = id && !mentions.some((m) => m.id === id) ? msg.client.users.cache.get(id) : null;
    if (user)
      mentions.push({ id: user.id, name: labelOf(user.id, user.username), isBot: user.bot });
  }
  let type = "Other";
  if (msg.type === MessageType.Default) type = "Default";
  else if (msg.type === MessageType.Reply) type = "Reply";
  return {
    id: msg.id,
    type,
    timestamp: msg.createdAt.toISOString(),
    content: msg.content,
    author: {
      id: msg.author.id,
      name: labelOf(msg.author.id, msg.author.username),
      nickname: msg.member?.displayName,
      isBot: msg.author.bot,
    },
    mentions,
    reference: msg.reference?.messageId ? { messageId: msg.reference.messageId } : null,
  };
}

/**
 * New exchanges worth adding: newest first, with replies already in the bank (or repeated
 * among the new ones) dropped, as the builder drops exact duplicates.
 * @param fresh - Exchanges built from the new messages.
 * @param existing - The bank's examples.
 * @returns The exchanges to embed and add.
 */
export function novelExchanges(
  fresh: readonly TimedExchange[],
  existing: readonly StoredExample[],
): TimedExchange[] {
  const seen = new Set(existing.map((ex) => ex.reply.toLowerCase()));
  return [...fresh]
    .sort((a, b) => b.at - a.at)
    .filter((ex) => {
      const key = ex.reply.toLowerCase();
      if (seen.has(key)) return false;
      seen.add(key);
      return true;
    });
}

/**
 * Every message in a channel after a given one, oldest pages first, up to {@link MAX_PAGES}.
 * @param client - Logged-in client.
 * @param source - Channel and the last message already read.
 * A fetch that fails partway keeps what was read, so the place still moves forward; one that
 * fails before anything was read (no Read Message History, say) skips the channel, so one bad
 * channel never stops the others from being caught up.
 * @returns The messages, or null when the channel can't be read (gone, or no access).
 */
async function readSince(client: Client, source: BankSource): Promise<Message[] | null> {
  const channel = await client.channels.fetch(source.channelId).catch(() => null);
  if (!channel?.isTextBased()) {
    logger.warn(`[bankCatchUp] Can't read channel ${source.channelId}; skipping it`);
    return null;
  }
  const out: Message[] = [];
  let after = source.lastMessageId;
  for (let page = 0; page < MAX_PAGES; page++) {
    // Each page comes back newest first, so the next one starts after its highest ID
    let batch;
    try {
      batch = await channel.messages.fetch({ after, limit: PAGE_SIZE, cache: false });
    } catch (err) {
      logger.warn(
        `[bankCatchUp] Reading channel ${source.channelId} failed; keeping what was read:`,
        err,
      );
      return out.length ? out : null;
    }
    if (!batch.size) break;
    out.push(...batch.values());
    after = newestId(batch.keys()) ?? after;
    if (batch.size < PAGE_SIZE) break;
  }
  return out;
}

/**
 * Embed texts with the bank's model and dimensions, so new vectors compare with the old.
 * @param ai - Client.
 * @param bank - The bank file, for its model and dimensions.
 * @param texts - Texts to embed.
 * @returns Base64 unit vectors, in input order.
 * @throws {Error} If a vector comes back at another length, which would corrupt the bank.
 */
async function embedTexts(ai: AiClient, bank: ExampleBankFile, texts: string[]): Promise<string[]> {
  const out: string[] = [];
  for (let start = 0; start < texts.length; start += EMBED_BATCH) {
    const vectors = await ai.embed({
      model: embeddingSpec(bank.embeddingModel),
      texts: texts.slice(start, start + EMBED_BATCH),
      dimensions: bank.dimensions,
    });
    if (vectors.some((v) => v.length !== bank.dimensions)) {
      throw new Error(
        `${bank.embeddingModel} returned vectors that are not ${bank.dimensions} long; rebuild the bank with scripts/build-persona.ts`,
      );
    }
    out.push(...vectors.map((v) => encodeVector(v)));
  }
  return out;
}

/**
 * Bring the example bank up to date with messages posted since it was last read, then save
 * it and swap it in for replies; new exchanges go in front and none are dropped. A bank with no `sources` and no new ones (built before they
 * were recorded) is left alone. If embedding fails nothing is saved, so the same messages are
 * read again on the next run rather than skipped. People seen in the new messages go to the
 * people list too.
 * @param client - Logged-in client.
 * @param ai - Client for the embeddings.
 * @param cloneUserId - The cloned person's user ID.
 * @param file - The bank file.
 * @param peopleFile - People list to note new faces in; {@link PEOPLE_FILE} by default.
 * @param newSources - Channels to start following, where the clone has posted since. Only those
 *   in a server the bank already follows are added, so another server's chat never enters it.
 * @returns How many exchanges were added.
 */
export function catchUpExampleBank(
  client: Client,
  ai: AiClient,
  cloneUserId: string,
  file: string,
  peopleFile = PEOPLE_FILE,
  newSources: readonly NewSource[] = [],
): Promise<number> {
  // One run at a time per bank: the boot run and a later one must not both add the same
  // messages, and each must read the sources the other saved
  return withKeyLock(`bank:${file}`, () =>
    catchUp(client, ai, cloneUserId, file, peopleFile, newSources),
  );
}

/**
 * The body of {@link catchUpExampleBank}, run under its lock.
 * @param client - Logged-in client.
 * @param ai - Client for the embeddings.
 * @param cloneUserId - The cloned person's user ID.
 * @param file - The bank file.
 * @param peopleFile - People list to note new faces in.
 * @param newSources - Channels to start following; one the bank already has, or one in a server
 *   it doesn't follow, is ignored.
 * @returns How many exchanges were added.
 */
async function catchUp(
  client: Client,
  ai: AiClient,
  cloneUserId: string,
  file: string,
  peopleFile: string,
  newSources: readonly NewSource[],
): Promise<number> {
  const raw = JSON.parse(await readFile(file, "utf-8")) as ExampleBankFile;
  const known = new Set((raw.sources ?? []).map((s) => s.channelId));
  const unfollowed = newSources.filter((s) => !known.has(s.channelId));
  const guilds = unfollowed.length ? await sourceGuilds(client, raw.sources ?? []) : new Set();
  const toRead: BankSource[] = [
    ...(raw.sources ?? []),
    ...unfollowed
      .filter((s) => guilds.has(s.guildId))
      .map(({ channelId, lastMessageId }) => ({ channelId, lastMessageId })),
  ];
  if (!toRead.length) {
    logger.info(
      "📚 Example bank has no source channels, so it can't pick up new messages; rebuild it to enable that",
    );
    return 0;
  }
  const fresh: TimedExchange[] = [];
  const sources: BankSource[] = [];
  let read = 0;
  for (const source of toRead) {
    const messages = await readSince(client, source);
    if (!messages?.length) {
      sources.push(source);
      continue;
    }
    read += messages.length;
    notePeople(
      messages.filter((m) => !m.author.bot).map((m) => sightingOf(m.author, m.member)),
      peopleFile,
    );
    fresh.push(...buildExchanges({ messages: messages.map(toDceMessage) }, cloneUserId));
    const lastMessageId = newestId(messages.map((m) => m.id)) ?? source.lastMessageId;
    sources.push({ channelId: source.channelId, lastMessageId });
  }
  if (!read) {
    logger.info("📚 Example bank is up to date");
    return 0;
  }

  const novel = novelExchanges(fresh, raw.examples);
  const vectors = await embedTexts(
    ai,
    raw,
    novel.map((ex) => exchangeText(ex, raw.name)),
  );
  const added: StoredExample[] = novel.map(({ context, reply }, i) => ({
    context,
    reply,
    vec: vectors[i]!,
  }));
  const next: ExampleBankFile = {
    ...raw,
    updatedAt: new Date().toISOString(),
    sources,
    // Nothing is dropped to make room: the bank only grows, by a few kilobytes an exchange
    examples: [...added, ...raw.examples],
  };
  // Parsed before writing, so a bad result can never replace a working bank
  const bank = parseExampleBank(next, file);
  await writeFileAtomic(file, JSON.stringify(next));
  setExampleBank(bank);
  logger.info(
    `📚 Example bank caught up: ${read} new messages, ${added.length} new exchanges by ${raw.name || "the clone"} (${bank.examples.length} in the bank)`,
  );
  return added.length;
}

/**
 * The servers a bank's channels are in.
 * @param client - Logged-in client.
 * @param sources - The bank's channels.
 * @returns Their guild IDs; a channel that can't be fetched is left out.
 */
async function sourceGuilds(client: Client, sources: readonly BankSource[]): Promise<Set<string>> {
  const guilds = new Set<string>();
  for (const { channelId } of sources) {
    const channel = await client.channels.fetch(channelId).catch(() => null);
    if (channel && "guildId" in channel && channel.guildId) guilds.add(channel.guildId);
  }
  return guilds;
}

/** Channels the clone posted in that the bank doesn't follow yet, with where to start reading. */
const pendingSources = new Map<string, NewSource>();
let followTimer: NodeJS.Timeout | undefined;
/** When the first message waiting for a catch-up was seen. */
let followSince: number | undefined;

/**
 * Note a clone's server message and schedule a catch-up {@link FOLLOW_DELAY_MS} after their latest
 * (at most {@link FOLLOW_MAX_WAIT_MS} after the first). A channel new to the bank is followed from
 * then on, read from {@link NEW_CHANNEL_LOOKBACK_MS} before the first message seen so their first
 * reply has context. The timer is unref'd; a failed run keeps its new channels for the next one.
 * @param message - The clone's message.
 * @param client - Logged-in client.
 * @param ai - Client for the embeddings.
 * @param cloneUserId - The cloned person's user ID.
 * @param file - The bank file.
 */
export function followCloneMessage(
  message: Message,
  client: Client,
  ai: AiClient,
  cloneUserId: string,
  file: string,
): void {
  if (!message.guildId) return;
  if (!pendingSources.has(message.channelId)) {
    pendingSources.set(message.channelId, {
      channelId: message.channelId,
      guildId: message.guildId,
      lastMessageId: snowflakeAt(message.createdTimestamp - NEW_CHANNEL_LOOKBACK_MS),
    });
  }
  const now = Date.now();
  followSince ??= now;
  clearTimeout(followTimer);
  followTimer = setTimeout(
    () => {
      const newSources = [...pendingSources.values()];
      pendingSources.clear();
      followSince = undefined;
      void catchUpExampleBank(client, ai, cloneUserId, file, PEOPLE_FILE, newSources).catch(
        (err: unknown) => {
          logger.warn("[bankCatchUp] Could not add new messages to the example bank:", err);
          // Kept for the next run, unless the clone has posted there again since
          for (const s of newSources) {
            if (!pendingSources.has(s.channelId)) pendingSources.set(s.channelId, s);
          }
        },
      );
    },
    Math.max(0, Math.min(FOLLOW_DELAY_MS, followSince + FOLLOW_MAX_WAIT_MS - now)),
  );
  followTimer.unref();
}
