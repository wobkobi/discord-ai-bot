// src/utils/discordSend.ts
// Splits a reply into payloads that fit Discord's per-message limits (2000 characters,
// 10 attachments) and sends them as a reply followed by follow-ups.

import logger from "@/utils/logger";
import { MAX_BURST_MS } from "@/utils/pacing";
import { Message } from "discord.js";

/** Discord's maximum content length for a single message. */
export const DISCORD_MESSAGE_LIMIT = 2000;

/** Discord's maximum number of attachments on a single message. */
export const DISCORD_FILE_LIMIT = 10;

/** Closing fence appended to a chunk that ends inside a code block. */
const FENCE_CLOSE = "\n```";

/** A line that opens or closes a fenced code block; group 1 is the language tag. */
const FENCE_LINE = /^\s*```(\S*)/;

/** Every run of three backticks, used to spot a line that opens and closes a fence inline. */
const FENCE_MARK = /```/g;

/**
 * Longest language tag carried over when a code block is reopened in the next chunk. A
 * longer tag (or code glued to the opening fence) is dropped, so the reopen prefix stays
 * small and cannot push a chunk past the limit.
 */
const MAX_FENCE_TAG = 20;

/** A generated file to attach, such as a rendered maths image. */
export interface OutgoingFile {
  attachment: Buffer;
  name: string;
}

/** One message's worth of content, attachments and stickers. */
export interface SendPayload {
  content?: string;
  files?: OutgoingFile[];
  /** IDs of stickers to send; Discord allows one per message. */
  stickers?: string[];
}

/**
 * Work out the fence state at the end of a piece of text.
 * @param text - Text to scan line by line.
 * @param openFence - Opening fence line (three backticks plus an optional language tag) in effect
 *   before the text, or null.
 * @returns The opening fence still in effect after the text, or null when outside a block.
 */
function fenceStateAfter(text: string, openFence: string | null): string | null {
  let fence = openFence;
  for (const line of text.split("\n")) {
    const match = FENCE_LINE.exec(line);
    if (!match) continue;
    if (fence) {
      fence = null;
      continue;
    }
    // An even count of fence marks is a whole code span on one line, which opens nothing
    if ((line.match(FENCE_MARK)?.length ?? 0) % 2 === 0) continue;
    const tag = match[1] ?? "";
    fence = tag.length <= MAX_FENCE_TAG ? `\`\`\`${tag}` : "```";
  }
  return fence;
}

/**
 * Pick where to cut so the piece stays within the budget: the last newline, else the last
 * space, else a hard cut. A hard cut never splits a UTF-16 surrogate pair.
 * @param text - Remaining text, longer than the budget.
 * @param budget - Maximum length of the piece.
 * @returns Index to cut at; the separator (if any) sits at this index.
 */
function findCut(text: string, budget: number): number {
  const window = text.slice(0, budget + 1);
  const newline = window.lastIndexOf("\n", budget);
  if (newline > 0) return newline;
  const space = window.lastIndexOf(" ", budget);
  if (space > 0) return space;
  const code = text.charCodeAt(budget - 1);
  return code >= 0xd800 && code <= 0xdbff && budget > 1 ? budget - 1 : budget;
}

/**
 * Split text into chunks of at most `max` characters. Prefers newline boundaries, then
 * spaces, then a hard cut. When a cut lands inside a fenced code block, the chunk is closed with a
 * fence and the next chunk reopens it with the same language tag, so each message renders
 * on its own. Whitespace-only chunks are dropped, so blank text yields an empty array.
 * @param text - Full reply text.
 * @param max - Maximum characters per chunk.
 * @returns Chunks in order, each at most `max` characters.
 */
export function splitMessage(text: string, max = DISCORD_MESSAGE_LIMIT): string[] {
  const chunks: string[] = [];
  let remaining = text;
  let openFence: string | null = null;

  while (remaining.trim()) {
    // Drop the reopen prefix when it would leave no room for text, so the length guarantee
    // holds even for a tiny max
    let prefix = openFence ? `${openFence}\n` : "";
    if (prefix.length + FENCE_CLOSE.length >= max) prefix = "";
    if (prefix.length + remaining.length <= max) {
      chunks.push(prefix + remaining);
      break;
    }
    // Always reserve room for a closing fence: whether one is needed is only known after
    // the cut, and a few spare characters cost nothing.
    const budget = Math.max(1, max - prefix.length - FENCE_CLOSE.length);
    const cut = findCut(remaining, budget);
    const piece = remaining.slice(0, cut);
    // Drop the separator the cut landed on so the next chunk does not start with it
    remaining = /[\n ]/.test(remaining[cut] ?? "")
      ? remaining.slice(cut + 1)
      : remaining.slice(cut);

    const fenceAfter = fenceStateAfter(piece, openFence);
    const chunk = prefix + piece + (fenceAfter ? FENCE_CLOSE : "");
    if (chunk.trim()) chunks.push(chunk);
    openFence = fenceAfter;
  }
  return chunks;
}

/** Most messages a reply's lines go out as when the person's own bursts are unknown. */
export const DEFAULT_LINE_MESSAGES = 5;

/** Bounds on the burst cap: two keeps a burst a burst, ten stops a long one reading as spam. */
const MIN_LINE_MESSAGES = 2;
const MAX_LINE_MESSAGES = 10;

/**
 * Most messages one reply's lines may go out as: the line count 9 in 10 of the person's bursts
 * stay under, rounded and kept between {@link MIN_LINE_MESSAGES} and {@link MAX_LINE_MESSAGES}.
 * @param p90Lines - Their 90th percentile of lines per multi-line reply, if measured.
 * @returns The cap; {@link DEFAULT_LINE_MESSAGES} when unknown.
 */
export function burstCap(p90Lines: number | undefined): number {
  if (p90Lines === undefined || !Number.isFinite(p90Lines) || p90Lines <= 0) {
    return DEFAULT_LINE_MESSAGES;
  }
  return Math.min(MAX_LINE_MESSAGES, Math.max(MIN_LINE_MESSAGES, Math.round(p90Lines)));
}

/** A line that is one link and nothing else; alone in a message Discord shows only its embed. */
const LINK_LINE_RE = /^https?:\/\/\S+$/;

/**
 * A reply's lines when it reads as a burst of chat lines. Code, lists, quotes, headings and
 * over-long lines belong together in one message.
 * @param text - Full reply text.
 * @returns The trimmed, non-empty lines, or null when there is one line or the reply is structured.
 */
function burstLines(text: string): string[] | null {
  if (text.includes("```")) return null;
  const lines = text
    .split("\n")
    .map((l) => l.trim())
    .filter(Boolean);
  if (lines.length < 2) return null;
  // A list item, quote or heading belongs with its neighbours
  if (lines.some((l) => /^(?:[-*>#]\s|\d+[.)]\s)/.test(l))) return null;
  return lines.every((l) => l.length <= DISCORD_MESSAGE_LIMIT) ? lines : null;
}

/**
 * Split a reply into a message per line, the way a person sends a burst: in the chat exports
 * about 3 in 10 replies are several messages and under 1 in 100 one message with a line break.
 * Past `maxLines` lines the rest ride in the last message as one long line.
 * @param text - Full reply text.
 * @param maxLines - Most messages, from {@link burstCap}.
 * @returns One string per message, or null when the reply should stay one message.
 */
export function splitLines(text: string, maxLines = DEFAULT_LINE_MESSAGES): string[] | null {
  const lines = burstLines(text);
  if (!lines) return null;
  const cap = Math.max(1, maxLines);
  if (lines.length <= cap) return lines;
  const tail = lines.slice(cap - 1).join(" ");
  if (tail.length > DISCORD_MESSAGE_LIMIT) return null;
  return [...lines.slice(0, cap - 1), tail];
}

/**
 * Join a burst's lines into one, for a reply that would otherwise go out as several messages
 * more often than the person sends them. A link on its own line stays on its own line.
 * @param text - Full reply text.
 * @returns The reply on one line, or unchanged when it is no burst (see {@link splitLines}).
 */
export function joinLines(text: string): string {
  const lines = burstLines(text);
  if (!lines) return text;
  const out: string[] = [];
  let run: string[] = [];
  for (const line of lines) {
    if (!LINK_LINE_RE.test(line)) {
      run.push(line);
      continue;
    }
    if (run.length) out.push(run.join(" "));
    run = [];
    out.push(line);
  }
  if (run.length) out.push(run.join(" "));
  return out.join("\n");
}

/**
 * Pair text chunks with batches of at most {@link DISCORD_FILE_LIMIT} files. Chunk N carries
 * file batch N; any batches left over once the text runs out go as file-only payloads.
 * A sticker rides on the last payload so it lands after the text, the way a person sends one.
 * @param text - Full reply text.
 * @param files - Files to attach.
 * @param stickerId - Sticker to send with the reply, if any.
 * @param byLine - Most messages the lines may go out as, where {@link splitLines} allows; false
 *   keeps the reply whole.
 * @returns Payloads in send order; empty when there is no text, no files and no sticker.
 */
export function planPayloads(
  text: string,
  files: OutgoingFile[],
  stickerId?: string,
  byLine: number | false = false,
): SendPayload[] {
  const chunks = (byLine !== false && splitLines(text, byLine)) || splitMessage(text);
  const batches: OutgoingFile[][] = [];
  for (let i = 0; i < files.length; i += DISCORD_FILE_LIMIT) {
    batches.push(files.slice(i, i + DISCORD_FILE_LIMIT));
  }
  const payloads: SendPayload[] = [];
  for (let i = 0; i < Math.max(chunks.length, batches.length); i++) {
    const payload: SendPayload = {};
    if (chunks[i] !== undefined) payload.content = chunks[i];
    if (batches[i] !== undefined) payload.files = batches[i];
    payloads.push(payload);
  }
  if (stickerId) {
    const last = payloads.at(-1);
    if (last) last.stickers = [stickerId];
    else payloads.push({ stickers: [stickerId] });
  }
  return payloads;
}

/** Discord's "Invalid sticker sent" error code. */
const INVALID_STICKER_CODE = 50081;

/** Discord's "Invalid form body" error code, used when a sticker ID fails validation. */
const INVALID_FORM_BODY_CODE = 50035;

/**
 * Whether a send failed because of the sticker. Only these are retried: after a timeout or
 * a 5xx the message may already be posted, and a blind retry would post it twice.
 * @param err - Error thrown by the send.
 * @returns True when Discord rejected the sticker itself.
 */
function isStickerError(err: unknown): boolean {
  const { code, rawError } = (err ?? {}) as { code?: unknown; rawError?: unknown };
  if (code === INVALID_STICKER_CODE) return true;
  return code === INVALID_FORM_BODY_CODE && JSON.stringify(rawError ?? "").includes("sticker");
}

/**
 * Send one payload, and if Discord rejected its sticker, try once more without it. A
 * sticker can be deleted or lose its boost slot between the prompt and the send, and that
 * should cost the sticker, not the reply. A sticker-only payload has nothing left to send.
 * @param send - Sender for this payload.
 * @param payload - Payload to send.
 * @returns The sent message, or null when only a sticker was dropped.
 * @throws The send error when it was not about the sticker, or the retry also failed.
 */
async function sendWithStickerFallback(
  send: (payload: SendPayload) => Promise<Message>,
  payload: SendPayload,
): Promise<Message | null> {
  if (!payload.stickers?.length) return send(payload);
  try {
    return await send(payload);
  } catch (err) {
    if (!isStickerError(err)) throw err;
    logger.warn("[discordSend] Discord rejected the sticker; sending without it:", err);
    if (!payload.content && !payload.files?.length) return null;
    return send({ ...payload, stickers: undefined });
  }
}

/**
 * Send a reply through caller-supplied senders: the first payload via `first`, the rest via `rest`.
 * Only a first-payload failure is thrown, since the user has then seen nothing. After that a failed
 * follow-up is logged and sending stops, and the messages already sent are returned so the caller
 * can record the reply and map their IDs instead of answering a half-delivered reply with an error.
 * @param text - Full reply text.
 * @param files - Files to attach.
 * @param first - Sends the first payload (a reply, or an interaction's editReply).
 * @param rest - Sends each follow-up payload.
 * @param stickerId - Sticker to send with the last message, if any.
 * @param byLine - Most messages the lines may go out as, pausing before each as if typing it;
 *   false keeps the reply whole.
 * @param typing - Shows the typing indicator; called before each by-line follow-up's pause.
 * @param gapMs - The pause before a by-line follow-up, from the person's pacing; a short fixed
 *   pause by length when absent. The pauses of one reply stop at {@link MAX_BURST_MS} in all.
 * @returns Every message sent, in order; empty when there was nothing to send, and short
 *   of the full plan when a follow-up failed.
 */
export async function sendChunked(
  text: string,
  files: OutgoingFile[],
  first: (payload: SendPayload) => Promise<Message>,
  rest: (payload: SendPayload) => Promise<Message>,
  stickerId?: string,
  byLine: number | false = false,
  typing?: () => Promise<unknown>,
  gapMs?: (line: string) => number,
): Promise<Message[]> {
  const payloads = planPayloads(text, files, stickerId, byLine);
  const sent: Message[] = [];
  let paused = 0;
  for (const [i, payload] of payloads.entries()) {
    if (i === 0) {
      const msg = await sendWithStickerFallback(first, payload);
      if (msg) sent.push(msg);
      continue;
    }
    try {
      // A typing pause for the line: the person's own pace when known, else a short one by
      // length; either way a whole burst lands within MAX_BURST_MS
      if (byLine !== false) {
        const line = payload.content ?? "";
        const wanted = gapMs ? gapMs(line) : Math.min(2500, 400 + 30 * line.length);
        const ms = Math.max(0, Math.min(wanted, MAX_BURST_MS - paused));
        paused += ms;
        await typingPause(ms, typing);
      }
      const msg = await sendWithStickerFallback(rest, payload);
      if (msg) sent.push(msg);
    } catch (err) {
      logger.error(
        `[discordSend] Follow-up ${i + 1} of ${payloads.length} failed to send; the reply was cut short:`,
        err,
      );
      break;
    }
  }
  return sent;
}

/** How often the typing indicator is shown again during a long pause; Discord's lasts ~10 s. */
const TYPING_REFRESH_MS = 8_000;

/**
 * Wait while showing the typing indicator, renewing it through a long wait. The indicator
 * clears on each sent message; a failure to show it costs nothing.
 * @param ms - How long to wait.
 * @param typing - Shows the typing indicator.
 */
export async function typingPause(ms: number, typing?: () => Promise<unknown>): Promise<void> {
  for (let left = ms; left > 0; left -= TYPING_REFRESH_MS) {
    await typing?.().catch(() => {});
    await new Promise((resolve) => setTimeout(resolve, Math.min(left, TYPING_REFRESH_MS)));
  }
}

/** The newest send per channel, so the next one waits its turn. */
const channelTurns = new Map<string, Promise<unknown>>();

/**
 * Run a send once every earlier send to the same channel has finished, so the lines of two
 * replies never interleave. A failed send does not hold up the next.
 * @param channelId - Channel the send goes to.
 * @param task - The send.
 * @returns What the send returns.
 */
export function inChannelTurn<T>(channelId: string, task: () => Promise<T>): Promise<T> {
  const prior = channelTurns.get(channelId) ?? Promise.resolve();
  const run = prior.then(task, task);
  const settled = run.catch(() => {});
  channelTurns.set(channelId, settled);
  void settled.then(() => {
    if (channelTurns.get(channelId) === settled) channelTurns.delete(channelId);
  });
  return run;
}

/**
 * Reply to a message, splitting the text and files across as many messages as Discord's
 * limits require. Only the first message is a reply (and pings the author); the rest are
 * sent to the channel. A reply to a message deleted meanwhile goes out as a plain message.
 * With `plainIfNewest`, the first goes out plain too while the message answered is still the
 * channel's newest when its turn comes, as nothing then sits between the two.
 * @param message - Message being answered.
 * @param text - Full reply text.
 * @param files - Files to attach.
 * @param stickerId - Sticker to send with the last message, if any.
 * @param byLine - Most messages the lines may go out as; false keeps the reply whole.
 * @param plainIfNewest - Send the first message plain when nothing came after the one answered.
 * @param gapMs - The pause before each by-line follow-up; see {@link sendChunked}.
 * @returns Every message sent, in order; see {@link sendChunked} for partial failures.
 */
export function replyChunked(
  message: Message,
  text: string,
  files: OutgoingFile[],
  stickerId?: string,
  byLine: number | false = false,
  plainIfNewest = false,
  gapMs?: (line: string) => number,
): Promise<Message[]> {
  const channel = message.channel;
  const reply = (payload: SendPayload): Promise<Message> =>
    message.reply({ ...payload, failIfNotExists: false });
  const plain = (payload: SendPayload): Promise<Message> =>
    channel.isSendable() ? channel.send(payload) : reply(payload);
  return inChannelTurn(channel.id, () => {
    // Read at send time, inside the turn, so a message that arrived meanwhile is seen
    const first = sendsPlain(plainIfNewest, channel.lastMessageId, message.id) ? plain : reply;
    return sendChunked(
      text,
      files,
      first,
      plain,
      stickerId,
      byLine,
      () => (channel.isSendable() ? channel.sendTyping() : Promise.resolve()),
      gapMs,
    );
  });
}

/**
 * Whether an answer goes out as a plain message rather than a Discord reply: only when wanted
 * and the message answered is still the newest in the channel, so the answer can't read as
 * aimed at whatever came after it.
 * @param wanted - Whether the roll chose a plain message.
 * @param newestId - ID of the channel's newest message, if known.
 * @param answeredId - ID of the message answered.
 * @returns True to send plain.
 */
export function sendsPlain(
  wanted: boolean,
  newestId: string | null | undefined,
  answeredId: string,
): boolean {
  return wanted && newestId === answeredId;
}
