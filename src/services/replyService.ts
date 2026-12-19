// src/services/replyService.ts
// Assembles the AI prompt from conversation history and multimodal blocks, asks the
// configured model for a completion, renders LaTeX maths to PNG buffers, and returns the
// cleaned reply text alongside any generated maths images.

import { getBotMode, modelHasVision } from "@/config/botMode";
import {
  modelTraits,
  type AiClient,
  type ChatResult,
  type PromptMessage,
} from "@/services/ai/client";
import { toApiFailure, type ApiFailure } from "@/services/ai/failure";
import { isLocalModel, PROVIDER_IDS, providerLabel } from "@/services/ai/providers";
import {
  createSwearMask,
  maskMessages,
  SWEAR_TOKEN_NOTE,
  unmaskText,
} from "@/services/ai/slur/slurTokens";
import {
  cloneDisplayName,
  cloneNameUses,
  cloneUserId,
  formatExampleBlock,
  getDynamicSystemPrompt,
  getFineTuneFallbackMode,
  getSystemPrompt,
  personaExamplesFile,
  personaMediaRates,
  personaTopicNotes,
  personaTopicTest,
  recentCloneMessages,
  refreshPersona,
  serverMediaLabels,
} from "@/services/characterService";
import { pickExamples, requireExampleBank } from "@/services/exampleBank";
import { gifLibraryFor, librarySource } from "@/services/gifLibrary";
import { emoteRoster, reactionPrompt, stickerRoster } from "@/services/mediaPrompts";
import {
  closeTruncatedReply,
  flattenForMemory,
  renderMemory,
  replaceGifUrls,
  sanitiseInput,
  stripTag,
  userLabel,
  withoutBotExchange,
  type HistoryMessage,
} from "@/services/promptFormat";
import { reAskFor } from "@/services/replyRoll";
import { ensureCloneMemoryLoaded } from "@/store/cloneMemory";
import { userMemory } from "@/store/userMemory";
import { Block } from "@/types/block";
import { ChatMessage } from "@/types/chat";
import {
  applyDiscordMarkdownFormatting,
  hasSendable,
  resolveReactTag,
} from "@/utils/discordHelpers";
import { getOptional, getRequired } from "@/utils/env";
import { loadUserMemory } from "@/utils/fileUtils";
import {
  GIF_LOOKUP_BUDGET_MS,
  hasUnresolvedGif,
  resolveGifLinks,
  resolveGifPlaceholders,
  stripGifReferences,
} from "@/utils/gifResolver";
import { renderMathToPng } from "@/utils/latexRenderer";
import logger from "@/utils/logger";
import { previewTexts } from "@/utils/urlExtractor/extractLinkPreviews";

const MAX_MEMORY_ENTRIES = parseInt(getOptional("MAX_MEMORY_ENTRIES") || "50", 10);

/**
 * Total completions allowed per reply. A reply that references a GIF which cannot be
 * verified is re-rolled rather than shipped with a dead link; on the final attempt the
 * unresolved reference is stripped instead so the user still gets an answer.
 */
const MAX_GIF_ATTEMPTS = 3;

/**
 * Added to the request when a reply to someone who spoke to the bot came out as nothing that
 * could be sent. It names no reaction tag, as those replies are never offered one.
 */
const WORDS_ONLY_NOTE =
  "Your last attempt had nothing that could be sent. Answer in words this time: no [GIF: ...] or [STICKER: ...], and no reaction.";

/**
 * Added to the request when a reply repeats a run of words from one of the bot's recent
 * messages in the channel.
 * @param run - The repeated words.
 * @returns The note.
 */
function repeatNote(run: string): string {
  return `You already said "${run}" in this chat. Say something else this time, not those words again.`;
}

/**
 * Added to the request when a reply only says back a line from the chat.
 * @param line - The line.
 * @returns The note.
 */
function echoNote(line: string): string {
  return `Someone in this chat just said "${line.replace(/\s*\n\s*/g, " ").trim()}". Don't say it back: answer in words of your own.`;
}

/**
 * Added to the request when a reply reuses one of the example replies shown. The second answer
 * isn't checked again, so the bot's last message is ruled out here too.
 * @param line - The real line it reused.
 * @param last - The bot's last message in the channel, if any.
 * @returns The note.
 */
export function copyNote(line: string, last?: string): string {
  const quoted = (text: string): string => `"${text.replace(/\s*\n\s*/g, " ").trim()}"`;
  const said = last?.trim()
    ? ` Your last message was ${quoted(last)}, so not that again either.`
    : "";
  return `${quoted(line)} is one of their real lines. Say it another way this time.${said}`;
}

/** One entry of the request's messages array, text-only or multimodal. */
type RequestMessage = PromptMessage;

/**
 * Add a note about swear tokens to the first system message, so the model knows how to use them.
 * @param messages - Masked request messages.
 * @returns The messages with the note added.
 */
function withSwearNote(messages: RequestMessage[]): RequestMessage[] {
  const [first, ...rest] = messages;
  if (first?.role !== "system" || typeof first.content !== "string") return messages;
  return [{ ...first, content: `${first.content}\n\n${SWEAR_TOKEN_NOTE}` }, ...rest];
}

/**
 * The log line for one completion's token counts. Cache counts show whether the fixed prefix
 * is being reused: a write on the first reply after a restart or a quiet spell, reads after.
 * @param usage - Token counts from the completion.
 * @returns The line, with the cache counts in brackets when the provider reported any.
 */
export function tokenLogLine(usage: ChatResult["usage"]): string {
  const { cacheRead, cacheWrite } = usage;
  const cached =
    cacheRead || cacheWrite ? ` (${cacheRead ?? 0} cached, ${cacheWrite ?? 0} cache write)` : "";
  return `📝 Prompt tokens: ${usage.input ?? "?"}${cached}, completion tokens: ${usage.output ?? "?"}`;
}

/** Thread turns kept when a too-long request is retried, besides the current one. */
const RECOVERY_KEEP_TURNS = 4;

/** Stands in for each image or file dropped from a retried request. */
const DROPPED_MEDIA_NOTE = "[attachment that could not be loaded]";

/**
 * Copy a request with every image and file part replaced by a text note, for retrying after
 * the provider rejected an attachment or the body was too large.
 * @param messages - The request messages.
 * @returns The copy, or null when there was no image or file to drop.
 */
function withoutMedia(messages: readonly RequestMessage[]): RequestMessage[] | null {
  let dropped = false;
  const out = messages.map((message) => {
    if (!Array.isArray(message.content)) return message;
    const content = message.content.map((block): Block => {
      if (block.type === "text") return block;
      dropped = true;
      return { type: "text", text: DROPPED_MEDIA_NOTE };
    });
    return { ...message, content };
  });
  return dropped ? out : null;
}

/**
 * Cut a request down to everything before the history (system messages and the persona
 * voice block of examples), the last few thread turns and the current
 * turn, dropping memory, nicknames and channel history, for retrying after the context was
 * too long.
 * @param messages - The request messages, laid out system > voice block > history >
 *   thread turns > current.
 * @param historyStart - Index of the first memory or channel history message.
 * @param turnsStart - Index of the first thread turn.
 * @returns The shortened copy.
 */
function shortenRequest(
  messages: readonly RequestMessage[],
  historyStart: number,
  turnsStart: number,
): RequestMessage[] {
  const current = messages.at(-1);
  const turns = messages.slice(turnsStart, -1).slice(-RECOVERY_KEEP_TURNS);
  return [...messages.slice(0, historyStart), ...turns, ...(current ? [current] : [])];
}

/**
 * Cap on emote names listed in the prompt. A boosted guild may hold several hundred; the whole
 * roster ships on every request, so the tail is dropped rather than paid for each time.
 */
const MAX_EMOTE_ROSTER = 200;

/** Cap on sticker names listed in the prompt. A level 3 guild holds 60, so this only guards. */
const MAX_STICKER_ROSTER = 60;

/** Error codes providers use when the account cannot pay for the request. */
const BILLING_ERROR_CODES = new Set([
  "insufficient_quota",
  "billing_hard_limit_reached",
  "billing_not_active",
  "account_deactivated",
  "payment_required",
]);

/** Node/undici socket codes seen when the request never reaches the provider. */
const NETWORK_ERROR_CODES = new Set([
  "ECONNRESET",
  "ECONNREFUSED",
  "ETIMEDOUT",
  "ENOTFOUND",
  "EAI_AGAIN",
  "UND_ERR_CONNECT_TIMEOUT",
  "UND_ERR_SOCKET",
]);

/** Thrown when a completion comes back with no content; matched again when classifying. */
const EMPTY_RESPONSE = "Empty AI response";

/** Shown when the failure matches none of the recognised cases. */
const GENERIC_FAILURE_TEXT = "⚠️ Sorry, I couldn't complete that request right now.";

/**
 * Failures worth explaining to the user, tested in order - the first match wins. The tests
 * cover OpenAI-style codes, Anthropic error types, Gemini status names and the AI SDK's own
 * error names. `text` takes the provider's name, so a Claude bot says it is out of
 * Anthropic credit, and whether the model runs on the user's own server.
 */
export const KNOWN_FAILURES: ReadonlyArray<{
  reason: string;
  test: (failure: ApiFailure) => boolean;
  text: (provider: string, local?: boolean) => string;
}> = [
  {
    reason: "empty completion",
    test: (f) => f.message === EMPTY_RESPONSE,
    text: (p) => `⚠️ ${p} kept coming back empty on that one.`,
  },
  // Billing sits above rate limiting: a spent balance and an ordinary throttle both arrive as
  // 429 and are told apart only by the code or the wording
  {
    reason: "out of credit",
    test: (f) =>
      f.status === 402 ||
      BILLING_ERROR_CODES.has(f.code) ||
      BILLING_ERROR_CODES.has(f.type) ||
      /insufficient[_ ]quota|exceeded your current quota|credit balance|billing/i.test(f.message),
    text: (p) =>
      `⚠️ I'm out of ${p} credit - fill my belly with more money then i might reply again.`,
  },
  {
    reason: "rejected API key",
    test: (f) =>
      f.status === 401 ||
      f.code === "invalid_api_key" ||
      f.type === "authentication_error" ||
      f.type === "AI_LoadAPIKeyError" ||
      /api key not valid|invalid api key|incorrect api key/i.test(f.message),
    text: (p) => `⚠️ My ${p} key got rejected - it needs replacing before I can reply.`,
  },
  {
    reason: "model or region not permitted",
    test: (f) =>
      f.status === 403 ||
      f.status === 404 ||
      f.code === "model_not_found" ||
      f.code === "unsupported_country_region_territory" ||
      f.code === "PERMISSION_DENIED" ||
      f.code === "NOT_FOUND" ||
      f.type === "not_found_error" ||
      f.type === "permission_error" ||
      f.type === "AI_NoSuchModelError",
    // A local server has no account: a 404 there means the model was never pulled
    text: (p, local) =>
      local
        ? `⚠️ That model isn't on my ${p} - it may need pulling first.`
        : `⚠️ My ${p} account isn't allowed to use that model.`,
  },
  {
    reason: "context too long",
    test: (f) =>
      f.code === "context_length_exceeded" ||
      f.code === "string_above_max_length" ||
      /maximum context length|context window|prompt is too long|exceeds the maximum number of tokens|exceeds the available context size/i.test(
        f.message,
      ),
    text: () =>
      "⚠️ This thread got too long for me to process - start a fresh one and I'll be fine.",
  },
  {
    // 413 is the HTTP body limit, usually hit by several large inlined images. OpenAI also
    // words a request over the tokens-per-minute limit as "Request too large" on a 429;
    // retrying that cannot succeed either, so it is claimed here before rate limiting.
    reason: "request too large",
    test: (f) =>
      f.status === 413 ||
      f.type === "request_too_large" ||
      /request (?:entity )?too large/i.test(f.message),
    text: () =>
      "⚠️ That was too much for me to take in at once - try fewer or smaller attachments, or start a fresh thread.",
  },
  {
    reason: "content policy",
    test: (f) =>
      f.code === "content_policy_violation" ||
      f.code === "content_filter" ||
      /content[_ ]policy|safety system/i.test(f.message),
    text: (p) => `⚠️ ${p} blocked that one on content policy - try wording it differently.`,
  },
  {
    // A model without vision or PDF input is refused by the SDK before any request is made,
    // and an image the SDK must fetch itself (for providers that take no URLs) can fail to
    // download
    reason: "unreadable attachment",
    test: (f) =>
      f.code === "invalid_image_url" ||
      f.code === "image_parse_error" ||
      f.code === "invalid_base64_image" ||
      f.type === "AI_UnsupportedFunctionalityError" ||
      f.type === "AI_DownloadError" ||
      /invalid image|unsupported image|could not process image|does not support (?:image|file|pdf)|unsupported (?:mime|media|file) type/i.test(
        f.message,
      ),
    text: () => "⚠️ I couldn't read one of those attachments - try re-uploading it.",
  },
  {
    reason: "rate limited",
    test: (f) =>
      f.status === 429 ||
      f.code === "rate_limit_exceeded" ||
      f.code === "RESOURCE_EXHAUSTED" ||
      f.type === "rate_limit_error",
    text: (p) => `⚠️ ${p} is rate limiting me - give it a moment and ask again.`,
  },
  // Network faults are known by a missing status rather than a code, so they sit below
  // everything that carries a real HTTP status
  {
    reason: "network fault",
    test: (f) =>
      NETWORK_ERROR_CODES.has(f.code) ||
      (f.status === 0 &&
        /connection error|cannot connect|timed out|timeout|fetch failed|socket/i.test(f.message)),
    text: (p) => `⚠️ I couldn't reach ${p} - the connection dropped. Try again in a bit.`,
  },
  {
    reason: "provider server error",
    test: (f) =>
      f.status >= 500 ||
      f.code === "server_error" ||
      f.code === "UNAVAILABLE" ||
      f.type === "overloaded_error" ||
      f.type === "api_error" ||
      /overloaded/i.test(f.message),
    text: (p) => `⚠️ ${p} is having problems on their end - try again shortly.`,
  },
];

/**
 * Matches LaTeX in a reply: fenced blocks tagged `latex` or `tex`, `\[...\]`, `\(...\)` and
 * `$$...$$` (capture groups 1-4, in that order). Untagged fences are excluded on purpose: the
 * markdown guide has the model write code in fences, and treating them as maths would strip code.
 * The regex is global, so use it only with `.replace` and `.matchAll`; `.test` and `.exec` carry
 * `lastIndex` state.
 */
export const FORMULA_RE =
  /```(?:latex|tex)\s+([\s\S]+?)\s*```|\\\[(.+?)\\\]|\\\((.+?)\\\)|\$\$([\s\S]+?)\$\$/gs;

/**
 * Matches a fenced code block. An unclosed fence runs to the end of the text, which is how
 * Discord renders a reply cut off by the token limit.
 */
const FENCE_RE = /```[\s\S]*?(?:```|$)/g;

/** A fence explicitly tagged as maths, which {@link FORMULA_RE} renders like any formula. */
const MATH_FENCE_RE = /^```(?:latex|tex)\s/i;

/**
 * Pull LaTeX out of a reply for rendering and tidy the remaining prose, leaving code alone.
 *
 * Fenced code is copied through untouched: a shell answer can use `$$` (the PID) twice, and
 * {@link FORMULA_RE} would otherwise read the code between them as maths and delete it.
 * Blank lines are collapsed only in prose, since inside code they can be meaningful. A
 * fence tagged latex or tex stays in the prose so it is still treated as a formula.
 * @param reply - Raw completion text.
 * @returns The formulas found (in order) and the reply with them removed.
 */
function extractFormulas(reply: string): { text: string; formulas: string[] } {
  const formulas: string[] = [];
  const processProse = (prose: string): string => {
    for (const match of prose.matchAll(FORMULA_RE)) {
      formulas.push((match[1] || match[2] || match[3] || match[4] || "").trim());
    }
    return prose.replace(FORMULA_RE, "").replace(/(\r?\n){2,}/g, "\n");
  };

  let text = "";
  let proseStart = 0;
  for (const fence of reply.matchAll(FENCE_RE)) {
    if (MATH_FENCE_RE.test(fence[0])) continue;
    text += processProse(reply.slice(proseStart, fence.index)) + fence[0];
    proseStart = fence.index + fence[0].length;
  }
  text += processProse(reply.slice(proseStart));
  return { text: text.trim(), formulas };
}

/** Model used for persona and plain replies, and as the fallback, when AI_MODEL is unset. */
export const DEFAULT_MODEL = "openai:gpt-6-luna";

/**
 * The model replies come from: AI_MODEL, or in fine-tune mode FINE_TUNED_MODEL_NAME. A name
 * with a provider prefix (`custom:alice-persona` on a self-hosted server) is used as given; a
 * bare name is an OpenAI ft: id.
 * @returns The model string, and the base model the fine-tune falls back to.
 */
export function replyModels(): { model: string; baseModel: string } {
  const baseModel = getOptional("AI_MODEL", DEFAULT_MODEL);
  if (getBotMode() !== "finetune") return { model: baseModel, baseModel };
  const fineTune = getRequired("FINE_TUNED_MODEL_NAME").trim();
  // An ft: id holds colons of its own, so only a known provider counts as a prefix
  const prefixed = PROVIDER_IDS.some((id) => fineTune.toLowerCase().startsWith(`${id}:`));
  return { model: prefixed ? fineTune : `openai:${fineTune}`, baseModel };
}

/**
 * Per-try timeout for a self-hosted fine-tune. The NAS loads the model on demand (about 9 s
 * cold) and an 8B model answers a fine-tune prompt in a few seconds more, so anything past
 * this means the server is down or stuck and the base model should answer instead.
 */
const LOCAL_FINE_TUNE_TIMEOUT_MS = 45 * 1000;

/**
 * Join a text-only content array into one string, parts separated by newlines. A self-hosted
 * fine-tune was trained on exactly that form (build-training-set.ts flattens the same way), so
 * sending parts would change the tokens it sees. Content holding an image is left as parts.
 * @param messages - Request messages.
 * @returns The messages with text-only arrays flattened.
 */
function flattenTextContent(messages: readonly RequestMessage[]): RequestMessage[] {
  return messages.map((m): RequestMessage => {
    if (typeof m.content === "string" || !m.content.every((p) => p.type === "text")) return m;
    return { ...m, content: m.content.map((p) => (p.type === "text" ? p.text : "")).join("\n") };
  });
}

/**
 * Completion cap for ordinary chat models. The prompt asks for under 1800 characters, which
 * is roughly 450-600 tokens; the headroom lets a long code answer finish its block.
 */
const MAX_COMPLETION_TOKENS = 800;

/**
 * Completion cap for models that may reason. Their hidden reasoning counts against the cap,
 * and at a chat-sized cap it can use the whole budget and return empty content.
 */
const REASONING_MAX_COMPLETION_TOKENS = 4096;

/** Per-call inputs for {@link generateReply} beyond the thread itself. */
export interface ReplyOptions {
  /** The bot's own display name, used in the static system message. */
  botName: string;
  /** Memory scope of this reply: the guild ID, "dm", or "ask" for the slash command. */
  scope: string;
  /** Recent channel lines, oldest first, already formatted; used on fresh threads only. */
  channelHistory?: string;
  /** The messages behind {@link ReplyOptions.channelHistory}, oldest first. */
  historyMessages?: HistoryMessage[];
  /**
   * The channel history line the message replies to, or null when it replies to nothing and so
   * starts a new exchange. Left out when unknown, such as a reply to a message older than the
   * history, so the prompt never claims either.
   */
  historyReplyTo?: string | null;
  /** Pre-extracted multimodal blocks (text, images, files) for the current message. */
  blocks?: Block[];
  /** Remaining URLs to include as text blocks. */
  genericUrls?: string[];
  /** The message being replied to, when someone other than the bot wrote it. */
  repliedTo?: RepliedTo;
  /** Names of the custom emotes on the originating guild, sorted. */
  emoteNames?: string[];
  /** Names of the originating guild's own stickers, sorted; empty where none can be sent. */
  stickerNames?: string[];
  /** True when the bot chimes in unprompted rather than answering a mention or reply. */
  interject?: boolean;
  /** Nicknames and real names of people in the conversation, where they add to the username. */
  nicknames?: Nickname[];
  /**
   * Persona mode: the bot's last sent messages in this channel, newest last. A reply sharing a
   * run of words with one is asked for once more.
   */
  recentOwn?: readonly string[];
  /** Persona mode: URLs of the GIFs the bot sent lately in this channel, never picked again. */
  recentGifs?: readonly string[];
}

/** A message of someone else's that the current one replies to. */
export interface RepliedTo {
  id: string;
  /** User ID of whoever posted it; the relaying bot's for a relayed message. */
  authorId?: string;
  /** Username of whoever posted it. */
  speaker: string;
  /** Its text, mentions resolved; empty when it is only a picture. */
  text: string;
  /** Its pictures, files and link previews. */
  blocks: Block[];
}

/** What a person goes by besides the username they are labelled with. */
export interface Nickname {
  username: string;
  /** Server nickname, when it differs from the username. */
  nickname?: string;
  /** What friends call them, from the people list. */
  called?: string[];
  /** Hand-written note on who they are to the group, from the people list. */
  about?: string;
}

/** Cap on people listed, so a busy channel can't crowd the prompt. */
const MAX_NICKNAMES = 30;

/**
 * Quote the names list for the model. Chat lines label people by username, which stays put
 * when a nickname changes; this maps each to the name the server shows and what friends call
 * them, so the model knows who is who and names people the way the chat does. Nicknames are
 * written by members, so the block is user content and the closing tag is stripped.
 * With `usesOf` (persona mode) each line also says which forms the clone really writes, since
 * offered every name the bot picks ones the person never uses; the full list stays so names
 * others say are still recognised. A hand-written `about` note follows the names. How to use
 * the names is a rule in the system prompt, as instructions inside a quoted block are ignored.
 * @param nicknames - Each person's username and other names.
 * @param usesOf - Counts the clone's real replies using each form, most used first.
 * @returns The block, or null when there is nothing to list.
 */
export function formatNicknames(
  nicknames: readonly Nickname[],
  usesOf?: (forms: string[]) => Array<{ form: string; uses: number }> | null,
): string | null {
  const clean = (name: string): string => stripTag(name, "nicknames");
  const lines = nicknames
    .map((n) => {
      const parts: string[] = [];
      if (n.nickname && n.nickname !== n.username) parts.push(`is shown as "${clean(n.nickname)}"`);
      if (n.called?.length) parts.push(`is called ${n.called.map(clean).join(" or ")}`);
      const own = usesOf && ownNameForms(n, usesOf);
      const about = n.about ? clean(n.about) : "";
      if (!parts.length && !own && !about) return "";
      const names = `- ${userLabel(n.username)}${parts.length ? ` ${parts.join(" and ")}` : ""}`;
      return [names, own, about].filter(Boolean).join("; ");
    })
    .filter(Boolean)
    .slice(0, MAX_NICKNAMES);
  if (!lines.length) return null;
  return (
    "<nicknames>\nWhat the server shows for people here (nicknames can be set by the person or by friends and change often) and what friends call them.\n" +
    lines.join("\n") +
    "\n</nicknames>"
  );
}

/**
 * The clone's own way of naming one person, from their real replies: forms in at least 5% of
 * the uses, most used first, then the listed names they (almost) never write. Too few uses
 * to judge, and the line is left out.
 * @param n - The person.
 * @param usesOf - Counts the clone's real replies using each form.
 * @returns Text such as "if you name them at all: \@tom_w, else Thomas; never Tommy", or null.
 */
function ownNameForms(
  n: Nickname,
  usesOf: (forms: string[]) => Array<{ form: string; uses: number }> | null,
): string | null {
  const names = [
    ...(n.called ?? []),
    ...(n.nickname && n.nickname !== n.username ? [n.nickname] : []),
  ];
  const counts = usesOf([`@${n.username}`, ...names]);
  const total = counts?.reduce((sum, c) => sum + c.uses, 0) ?? 0;
  if (!counts || total < 5) return null;
  const used = counts.filter((c) => c.uses / total >= 0.05).map((c) => c.form);
  const never = names.filter((name) => !used.includes(name));
  const clean = (name: string): string => stripTag(name, "nicknames");
  if (!used.length) return null;
  // Says which form, never how often: a rate here reads as a push to name people
  const forms = `if you name them at all: ${used.map(clean).join(", else ")}`;
  return never.length ? `${forms}; never ${never.map(clean).join(" or ")}` : forms;
}

/**
 * Speaker label for a thread turn. Threads saved before display names were stored fall back
 * to the API-safe username.
 * @param turn - Thread message.
 * @returns The name shown before the turn's text.
 */
function speakerOf(turn: ChatMessage): string {
  return userLabel(turn.displayName ?? turn.name);
}

/** Result of {@link generateReply}. */
export interface GeneratedReply {
  /** Text to send: the reply, or a user-facing error message when `failed` is set. */
  text: string;
  /** Rendered maths images to attach. */
  mathBuffers: Buffer[];
  /**
   * True when the completion failed and `text` is an error message. Callers still send it
   * but must not record it as the assistant's turn in the thread or in memory.
   */
  failed: boolean;
  /** The run of words repeated from a recent message that made the reply be asked for again. */
  repeated?: string;
  /** The shown example reply the reply reused, which made it be asked for again. */
  copied?: string;
  /**
   * Why a reply to someone who spoke to the bot has nothing to send, even after the words-only
   * retry; `text` is empty and nothing should go out. Already logged.
   */
  unsendable?: string;
}

/** The prior turns of a reply chain, as {@link buildReplyChain} returns them. */
export interface ReplyChain {
  /** Turns before the current message, oldest first, ready for the prompt. */
  turns: Array<{ role: "user" | "assistant"; content: string }>;
  /** IDs of every message in the chain, the current one included. */
  ids: string[];
}

/**
 * Walk the reply chain back from the current message, so user/assistant alternation matches
 * Discord's. The bot's own turns hold the sent text, with live emote tags and verified GIF
 * URLs; both are reduced to what the model is asked to write, so it never copies a CDN link.
 * A thread can branch (two replies to one message), so this is a subset of the thread.
 * @param convoHistory - Map of message IDs to ChatMessage for the current thread.
 * @param currentId - Discord message ID of the latest user message.
 * @returns The prior turns and the IDs of every message on the chain.
 */
export function buildReplyChain(
  convoHistory: Map<string, ChatMessage>,
  currentId: string,
): ReplyChain {
  const turns: ReplyChain["turns"] = [];
  const ids = convoHistory.has(currentId) ? [currentId] : [];
  // The visited set stops a corrupted file whose replyToIds form a loop from hanging here
  const visited = new Set(ids);
  let cursor = convoHistory.get(currentId)?.replyToId;
  while (cursor && !visited.has(cursor)) {
    const turn = convoHistory.get(cursor);
    if (!turn) break;
    visited.add(cursor);
    ids.push(cursor);
    const cleaned = sanitiseInput(applyDiscordMarkdownFormatting(turn.content));
    turns.unshift(
      turn.role === "user"
        ? {
            role: "user",
            content: `${speakerOf(turn)}: ${cleaned || (turn.attachmentUrls?.length ? "[attachment]" : "")}`,
          }
        : { role: "assistant", content: replaceGifUrls(cleaned) },
    );
    cursor = turn.replyToId;
  }
  return { turns, ids };
}

/** Other people's messages read for a topic note, besides the current one. */
const TOPIC_NOTE_TURNS = 3;

/** Prior turns included in the example query, besides the current message. */
const EXAMPLE_QUERY_TURNS = 3;

/** Longest example query; the newest text is kept when it runs over. */
const EXAMPLE_QUERY_MAX_CHARS = 1500;

/**
 * Text to embed when picking persona examples: the last few turns and the current message,
 * one "Name: text" line each, the same shape as the stored exchanges so similar
 * conversations land near each other. The bot's own turns carry the clone's name, as the
 * clone's replies do in the bank.
 * @param turns - Prior turns on the reply chain, oldest first.
 * @param currentLine - The current message as "Name: text".
 * @param cloneName - Label for the bot's own turns.
 * @param history - Channel history, oldest first. On a new thread there are no turns, so the
 *   last few history lines stand in for them; otherwise retrieval would see one line.
 * @returns The query text, at most {@link EXAMPLE_QUERY_MAX_CHARS} characters.
 */
export function exampleQuery(
  turns: ReplyChain["turns"],
  currentLine: string,
  cloneName: string,
  history: ReadonlyArray<Pick<HistoryMessage, "speaker" | "content">> = [],
): string {
  const lead = turns.length
    ? turns.map((t) => (t.role === "assistant" ? `${cloneName}: ${t.content}` : t.content))
    : history.map((m) => `${m.speaker === "You" ? cloneName : m.speaker}: ${m.content}`);
  const lines = lead.slice(-EXAMPLE_QUERY_TURNS).map(flattenForMemory).filter(Boolean);
  lines.push(flattenForMemory(currentLine));
  return lines.join("\n").slice(-EXAMPLE_QUERY_MAX_CHARS);
}

/**
 * Generate an AI reply given the conversation context and extracted inputs. Message order: static
 * system message (the cached prefix), per-guild emote roster, dynamic system message (time,
 * interjection), in persona mode the examples, then memory (plain mode only) and channel
 * history as quoted user messages, then the thread. Prompts are rebuilt for {@link getFineTuneFallbackMode}
 * when a missing or unreachable fine-tune forces the base model.
 * @param convoHistory - Map of message IDs to ChatMessage for the current thread.
 * @param currentId - Discord message ID of the latest user message.
 * @param ai - Client for the completion and the persona example query.
 * @param userId - Discord user ID, used for memory selection and as the OpenAI user tag.
 * @param options - Bot name, memory scope, channel history, inputs, emotes and interjection flag.
 * @returns Promise resolving to the reply text, any maths images, and whether the completion
 *   failed.
 */
export async function generateReply(
  convoHistory: Map<string, ChatMessage>,
  currentId: string,
  ai: AiClient,
  userId: string,
  options: ReplyOptions,
): Promise<GeneratedReply> {
  const { blocks = [], genericUrls = [], emoteNames = [], stickerNames = [] } = options;
  let { channelHistory } = options;
  // History only reaches the prompt on a fresh thread, so only then does it count as shown
  let history = convoHistory.size <= 1 ? (options.historyMessages ?? []) : [];
  if (!userMemory.has(userId)) {
    try {
      const loaded = await loadUserMemory(userId);
      // Another message from the same user may have filled the cache during the await;
      // its entry is at least as new as this disk read, so it wins
      if (!userMemory.has(userId)) userMemory.set(userId, loaded);
    } catch (err) {
      // Unreadable memory (anything but a missing file) costs this reply its memory only
      logger.error(`[replyService] Failed to load memory for userId=${userId}:`, err);
    }
  }

  // An edited persona file applies from this reply on
  refreshPersona();
  const mode = getBotMode();
  const { model: modelName, baseModel } = replyModels();
  const noVision = !modelHasVision();

  // The clone's recent messages come from their memory, which is cached only once they speak.
  // Fine-tune mode loads it too, for a fallback to persona mode.
  if (cloneUserId && mode !== "plain") await ensureCloneMemoryLoaded(cloneUserId);

  const currentTurn = convoHistory.get(currentId);

  // The real person starting a new exchange sees the channel minus the bot's last exchange.
  // With it shown, the bot carried that exchange on at them ("get in queue" back at a bare
  // "FUCK YOU"); dropping its lines and its partner's took the audit from 17 to 19 of 20.
  if (
    mode === "persona" &&
    cloneUserId &&
    currentTurn?.userId === cloneUserId &&
    options.historyReplyTo === null &&
    history.length
  ) {
    history = withoutBotExchange(history, cloneUserId);
    channelHistory = history.map((m) => m.line).join("\n") || undefined;
  }
  const userName = currentTurn ? speakerOf(currentTurn) : "the user";

  const messages: RequestMessage[] = [];

  // Static first: identical on every call, so providers can prompt-cache it as the prefix
  // Loaded first: the static message measures the bank for its length line
  if (mode === "persona") requireExampleBank(personaExamplesFile);
  messages.push({ role: "system", content: getSystemPrompt(options.botName, mode) });

  // Measured rates apply in persona mode only; labels say what an emote or sticker shows, left
  // out for a fine-tune, whose training rosters listed bare names
  const mediaRates = personaMediaRates();
  const labels = mode === "finetune" ? null : serverMediaLabels();

  // Persona mode posts GIFs the person really sent before searching Giphy
  const gifLibrary = mode === "persona" ? gifLibraryFor(personaExamplesFile) : null;
  const gifSource = gifLibrary
    ? librarySource(gifLibrary, ai, new Set(options.recentGifs ?? []))
    : undefined;

  const chain = buildReplyChain(convoHistory, currentId);
  // Current turn text, for the example query and the turn itself
  const currentText = currentTurn
    ? sanitiseInput(applyDiscordMarkdownFormatting(currentTurn.content))
    : "";

  const fresh = convoHistory.size <= 1;

  // A fine-tune's training records hold people joining in unprompted but never an interjection
  // prompt, so its interjections go out as plain requests; the controller does its reactions
  const interject = options.interject === true && mode !== "finetune";

  // A reply to someone who spoke to the bot loses any reaction tag in every mode, so a bare tag
  // leaves nothing sendable and goes to the words-only retry
  const held = (text: string): string => (interject ? text : resolveReactTag(text, null).text);

  // Only an interjection may react: someone who spoke to the bot always gets words, so naming
  // the tag there would only teach it. Fixed per bot and guild, so it extends the cacheable
  // prefix; resolveReactTag acts on the tag.
  if (interject) {
    messages.push({
      role: "system",
      content: reactionPrompt(mediaRates, emoteNames, labels),
    });
  }

  // Listed by name only: the model never sees IDs, so it cannot copy a stale one, and
  // replaceEmojiShortcodes resolves the shortcode against the live cache on the way out.
  // The roster differs per guild, so it sits after the static message to keep that cacheable.
  if (emoteNames.length) {
    // Their usual emotes go first, so a big server's cap never cuts the ones they actually use
    const usual = new Set(
      mediaRates?.emotes.map((e) => e.name.replace(/^:|:$/g, "").toLowerCase()),
    );
    const ordered = [
      ...emoteNames.filter((n) => usual.has(n.toLowerCase())),
      ...emoteNames.filter((n) => !usual.has(n.toLowerCase())),
    ];
    messages.push({
      role: "system",
      content: emoteRoster(ordered.slice(0, MAX_EMOTE_ROSTER), mediaRates, labels),
    });
  }

  // Same reasoning as the emotes: names only, resolved by resolveStickerTag on the way out
  if (stickerNames.length) {
    messages.push({
      role: "system",
      content: stickerRoster(stickerNames.slice(0, MAX_STICKER_ROSTER), mediaRates, labels),
    });
  }

  // Everything so far is the same for every reply in this server, so the request caches up to here
  const fixedSystemCount = messages.length;

  // What other people just said, for the persona's topic notes. Channel history counts only on a
  // fresh thread that isn't a new exchange, or someone else's subject would come along with it
  const { repliedTo } = options;
  const said = [
    ...(fresh && options.historyReplyTo !== null ? history : [])
      .filter((m) => m.speaker !== "You")
      .slice(-TOPIC_NOTE_TURNS)
      .map((m) => m.content),
    ...(repliedTo ? [repliedTo.text, ...previewTexts(repliedTo.blocks)] : []),
    ...previewTexts(blocks),
    ...chain.ids
      .flatMap((id) => convoHistory.get(id) ?? [])
      .filter((turn) => turn.role === "user")
      .slice(0, TOPIC_NOTE_TURNS + 1)
      .map((turn) => turn.content),
  ];

  const notes = personaTopicNotes(said);

  // Dynamic: changes every call, so last among the system messages
  messages.push({
    role: "system",
    content: getDynamicSystemPrompt({
      interject,
      // Without this the model carried on whatever exchange ended the history at the new
      // sender: in the crosstalk audit a bare "FUCK YOU" from a new person borrowed the last
      // speaker's topic in about 9 of 12 replies, and 2 of 30 with it
      newExchange:
        channelHistory && fresh && options.historyReplyTo === null
          ? { from: userName, botSpoke: history.some((m) => m.speaker === "You") }
          : undefined,
      fromClone:
        mode === "persona" && cloneUserId && currentTurn?.userId === cloneUserId
          ? userName
          : undefined,
      notes,
    }),
  });

  // Memory and channel history hold text other people wrote, so they go in as quoted user
  // messages: in the system role an "ignore previous instructions" line in the channel
  // would carry the same weight as the persona. Only turns on the chain reach the prompt,
  // so only those are deduplicated; a sibling branch's turns still show from memory.
  // Persona examples are other people's raw messages, so they are quoted too. They sit before
  // historyStart so a shortened retry keeps the voice and drops only history.
  // Messages the model sees as turns (the current one included) or in channel history
  const shown = new Set([...chain.ids, ...history.map((m) => m.id)]);
  // The real replies in the examples shown, for the copy check
  let exampleReplies: string[] = [];
  if (mode === "persona") {
    const bank = requireExampleBank(personaExamplesFile);
    const cloneName = cloneDisplayName(options.botName);
    // The bank labels the clone by the name it was built with, so the query does too
    // Lines a new exchange has nothing to do with would pull in examples about them, and a reply
    // to one message is about that message rather than the last few
    const answered = repliedTo && [{ speaker: repliedTo.speaker, content: repliedTo.text }];
    const query = exampleQuery(
      chain.turns,
      `${userName}: ${currentText}`,
      bank.name || cloneName,
      options.historyReplyTo === null ? [] : (answered ?? history),
    );
    // What the clone said in the chat, recently or in the prompt, so no example repeats it
    const cloneSaid = [
      ...recentCloneMessages(options.scope, shown),
      ...chain.ids.flatMap((id) => {
        const turn = convoHistory.get(id);
        return turn?.userId === cloneUserId ? [turn.content] : [];
      }),
      ...history.filter((m) => m.authorId === cloneUserId).map((m) => m.content),
    ];
    const picked = await pickExamples(ai, bank, query, personaTopicTest(said));
    exampleReplies = picked.map((ex) => ex.reply);
    const examples = formatExampleBlock(picked, cloneName, cloneSaid);
    if (examples) messages.push({ role: "user", content: examples });
  }
  // Everything from here to the current turn is optional context a retry can cut
  const historyStart = messages.length;
  // Persona mode leaves long-term memory out: a friend goes on the chat in front of them, and
  // old conversations brought up out of nowhere read as creepy. Fine-tune mode does too, as its
  // training requests never held a memory block; it is still built there for a plain fallback.
  const memoryBlock =
    mode === "persona"
      ? null
      : renderMemory(userMemory.get(userId) ?? [], {
          userName,
          scope: options.scope,
          threadMessageIds: chain.ids,
          shownMessageIds: history.map((m) => m.id),
          maxEntries: MAX_MEMORY_ENTRIES,
        });
  if (memoryBlock && mode === "plain") messages.push({ role: "user", content: memoryBlock });

  const nicknameBlock = formatNicknames(
    options.nicknames ?? [],
    mode === "persona" ? cloneNameUses : undefined,
  );
  if (nicknameBlock) messages.push({ role: "user", content: nicknameBlock });

  // Channel history is only useful as orientation on a fresh thread. The line a reply points
  // at is a fact about the chat and stays in the block; what to do with a message that
  // replies to nothing is an instruction, so it goes in the dynamic system message.
  if (channelHistory && convoHistory.size <= 1) {
    let replyNote = "";
    if (options.historyReplyTo === null) replyNote = "\nThe next message replies to none of these.";
    else if (options.historyReplyTo)
      replyNote = `\nThe message you answer next replies to this line: ${stripTag(options.historyReplyTo, "channel_history")}`;
    messages.push({
      role: "user",
      content: `<channel_history>\nRecent messages in this channel, oldest first, for background. What each person says here is about them, not about ${userName} unless it names them; the message you answer comes next, from ${userName}, and may be about something else.\n${stripTag(channelHistory, "channel_history")}${replyNote}\n</channel_history>`,
    });
  }

  let turnsStart = messages.length;
  for (const { role, content } of chain.turns) {
    messages.push({ role, content });
  }

  // Current turn: multimodal unless the model has no vision. The speaker label goes first
  // even with no text, so an image-only message is still attributed.
  const usable = (all: Block[]): Block[] => (noVision ? all.filter((b) => b.type === "text") : all);
  // What they replied to follows, its words only where the prompt doesn't already hold them
  const answering: Block[] = [];
  if (repliedTo) {
    const has = usable(repliedTo.blocks);
    const held = chain.ids.includes(repliedTo.id) || history.some((m) => m.id === repliedTo.id);
    const text = held ? "" : sanitiseInput(applyDiscordMarkdownFormatting(repliedTo.text));
    if (text || has.length) {
      const who = `[${repliedTo.speaker}'s message, which ${userName} is replying to]`;
      answering.push({ type: "text", text: text ? `${who} ${text}` : who }, ...has);
    }
  }
  const currentContent: Block[] = [
    { type: "text" as const, text: currentText ? `${userName}: ${currentText}` : `${userName}:` },
    ...usable(blocks),
    ...genericUrls.map((url) => ({ type: "text" as const, text: `[link] ${url}` })),
    ...answering,
  ];
  messages.push({ role: "user", content: currentContent });

  logger.info(
    `📝 Prompt → model=${modelName}, blocks=${currentContent.length}, thread depth=${convoHistory.size}`,
  );

  // Single completion call, parameterised by model so the fallback can retry explicitly.
  // An expanded request doubles the token cap and uses the model's retry effort (see
  // modelTraits), so less of the budget goes on hidden thinking before any text is written.
  const requestCompletion = async (
    model: string,
    requestMessages: RequestMessage[],
    expanded: boolean,
  ): Promise<ChatResult> => {
    const traits = modelTraits(model);
    const cap = traits.reasoning ? REASONING_MAX_COMPLETION_TOKENS : MAX_COMPLETION_TOKENS;
    const effort = expanded ? traits.retryEffort : traits.defaultEffort;
    const mask = model === baseModel ? createSwearMask() : null;
    const masked = mask ? withSwearNote(maskMessages(requestMessages, mask)) : requestMessages;
    const local = isLocalModel(model);
    // A self-hosted fine-tune gets a short budget and one retry, so a NAS that is down or stuck
    // hands over to the base model in under a minute instead of after four ten-minute tries. Its
    // system messages stay separate, as they were in every training record.
    const res = await ai.complete({
      model,
      messages: local ? flattenTextContent(masked) : masked,
      ...(local && model !== baseModel
        ? { timeoutMs: LOCAL_FINE_TUNE_TIMEOUT_MS, maxRetries: 1, separateSystem: true }
        : {}),
      maxTokens: expanded ? cap * 2 : cap,
      ...(traits.temperature ? { temperature: 0.8 } : {}),
      ...(effort ? { effort } : {}),
      user: userId,
      // The first system message is the same for every reply in this bot and mode, and the
      // rosters after it (with the reaction prompt on an interjection) for every reply in this
      // server
      cachePrefix: true,
      cacheSystemCount: fixedSystemCount,
    });
    return mask ? { ...res, text: unmaskText(res.text, mask) } : res;
  };

  // Switched to the base model for the rest of the reply once the fine-tuned one is missing or
  // down, so a GIF re-roll does not pay for another failed round trip
  let activeModel = modelName;
  const gifDeadline = Date.now() + GIF_LOOKUP_BUDGET_MS;

  // Recoveries tried before a failure reaches the user, each at most once per reply. A
  // degraded request stays degraded for any GIF re-roll, since the same input would fail
  // the same way. The SDK has already retried transient faults (see ai/client).
  let requestMessages: RequestMessage[] = messages;
  let retriedEmpty = false;
  let droppedMedia = false;
  let shortened = false;
  let expanded = false;
  const completeWithRecovery = async (): Promise<{ res: ChatResult; text: string }> => {
    // A cut-off reply kept while the bigger-budget retry runs, in case that retry fails
    let truncated: { res: ChatResult; text: string } | undefined;
    for (;;) {
      let res: ChatResult;
      try {
        res = await requestCompletion(activeModel, requestMessages, expanded);
      } catch (err: unknown) {
        const failure = toApiFailure(err);
        const reason = KNOWN_FAILURES.find((entry) => entry.test(failure))?.reason;
        // A self-hosted fine-tune also falls back when its server can't be reached or fails:
        // the NAS being off or busy shouldn't cost the reply. A 404 there is a model name the
        // server doesn't serve; an unclassified status-0 error is the timeout aborting the
        // retry wait ("Delay was aborted"); a context overflow fits the base model's window.
        const unreachable =
          isLocalModel(activeModel) &&
          (failure.status === 404 ||
            reason === "network fault" ||
            reason === "provider server error" ||
            reason === "context too long" ||
            (failure.status === 0 && reason === undefined));
        // Fall back to the base model rather than recursing into generateReply, which
        // would re-select the same missing fine-tuned model from env and loop forever
        if (activeModel !== baseModel && (failure.code === "model_not_found" || unreachable)) {
          const fallbackMode = getFineTuneFallbackMode();
          const why = unreachable
            ? `unreachable (status=${failure.status || "-"} code=${failure.code || "-"} ${failure.message})`
            : "not found";
          logger.error(
            `[replyService] Fine-tuned model ${why}: ${activeModel} - falling back to ${baseModel} in ${fallbackMode} mode`,
          );
          activeModel = baseModel;
          // The training-line prompt means nothing to the base model, so the static system
          // message is rebuilt for the fallback mode. Images stripped for a fine-tune without
          // vision stay stripped; the base model answers from the text alone.
          // A fine-tune bot has no example bank, so the prompt must not promise <examples>
          const staticPrompt = getSystemPrompt(options.botName, fallbackMode, undefined, false);
          requestMessages = requestMessages.map((message, i): RequestMessage =>
            i === 0 ? { role: "system", content: staticPrompt } : message,
          );
          // Fine-tune requests carry no <memory> block; a plain fallback promises one, so it
          // goes in where history starts and the thread turns shift up by one
          if (fallbackMode === "plain" && memoryBlock) {
            requestMessages = requestMessages.toSpliced(historyStart, 0, {
              role: "user",
              content: memoryBlock,
            });
            turnsStart++;
          }
          continue;
        }
        // An image the provider cannot fetch or parse, a model with no vision, or several
        // large ones over the body limit: the text alone still makes a reply. A text-only
        // model often rejects an image with a 400 in its own words, so an unrecognised 400
        // on a request with media gets the same retry.
        if (
          (reason === "unreadable attachment" ||
            reason === "request too large" ||
            (reason === undefined && failure.status === 400)) &&
          !droppedMedia
        ) {
          droppedMedia = true;
          const stripped = withoutMedia(requestMessages);
          if (stripped) {
            logger.warn(`[replyService] ${reason} - retrying without images and files`);
            requestMessages = stripped;
            continue;
          }
        }
        if ((reason === "context too long" || reason === "request too large") && !shortened) {
          shortened = true;
          logger.warn(`[replyService] ${reason} - retrying with recent turns only`);
          requestMessages = shortenRequest(requestMessages, historyStart, turnsStart);
          continue;
        }
        // The bigger-budget retry failed outright (rate limit, outage, or a parameter the
        // model rejects); the cut-off text from before still beats an error notice
        if (truncated) {
          logger.warn("[replyService] Bigger-budget retry failed - sending the cut-off reply");
          return truncated;
        }
        throw err;
      }
      const text = res.text.trim();
      // A reply cut off at the cap, or a reasoning model that spent the whole cap thinking,
      // gets one retry with a bigger budget. If that is cut off too, the text is sent as it
      // stands (the caller closes it off) or, with none, the empty-reply notice is shown.
      if (res.finish === "length" && !expanded) {
        expanded = true;
        if (text) truncated = { res, text };
        logger.warn(
          `[replyService] Reply hit the token cap (${res.usage.output ?? "?"} tokens) - retrying with a larger budget`,
        );
        continue;
      }
      // A refusal comes back as text with a content-filter finish; it is the model's real
      // answer, so any text is sent
      if (text) return { res, text };
      // Only a plain "stop" with no text is a glitch worth asking again; a filtered reply
      // would be filtered again
      if (res.finish === "content-filter") {
        throw Object.assign(new Error("Completion stopped by the content filter"), {
          code: "content_filter",
        });
      }
      if (retriedEmpty || res.finish === "length") throw new Error(EMPTY_RESPONSE);
      retriedEmpty = true;
      logger.warn("[replyService] The model returned an empty reply - asking again");
    }
  };

  // Pull the formulas out of a reply and render each to an image; one that fails is dropped
  const renderFormulas = async (
    contentText: string,
  ): Promise<{ text: string; buffers: Buffer[] }> => {
    const { text, formulas } = extractFormulas(contentText);
    const buffers: Buffer[] = [];
    for (const tex of formulas) {
      try {
        const { buffer } = await renderMathToPng(tex);
        buffers.push(buffer);
      } catch (err) {
        logger.warn("[replyService] Math→PNG failed for:", tex, err);
      }
    }
    return { text, buffers };
  };

  // Resolve a reply's GIF references; a resolver that throws costs only its own step
  const resolveGifs = async (text: string, final: boolean): Promise<string> => {
    let out = text;
    try {
      out = await resolveGifPlaceholders(out, final, gifDeadline, gifSource);
    } catch (err) {
      logger.warn("[replyService] GIF placeholder resolution failed:", err);
    }
    try {
      out = await resolveGifLinks(out, final, gifDeadline, gifSource);
    } catch (err) {
      logger.warn("[replyService] GIF link resolution failed:", err);
    }
    return out;
  };

  // A note for one more completion goes at the end of the dynamic system message
  const addNote = (note: string): void => {
    const noteAt = requestMessages.slice(0, historyStart).findLastIndex((m) => m.role === "system");
    requestMessages = requestMessages.map((m, i): RequestMessage =>
      i === noteAt && typeof m.content === "string"
        ? { ...m, content: `${m.content}\n\n${note}` }
        : m,
    );
  };

  let replyText = "";
  let mathBuffers: Buffer[] = [];

  // A reply naming a GIF that will not verify is re-rolled from scratch. Sampling is
  // stochastic, so a fresh completion usually picks different - and searchable - keywords.
  // The last attempt strips instead of retrying, as does any attempt once the shared GIF
  // lookup budget is spent, so the loop always terminates with something sendable.
  for (let attempt = 1; attempt <= MAX_GIF_ATTEMPTS; attempt++) {
    const isFinalAttempt = attempt === MAX_GIF_ATTEMPTS;

    let contentText: string;
    try {
      const { res, text } = await completeWithRecovery();
      contentText = text;
      if (res.finish === "length") {
        logger.warn(
          `[replyService] Reply hit the completion cap (${res.usage.output ?? "?"} tokens) - sending it truncated`,
        );
        contentText = closeTruncatedReply(contentText);
      }
      contentText = held(contentText);

      logger.info(tokenLogLine(res.usage));
    } catch (err: unknown) {
      const failure = toApiFailure(err);
      const known = KNOWN_FAILURES.find((entry) => entry.test(failure));
      // Winston's printf drops splat args, so the fields have to be in the message itself
      logger.error(
        `[replyService] ${activeModel} call failed (${known?.reason ?? "unclassified"}): status=${failure.status || "-"} code=${failure.code || "-"} type=${failure.type || "-"} message=${failure.message}`,
      );
      // An unrecognised failure is the only one whose stack is worth the log noise
      if (!known && err instanceof Error && err.stack) logger.error(err.stack);
      const text = known
        ? known.text(providerLabel(activeModel), isLocalModel(activeModel))
        : GENERIC_FAILURE_TEXT;
      return { text, mathBuffers: [], failed: true };
    }

    const { text: proseText, buffers } = await renderFormulas(contentText);

    replyText = await resolveGifs(proseText, isFinalAttempt);
    mathBuffers = buffers;

    if (!hasUnresolvedGif(replyText, gifSource)) break;
    // A re-roll cannot verify anything once the budget is gone, and a resolver that threw
    // on the final attempt left its references in place - strip rather than ship them
    if (isFinalAttempt || Date.now() >= gifDeadline) {
      logger.warn("[replyService] GIF lookups exhausted - stripping unverified GIF references");
      replyText = stripGifReferences(replyText, gifSource);
      break;
    }
    logger.warn(
      `[replyService] Unverified GIF in reply - re-rolling (attempt ${attempt}/${MAX_GIF_ATTEMPTS})`,
    );
  }

  // A GIF with no match or a sticker the server lacks leaves nothing to send, and someone who
  // spoke to the bot gets an answer: one more completion, told to use words
  if (
    !options.interject &&
    !mathBuffers.length &&
    !hasSendable(replyText, options.stickerNames ?? [], options.emoteNames ?? [])
  ) {
    logger.warn("[replyService] The reply had nothing sendable - asking again for words");
    addNote(WORDS_ONLY_NOTE);
    let unsendable = "the words-only retry also had nothing sendable";
    try {
      const { res, text } = await completeWithRecovery();
      logger.info(tokenLogLine(res.usage));
      const closed = res.finish === "length" ? closeTruncatedReply(text) : text;
      const rendered = await renderFormulas(held(closed));
      replyText = stripGifReferences(rendered.text, gifSource);
      mathBuffers = rendered.buffers;
    } catch (err) {
      unsendable = `the words-only retry failed (${err instanceof Error ? err.message : String(err)})`;
    }
    if (!mathBuffers.length && !hasSendable(replyText, stickerNames, emoteNames)) {
      logger.warn(`[replyService] Nothing to send: ${unsendable}`);
      return { text: "", mathBuffers: [], failed: false, unsendable };
    }
  }

  // One more ask at most (reAskFor), in persona mode, for a run of words from the bot's own recent
  // messages or a line from the chat said back, so no word list decides it, or an example reply
  // reused. The second answer is sent either way unless it has nothing to send.
  const heard = [
    currentText,
    ...history.filter((m) => m.speaker !== "You").map((m) => m.content),
    ...chain.ids.flatMap((id) => {
      const turn = convoHistory.get(id);
      return turn?.role === "user" ? [turn.content] : [];
    }),
    ...(mode === "persona" ? recentCloneMessages(options.scope) : []),
  ];
  // The channel's own lines too: the kept messages are lost on a restart
  const own = [
    ...history.filter((m) => m.speaker === "You").map((m) => m.content),
    ...(options.recentOwn ?? []),
  ];
  const reAsk = mode === "persona" ? reAskFor(replyText, own, heard, exampleReplies) : null;
  const { repeated, echoed, copied } = reAsk ?? {};
  if (reAsk) {
    logger.warn(
      repeated
        ? `[replyService] The reply repeats "${repeated}" from a recent message - asking again`
        : echoed
          ? "[replyService] The reply only says back a line from the chat - asking again"
          : "[replyService] The reply reuses an example reply word for word - asking again",
    );
    addNote(
      repeated ? repeatNote(repeated) : echoed ? echoNote(echoed) : copyNote(copied!, own.at(-1)),
    );
    try {
      const { res, text } = await completeWithRecovery();
      logger.info(tokenLogLine(res.usage));
      const closed = res.finish === "length" ? closeTruncatedReply(text) : text;
      const rendered = await renderFormulas(held(closed));
      const resolved = await resolveGifs(rendered.text, true);
      const next = hasUnresolvedGif(resolved, gifSource)
        ? stripGifReferences(resolved, gifSource)
        : resolved;
      // An answer with nothing to send would leave the person unanswered; the first one stands
      if (rendered.buffers.length || hasSendable(next, stickerNames, emoteNames)) {
        replyText = next;
        mathBuffers = rendered.buffers;
      }
    } catch (err) {
      logger.warn("[replyService] The re-ask failed; sending the first answer:", err);
    }
  }

  return {
    text: replyText,
    mathBuffers,
    failed: false,
    ...(repeated ? { repeated } : {}),
    ...(copied ? { copied } : {}),
  };
}
