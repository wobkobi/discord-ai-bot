// src/services/ai/client.ts
// The one client every chat completion and embedding goes through, whatever the provider.
// Callers speak in model strings ("provider:model"), Block content and plain results; the AI
// SDK turns those into each provider's own request and response.

import { createResolver, isLocalModel, parseModelSpec } from "@/services/ai/providers";
import type { Block } from "@/types/block";
import logger from "@/utils/logger";
import {
  embedMany,
  generateText,
  jsonSchema,
  type JSONSchema7,
  type ModelMessage,
  Output,
  type SystemModelMessage,
} from "ai";

/** One prompt message. System messages must all come before the first user or assistant one. */
export interface PromptMessage {
  role: "system" | "user" | "assistant";
  content: string | Block[];
}

/** How hard a reasoning model may think. Ignored by models that do not reason. */
export type ReasoningEffort = "none" | "low" | "medium" | "high";

/** A chat completion request. */
export interface ChatRequest {
  /** Model string, e.g. "openai:gpt-6-luna". */
  model: string;
  messages: readonly PromptMessage[];
  /** Cap on the reply's tokens, hidden reasoning included where the provider counts it. */
  maxTokens: number;
  temperature?: number;
  effort?: ReasoningEffort;
  /**
   * Ask for a JSON object of this shape; the text is returned unparsed. Every object in it must
   * be closed (`additionalProperties: false`). Claude is held to the schema; the other providers
   * get plain JSON mode, so the prompt still has to describe the answer and callers still check it.
   */
  json?: JSONSchema7;
  /** End-user tag OpenAI uses for abuse monitoring; other providers ignore it. */
  user?: string;
  /**
   * Cache the prompt up to the end of the first system message, for callers that send the
   * same one many times (the reply path, batched labelling). Left off, nothing is written to
   * the cache: a one-off prompt would pay the write price and never be read back.
   */
  cachePrefix?: boolean;
  /**
   * With {@link ChatRequest.cachePrefix}, a second cache point after this many leading system
   * messages, for text that is the same across one server's replies but not across servers
   * (its emote and sticker rosters). Ignored when under 2 or past the system messages.
   */
  cacheSystemCount?: number;
  /**
   * Keep several system messages separate on a local server rather than joining them. For a
   * fine-tune trained on separate system turns, whose template (Llama 3.1's) takes them.
   */
  separateSystem?: boolean;
  /** Cap on the whole call, retries included; past it the request is dropped and rejects. */
  timeoutMs?: number;
  maxRetries?: number;
}

/** Why the model stopped, as the AI SDK reports it. */
export type FinishReason = "stop" | "length" | "content-filter" | "other";

/** A finished chat completion. */
export interface ChatResult {
  text: string;
  finish: FinishReason;
  /** Token counts; `cacheRead` and `cacheWrite` are the parts of `input` read from and written to the prompt cache. */
  usage: { input?: number; output?: number; cacheRead?: number; cacheWrite?: number };
}

/** An embedding request. */
export interface EmbedRequest {
  /** Model string, e.g. "openai:text-embedding-3-small". */
  model: string;
  texts: readonly string[];
  /** Requested vector length, sent only to providers that can shorten their vectors. */
  dimensions?: number;
  /** Cap on the whole call, retries included. */
  timeoutMs?: number;
  maxRetries?: number;
}

/** Chat and embeddings, so callers and tests can swap the whole backend in one object. */
export interface AiClient {
  complete(req: ChatRequest): Promise<ChatResult>;
  /** Embed texts; every vector comes back scaled to unit length, in input order. */
  embed(req: EmbedRequest): Promise<Float32Array[]>;
}

/**
 * Per-try timeout. A normal chat reply takes a few seconds, so a minute only cuts off a
 * stalled connection.
 */
const REQUEST_TIMEOUT_MS = 60 * 1000;

/**
 * Per-try timeout for a model on the user's own hardware (ollama, custom). A large model on a
 * CPU can take minutes over a long persona prompt before the first byte comes back.
 */
const LOCAL_TIMEOUT_MS = 10 * 60 * 1000;

/** Providers that take OpenAI's request options; Azure serves the same models and API. */
const OPENAI_OPTION_PROVIDERS = new Set(["openai", "azure"]);

/**
 * Retries on a connection error, timeout, 408, 409, 429 or 5xx, with backoff that honours
 * retry-after. One more than the SDK default of 2, so a brief outage is ridden out rather
 * than shown to the user; worst case is four tries at the timeout above.
 */
const MAX_RETRIES = 3;

/**
 * OpenAI reasoning models (o-series, gpt-5, gpt-6) reject the sampling parameters and spend
 * part of the completion budget on hidden reasoning. A fine-tuned model id starts with `ft:`
 * followed by its base model, so the prefix is skipped.
 */
const OPENAI_REASONING_RE = /^(?:ft:)?(?:o\d|gpt-[56])/i;

/**
 * OpenAI models that accept `reasoning_effort: "none"`, fine-tunes included. Their default is
 * "medium", which makes a chat reply slower and dearer for no gain.
 */
const OPENAI_NO_REASONING_RE = /^(?:ft:)?gpt-6/i;

/**
 * OpenAI models with prompt-cache options (GPT-5.6 and later). In explicit mode they cache
 * only blocks marked with a breakpoint, instead of writing every prompt to the cache.
 */
const OPENAI_CACHE_OPTIONS_RE = /^(?:ft:)?gpt-(?:6|5\.(?:[6-9]|\d{2}))/i;

/**
 * Providers that map the SDK's provider-neutral `reasoning` setting onto their own, and send
 * nothing to a model that cannot think. Left on, a thinking model spends thousands of tokens
 * and up to a minute before a short reply. Cohere, Together, Cerebras and custom servers stay
 * out: their packages send the field to every model, and a non-thinking one may reject it.
 */
const GENERIC_REASONING_PROVIDERS = new Set([
  "anthropic",
  "google",
  // Ollama takes it as reasoning_effort and ignores it on models that don't think
  "ollama",
  "mistral",
  "xai",
  "deepseek",
  "groq",
  "perplexity",
  "bedrock",
  "fireworks",
]);

/**
 * Providers that take reasoning through their own options instead of the generic setting.
 * OpenRouter normalises `reasoning.effort` across the models it routes to.
 */
const OWN_REASONING_PROVIDERS = new Set(["openrouter"]);

/** What a chat caller needs to know about a model before asking it. */
export interface ModelTraits {
  /** May spend output tokens on hidden reasoning, so needs a bigger cap. */
  reasoning: boolean;
  /** Accepts a sampling temperature. */
  temperature: boolean;
  /** Effort to ask for on an ordinary reply; undefined leaves the provider default. */
  defaultEffort?: ReasoningEffort;
  /** Effort for the bigger-budget retry after a reply was cut off. */
  retryEffort?: ReasoningEffort;
}

/**
 * Describe a model for the reply path. Only OpenAI models are known exactly; any other
 * model is assumed to possibly reason, since a cap sized for reasoning costs nothing when the
 * model answers briefly, while one sized for chat can leave a thinking model with no reply.
 * @param spec - Model string.
 * @returns The model's traits.
 */
export function modelTraits(spec: string): ModelTraits {
  const { provider, modelId } = parseModelSpec(spec);
  if (OPENAI_OPTION_PROVIDERS.has(provider)) {
    const reasoning = OPENAI_REASONING_RE.test(modelId);
    // gpt-6 stays at "none" even on the retry: a reply cut off at "none" was long, not
    // over-thought. o-series and gpt-5 have no "none" and get "low" on the retry instead.
    if (OPENAI_NO_REASONING_RE.test(modelId)) {
      return { reasoning, temperature: false, defaultEffort: "none", retryEffort: "none" };
    }
    return { reasoning, temperature: !reasoning, retryEffort: reasoning ? "low" : undefined };
  }
  if (GENERIC_REASONING_PROVIDERS.has(provider) || OWN_REASONING_PROVIDERS.has(provider)) {
    return { reasoning: true, temperature: true, defaultEffort: "none", retryEffort: "none" };
  }
  return { reasoning: true, temperature: true };
}

/**
 * Wrap fetch so each try is abandoned after `ms`. The SDK's own timeout covers the whole call,
 * retries included, and is never retried; this one fails the single try with an ETIMEDOUT
 * code, which the SDK treats as a retryable network fault.
 * @param base - Fetch to wrap.
 * @param ms - Per-try limit.
 * @returns The wrapped fetch.
 */
function withTryTimeout(base: typeof fetch, ms: number): typeof fetch {
  return async (input, init) => {
    const timer = new AbortController();
    const id = setTimeout(() => {
      timer.abort(
        Object.assign(new Error(`Request timed out after ${ms} ms`), { code: "ETIMEDOUT" }),
      );
    }, ms);
    const signal = init?.signal ? AbortSignal.any([init.signal, timer.signal]) : timer.signal;
    try {
      return await base(input, { ...init, signal });
    } finally {
      clearTimeout(id);
    }
  };
}

/**
 * Split a data URL into its media type and the URL itself, which the SDK accepts as data.
 * @param url - A data URL or an http(s) URL.
 * @param fallback - Media type for a URL that names none.
 * @returns The media type and the URL.
 */
function mediaOf(url: string, fallback: string): { mediaType: string; data: string } {
  const match = /^data:([^;,]+)[;,]/.exec(url);
  return { mediaType: match?.[1] ?? fallback, data: url };
}

/**
 * Convert one message to the SDK's shape. Images and files become file parts, which each
 * provider encodes its own way (or rejects, for a model without vision).
 * @param message - The message.
 * @returns The SDK message.
 */
function toModelMessage(message: PromptMessage): ModelMessage {
  if (message.role === "system") {
    const text =
      typeof message.content === "string"
        ? message.content
        : message.content.map((b) => (b.type === "text" ? b.text : "")).join("\n");
    return { role: "system", content: text };
  }
  if (typeof message.content === "string") {
    return { role: message.role, content: message.content };
  }
  if (message.role === "assistant") {
    const text = message.content.map((b) => (b.type === "text" ? b.text : "")).join("\n");
    return { role: "assistant", content: text };
  }
  return {
    role: "user",
    content: message.content.map((block) => {
      if (block.type === "text") return { type: "text" as const, text: block.text };
      if (block.type === "image_url") {
        const { mediaType, data } = mediaOf(block.image_url.url, "image");
        return { type: "file" as const, mediaType, data };
      }
      const { mediaType, data } = mediaOf(block.file.file_data, "application/octet-stream");
      return { type: "file" as const, mediaType, data, filename: block.file.filename };
    }),
  };
}

/**
 * Map the SDK's finish reason onto the few the reply path acts on.
 * @param reason - The SDK's reason.
 * @returns The narrowed reason.
 */
function narrowFinish(reason: string): FinishReason {
  return reason === "stop" || reason === "length" || reason === "content-filter" ? reason : "other";
}

/**
 * OpenAI options for one request: the token field, reasoning effort and user tag.
 * @param modelId - Model id within OpenAI.
 * @param req - The request.
 * @returns The options for the `openai` key.
 */
function openaiOptions(
  modelId: string,
  req: ChatRequest,
): Record<string, string | number | boolean | Record<string, string>> {
  const reasoning = OPENAI_REASONING_RE.test(modelId);
  return {
    // Implicit mode writes every prompt to the cache and bills the write, and most prompts
    // here are never sent again; explicit mode caches only what cacheOptions marks
    ...(OPENAI_CACHE_OPTIONS_RE.test(modelId) ? { promptCacheOptions: { mode: "explicit" } } : {}),
    // Sent as max_completion_tokens, which reasoning models require and the rest accept
    maxCompletionTokens: req.maxTokens,
    // The SDK only knows the reasoning traits of models it lists, and a fine-tune id or an
    // Azure deployment name is unknown to it, so the regex can add reasoning; left unset
    // otherwise, so the SDK's own table still applies
    ...(reasoning ? { forceReasoning: true } : {}),
    ...(reasoning ? { systemMessageMode: "system" } : {}),
    ...(reasoning && req.effort ? { reasoningEffort: req.effort } : {}),
    ...(req.user ? { user: req.user } : {}),
  };
}

/**
 * Prompt-cache marker for the static system message, on providers that only cache when asked:
 * Claude directly, through OpenRouter or on Bedrock (Nova too), and OpenAI models sent in
 * explicit mode. Other providers cache automatically or not at all, and a Bedrock model
 * without caching may reject the marker.
 * @param provider - Provider id.
 * @param modelId - Model id within the provider.
 * @returns The provider options, or undefined when the provider needs none.
 */
function cacheOptions(
  provider: string,
  modelId: string,
): SystemModelMessage["providerOptions"] | undefined {
  if (provider === "anthropic") return { anthropic: { cacheControl: { type: "ephemeral" } } };
  if (OPENAI_OPTION_PROVIDERS.has(provider) && OPENAI_CACHE_OPTIONS_RE.test(modelId)) {
    return { openai: { promptCacheBreakpoint: { mode: "explicit" } } };
  }
  if (provider === "openrouter" && modelId.startsWith("anthropic/")) {
    return { openrouter: { cacheControl: { type: "ephemeral" } } };
  }
  if (provider === "bedrock" && /anthropic\.|claude|nova/i.test(modelId)) {
    return { bedrock: { cachePoint: { type: "default" } } };
  }
  return undefined;
}

/**
 * Create a client over the given fetch. The bot uses {@link getAiClient}; tests and scripts
 * build their own to fake the network or count tokens.
 * @param options - Optional settings.
 * @param options.fetch - Fetch for every request; the global one by default.
 * @param options.maxRetries - Retries per call; {@link MAX_RETRIES} by default.
 * @param options.timeoutMs - Per-try timeout for hosted providers; {@link REQUEST_TIMEOUT_MS}
 *   by default. Local providers get at least {@link LOCAL_TIMEOUT_MS}.
 * @returns The client.
 */
export function createAiClient(
  options: { fetch?: typeof fetch; maxRetries?: number; timeoutMs?: number } = {},
): AiClient {
  const base = options.fetch ?? fetch;
  const timeoutMs = options.timeoutMs ?? REQUEST_TIMEOUT_MS;
  const hosted = createResolver(withTryTimeout(base, timeoutMs));
  const local = createResolver(withTryTimeout(base, Math.max(timeoutMs, LOCAL_TIMEOUT_MS)));
  const resolverFor = (spec: string): ReturnType<typeof createResolver> =>
    isLocalModel(spec) ? local : hosted;
  const maxRetries = options.maxRetries ?? MAX_RETRIES;

  return {
    async complete(req) {
      const { provider, modelId } = parseModelSpec(req.model);
      const leading = req.messages.findIndex((m) => m.role !== "system");
      const systemCount = leading === -1 ? req.messages.length : leading;
      const cache = req.cachePrefix ? cacheOptions(provider, modelId) : undefined;
      const system = req.messages
        .slice(0, systemCount)
        .map((m) => toModelMessage(m) as SystemModelMessage);
      // Many local chat templates (Qwen's among them) raise on any system message after the
      // first, so a local server gets them joined; the prefix is unchanged, so its cache holds
      const instructions: SystemModelMessage[] =
        isLocalModel(req.model) && system.length > 1 && !req.separateSystem
          ? [{ role: "system", content: system.map((m) => m.content).join("\n\n") }]
          : system.map((m, i) => ({
              ...m,
              // The first system message is the static prompt, identical per bot and mode, so
              // a cache marker there covers everything up to it; a second marker closes the
              // per-server text after it
              ...(cache && (i === 0 || i === (req.cacheSystemCount ?? 0) - 1)
                ? { providerOptions: cache }
                : {}),
            }));
      const messages = req.messages.slice(systemCount).map(toModelMessage);
      const isOpenAI = OPENAI_OPTION_PROVIDERS.has(provider);

      try {
        const result = await generateText({
          model: resolverFor(req.model).chatModel(req.model),
          instructions,
          messages,
          maxRetries: req.maxRetries ?? maxRetries,
          ...(req.timeoutMs ? { abortSignal: AbortSignal.timeout(req.timeoutMs) } : {}),
          // OpenAI and Azure get the cap through maxCompletionTokens, so only one field is sent
          ...(isOpenAI ? {} : { maxOutputTokens: req.maxTokens }),
          ...(req.temperature !== undefined ? { temperature: req.temperature } : {}),
          ...(req.effort && GENERIC_REASONING_PROVIDERS.has(provider)
            ? { reasoning: req.effort }
            : {}),
          // Anthropic has no JSON mode without a schema: the SDK drops the format, with a warning
          // only, and the model is free to answer in sentences
          ...(req.json
            ? {
                output:
                  provider === "anthropic"
                    ? Output.object({ schema: jsonSchema(req.json) })
                    : Output.json(),
              }
            : {}),
          // Azure reads the openai key as well as its own
          ...(isOpenAI ? { providerOptions: { openai: openaiOptions(modelId, req) } } : {}),
          // OpenRouter copies its options into the request body as they are
          ...(req.effort && provider === "openrouter"
            ? { providerOptions: { openrouter: { reasoning: { effort: req.effort } } } }
            : {}),
        });
        return {
          text: result.text,
          finish: narrowFinish(result.finishReason),
          usage: {
            input: result.usage.inputTokens,
            output: result.usage.outputTokens,
            cacheRead: result.usage.inputTokenDetails?.cacheReadTokens,
            cacheWrite: result.usage.inputTokenDetails?.cacheWriteTokens,
          },
        };
      } catch (err) {
        // A JSON request whose text does not parse still has text, which the caller checks
        // itself (and may ask again); the SDK reports it as an error instead. Models with no
        // JSON mode often fence the object in ```json, which is stripped here.
        const { name, text, finishReason, usage } = err as {
          name?: unknown;
          text?: unknown;
          finishReason?: unknown;
          usage?: { inputTokens?: number; outputTokens?: number };
        };
        if (req.json && name === "AI_NoObjectGeneratedError" && typeof text === "string") {
          // The call was still billed, so its tokens are passed on for callers that tally spend
          return {
            text: unfence(text),
            finish: narrowFinish(String(finishReason)),
            usage: { input: usage?.inputTokens, output: usage?.outputTokens },
          };
        }
        throw err;
      }
    },

    async embed(req) {
      if (!req.texts.length) return [];
      const { provider, modelId } = parseModelSpec(req.model);
      // Only these shorten vectors on request; elsewhere the model's own length is kept, and
      // the caller records whatever comes back
      // Azure's embedding model reads only the openai key, and its model id is a deployment
      // name, so text-embedding-3 is only recognised there when the deployment keeps the name
      let providerOptions: Record<string, Record<string, number>> | undefined;
      if (req.dimensions && /^text-embedding-3/i.test(modelId)) {
        if (OPENAI_OPTION_PROVIDERS.has(provider)) {
          providerOptions = { openai: { dimensions: req.dimensions } };
        }
      } else if (req.dimensions && provider === "google") {
        providerOptions = { google: { outputDimensionality: req.dimensions } };
      }
      const { embeddings } = await embedMany({
        model: resolverFor(req.model).embeddingModel(req.model),
        values: [...req.texts],
        maxRetries: req.maxRetries ?? maxRetries,
        ...(req.timeoutMs ? { abortSignal: AbortSignal.timeout(req.timeoutMs) } : {}),
        ...(providerOptions ? { providerOptions } : {}),
      });
      return embeddings.map((vec) => normalise(Float32Array.from(vec)));
    },
  };
}

/**
 * Strip one Markdown code fence wrapped round the whole text, as models without a JSON mode
 * tend to send JSON.
 * @param text - Model output.
 * @returns The text inside the fence, or the text unchanged.
 */
export function unfence(text: string): string {
  const match = /^\s*```[\w-]*\s*\n([\s\S]*?)\n?```\s*$/.exec(text);
  return match ? match[1]! : text;
}

/**
 * Scale a vector to unit length in place, so similarity is a plain dot product. Some
 * providers return unit vectors already and some (Ollama among them) do not. A zero vector
 * is left as is.
 * @param vec - Vector to scale.
 * @returns The same array.
 */
export function normalise(vec: Float32Array): Float32Array {
  let sum = 0;
  for (const v of vec) sum += v * v;
  const norm = Math.sqrt(sum);
  if (norm > 0) for (let i = 0; i < vec.length; i++) vec[i] = vec[i]! / norm;
  return vec;
}

// The SDK prints a warning for every setting a model ignores (a temperature on a reasoning
// model, a reasoning level mapped to the nearest one); they go to the debug log instead
(globalThis as { AI_SDK_LOG_WARNINGS?: unknown }).AI_SDK_LOG_WARNINGS = (options: {
  warnings: unknown[];
  model?: string;
}) => logger.debug(`[ai] ${options.model ?? ""} ${JSON.stringify(options.warnings)}`);

let _client: AiClient | undefined;

/**
 * The shared client, so every caller gets the same timeout, retries and connection pool.
 * @returns The shared client.
 */
export function getAiClient(): AiClient {
  _client ??= createAiClient();
  return _client;
}
