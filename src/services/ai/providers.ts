// src/services/ai/providers.ts
// Resolves a "provider:model" string, such as "anthropic:claude-sonnet-5-5" or
// "ollama:llama3.3:70b", to an AI SDK model. Each provider package reads its own standard
// key variable (OPENAI_API_KEY, ANTHROPIC_API_KEY, ...) when a request is made.

import { getOptional } from "@/utils/env";
import { createAmazonBedrock } from "@ai-sdk/amazon-bedrock";
import { createAnthropic } from "@ai-sdk/anthropic";
import { createAzure } from "@ai-sdk/azure";
import { createCerebras } from "@ai-sdk/cerebras";
import { createCohere } from "@ai-sdk/cohere";
import { createDeepSeek } from "@ai-sdk/deepseek";
import { createFireworks } from "@ai-sdk/fireworks";
import { createGoogle } from "@ai-sdk/google";
import { createGroq } from "@ai-sdk/groq";
import { createMistral } from "@ai-sdk/mistral";
import { createOpenAI } from "@ai-sdk/openai";
import { createOpenAICompatible } from "@ai-sdk/openai-compatible";
import { createPerplexity } from "@ai-sdk/perplexity";
import { createTogetherAI } from "@ai-sdk/togetherai";
import { createXai } from "@ai-sdk/xai";
import { createOpenRouter } from "@openrouter/ai-sdk-provider";
import {
  extractReasoningMiddleware,
  wrapLanguageModel,
  type EmbeddingModel,
  type LanguageModel,
} from "ai";

/** The models one provider hands out. `embed` is absent for a provider with no embeddings. */
export interface ProviderModels {
  chat(modelId: string): LanguageModel;
  embed?(modelId: string): EmbeddingModel;
}

/** How to reach one provider. */
interface ProviderEntry {
  /** Name shown to users in failure notices ("I'm out of OpenAI credit"). */
  label: string;
  /**
   * Variables that must be set before a request can succeed, checked at startup. Bedrock is
   * left empty because the AWS credential chain has several valid sources.
   */
  requires: readonly string[];
  /** Build the provider; `fetch` carries the per-try timeout. */
  create(fetch: typeof globalThis.fetch): ProviderModels;
}

/** Ollama's OpenAI-compatible endpoint on its default port. */
const DEFAULT_OLLAMA_URL = "http://localhost:11434/v1";

/**
 * Local reasoning models (qwen3, deepseek-r1 and the like) served over the OpenAI-compatible
 * API write their thinking inline as <think>...</think>; this lifts it out of the reply text.
 * @param model - The model to wrap.
 * @returns The wrapped model.
 */
function withoutThinkTags(model: LanguageModel): LanguageModel {
  return wrapLanguageModel({
    model: model as Parameters<typeof wrapLanguageModel>[0]["model"],
    middleware: extractReasoningMiddleware({ tagName: "think" }),
  });
}

/**
 * Every provider a model string can name. OpenAI and Azure use the Chat Completions API (the
 * SDK defaults to Responses) so requests match what fine-tunes were trained and tested on.
 */
const PROVIDERS: Readonly<Record<string, ProviderEntry>> = {
  openai: {
    label: "OpenAI",
    requires: ["OPENAI_API_KEY"],
    create: (fetch) => {
      const p = createOpenAI({ fetch });
      return { chat: (id) => p.chat(id), embed: (id) => p.embeddingModel(id) };
    },
  },
  anthropic: {
    label: "Anthropic",
    requires: ["ANTHROPIC_API_KEY"],
    create: (fetch) => {
      const p = createAnthropic({ fetch });
      return { chat: (id) => p.languageModel(id) };
    },
  },
  google: {
    label: "Gemini",
    requires: ["GOOGLE_GENERATIVE_AI_API_KEY"],
    create: (fetch) => {
      const p = createGoogle({ fetch });
      return { chat: (id) => p.languageModel(id), embed: (id) => p.embeddingModel(id) };
    },
  },
  mistral: {
    label: "Mistral",
    requires: ["MISTRAL_API_KEY"],
    create: (fetch) => {
      const p = createMistral({ fetch });
      return { chat: (id) => p.languageModel(id), embed: (id) => p.embeddingModel(id) };
    },
  },
  xai: {
    label: "xAI",
    requires: ["XAI_API_KEY"],
    create: (fetch) => {
      const p = createXai({ fetch });
      return { chat: (id) => p.languageModel(id) };
    },
  },
  deepseek: {
    label: "DeepSeek",
    requires: ["DEEPSEEK_API_KEY"],
    create: (fetch) => {
      const p = createDeepSeek({ fetch });
      return { chat: (id) => p.languageModel(id) };
    },
  },
  groq: {
    label: "Groq",
    requires: ["GROQ_API_KEY"],
    create: (fetch) => {
      const p = createGroq({ fetch });
      return { chat: (id) => p.languageModel(id) };
    },
  },
  openrouter: {
    label: "OpenRouter",
    requires: ["OPENROUTER_API_KEY"],
    create: (fetch) => {
      const p = createOpenRouter({ fetch });
      return { chat: (id) => p.chat(id), embed: (id) => p.textEmbeddingModel(id) };
    },
  },
  bedrock: {
    label: "Bedrock",
    requires: [],
    create: (fetch) => {
      const p = createAmazonBedrock({ fetch });
      return { chat: (id) => p.languageModel(id), embed: (id) => p.embeddingModel(id) };
    },
  },
  azure: {
    label: "Azure",
    requires: ["AZURE_API_KEY", "AZURE_RESOURCE_NAME"],
    create: (fetch) => {
      const p = createAzure({ fetch });
      return { chat: (id) => p.chat(id), embed: (id) => p.embeddingModel(id) };
    },
  },
  togetherai: {
    label: "Together AI",
    requires: ["TOGETHER_API_KEY"],
    create: (fetch) => {
      const p = createTogetherAI({ fetch });
      return { chat: (id) => p.languageModel(id), embed: (id) => p.embeddingModel(id) };
    },
  },
  cohere: {
    label: "Cohere",
    requires: ["COHERE_API_KEY"],
    create: (fetch) => {
      const p = createCohere({ fetch });
      return { chat: (id) => p.languageModel(id), embed: (id) => p.embeddingModel(id) };
    },
  },
  fireworks: {
    label: "Fireworks",
    requires: ["FIREWORKS_API_KEY"],
    create: (fetch) => {
      const p = createFireworks({ fetch });
      return { chat: (id) => p.languageModel(id), embed: (id) => p.embeddingModel(id) };
    },
  },
  perplexity: {
    label: "Perplexity",
    requires: ["PERPLEXITY_API_KEY"],
    create: (fetch) => {
      const p = createPerplexity({ fetch });
      return { chat: (id) => p.languageModel(id) };
    },
  },
  cerebras: {
    label: "Cerebras",
    requires: ["CEREBRAS_API_KEY"],
    create: (fetch) => {
      const p = createCerebras({ fetch });
      return { chat: (id) => p.languageModel(id) };
    },
  },
  ollama: {
    label: "Ollama",
    requires: [],
    create: (fetch) => {
      const p = createOpenAICompatible({
        name: "ollama",
        baseURL: getOptional("OLLAMA_BASE_URL", DEFAULT_OLLAMA_URL),
        fetch,
      });
      return {
        chat: (id) => withoutThinkTags(p.chatModel(id)),
        embed: (id) => p.embeddingModel(id),
      };
    },
  },
  custom: {
    label: "AI server",
    requires: ["CUSTOM_AI_BASE_URL"],
    create: (fetch) => {
      const apiKey = getOptional("CUSTOM_AI_API_KEY");
      const p = createOpenAICompatible({
        name: "custom",
        baseURL: getOptional("CUSTOM_AI_BASE_URL"),
        ...(apiKey ? { apiKey } : {}),
        fetch,
      });
      return {
        chat: (id) => withoutThinkTags(p.chatModel(id)),
        embed: (id) => p.embeddingModel(id),
      };
    },
  },
};

/** Provider prefixes a model string can start with, for error messages and docs. */
export const PROVIDER_IDS: readonly string[] = Object.keys(PROVIDERS);

/** A model string split into its parts. */
export interface ModelSpec {
  provider: string;
  modelId: string;
}

/**
 * Split "provider:model" at the first colon only, so model ids that contain colons themselves
 * (Ollama tags, OpenAI fine-tunes) survive intact.
 * @param spec - The model string, e.g. "openai:gpt-6-luna".
 * @returns The provider prefix and model id.
 * @throws {Error} If the prefix is missing or names no known provider.
 */
export function parseModelSpec(spec: string): ModelSpec {
  const at = spec.indexOf(":");
  const provider = at > 0 ? spec.slice(0, at).toLowerCase() : "";
  const modelId = at > 0 ? spec.slice(at + 1).trim() : "";
  if (!provider || !modelId || !PROVIDERS[provider]) {
    throw new Error(
      `Model "${spec}" must be written as provider:model, where provider is one of: ${PROVIDER_IDS.join(", ")}`,
    );
  }
  return { provider, modelId };
}

/** Providers that run on the user's own hardware rather than a hosted account. */
export const LOCAL_PROVIDERS: ReadonlySet<string> = new Set(["ollama", "custom"]);

/**
 * Whether a model string names a model on the user's own hardware.
 * @param spec - The model string.
 * @returns True for ollama and custom, false otherwise or when the string does not parse.
 */
export function isLocalModel(spec: string): boolean {
  try {
    return LOCAL_PROVIDERS.has(parseModelSpec(spec).provider);
  } catch {
    return false;
  }
}

/**
 * Name of the provider behind a model string, for messages to users.
 * @param spec - The model string.
 * @returns The provider's display name, or "AI service" when the string does not parse.
 */
export function providerLabel(spec: string): string {
  try {
    return PROVIDERS[parseModelSpec(spec).provider]!.label;
  } catch {
    return "AI service";
  }
}

/**
 * Check a model string parses and its provider's settings are present, so a typo or missing
 * key stops the bot at startup rather than failing every message.
 * @param spec - The model string.
 * @param purpose - What the model is for, named in the error, e.g. "AI_MODEL".
 * @param kind - "embed" also checks the provider has embedding models.
 * @throws {Error} If the string is malformed, a required variable is unset, or an embedding
 *   model was asked of a provider without any.
 */
export function checkModelConfig(
  spec: string,
  purpose: string,
  kind: "chat" | "embed" = "chat",
): void {
  const { provider } = parseModelSpec(spec);
  const missing = PROVIDERS[provider]!.requires.filter((name) => !getOptional(name));
  if (missing.length) {
    throw new Error(
      `Missing required environment variable: ${missing.join(", ")} (${purpose}=${spec})`,
    );
  }
  // Building a provider makes no request, so this only checks the shape
  if (kind === "embed") createResolver(fetch).embeddingModel(spec);
}

/**
 * Build every provider lazily over one fetch, so a provider is constructed only when a model
 * string first names it.
 * @param fetch - Fetch used for every request, normally with the per-try timeout.
 * @returns A resolver from model strings to chat and embedding models.
 */
export function createResolver(fetch: typeof globalThis.fetch): {
  chatModel(spec: string): LanguageModel;
  embeddingModel(spec: string): EmbeddingModel;
} {
  const built = new Map<string, ProviderModels>();
  const providerFor = (provider: string): ProviderModels => {
    let models = built.get(provider);
    if (!models) {
      models = PROVIDERS[provider]!.create(fetch);
      built.set(provider, models);
    }
    return models;
  };
  return {
    chatModel(spec) {
      const { provider, modelId } = parseModelSpec(spec);
      return providerFor(provider).chat(modelId);
    },
    embeddingModel(spec) {
      const { provider, modelId } = parseModelSpec(spec);
      const models = providerFor(provider);
      if (!models.embed) {
        throw new Error(
          `${PROVIDERS[provider]!.label} has no embedding models; choose another provider for "${spec}"`,
        );
      }
      return models.embed(modelId);
    },
  };
}
