// scripts/lib/modelSpend.ts
// What a script's tokens cost, split by provider, so a run shows which account's credit it drew
// on. It imports types only, so the audit's summary can load it without the bot's services.

import type { AiClient } from "@/services/ai/client";

/** Tokens sent and received. */
export interface TokenCount {
  input: number;
  output: number;
}

/**
 * US dollars per million tokens in and out, by model string. A model missing here has no known
 * price: its tokens are still shown and it is named beside the provider's cost.
 */
export const MODEL_PRICES: Readonly<Record<string, TokenCount>> = {
  "openai:gpt-6-luna": { input: 0.1, output: 0.5 },
  "anthropic:claude-haiku-5-5": { input: 0.1, output: 0.5 },
  "anthropic:claude-sonnet-5-5": { input: 2, output: 10 },
  "anthropic:claude-opus-5-5": { input: 4, output: 20 },
  "anthropic:claude-fable-5-2": { input: 8, output: 40 },
};

/** One provider's share of a round. */
export interface ProviderSpend {
  provider: string;
  input: number;
  output: number;
  /** Cost of the models with a known price. */
  dollars: number;
  /** Models used with no entry in {@link MODEL_PRICES}, left out of `dollars`. */
  unpriced: string[];
}

/**
 * Cost of some tokens at {@link MODEL_PRICES}.
 * @param model - Model string the tokens went through.
 * @param input - Input tokens.
 * @param output - Output tokens.
 * @returns US dollars, or null when the model has no known price.
 */
export function spendUsd(model: string, input: number, output: number): number | null {
  const price = MODEL_PRICES[model];
  return price ? (input * price.input + output * price.output) / 1e6 : null;
}

/**
 * {@link spendUsd} as printed text, naming a model with no known price in place of a figure.
 * @param model - Model string the tokens went through.
 * @param input - Input tokens.
 * @param output - Output tokens.
 * @param digits - Decimal places.
 * @returns e.g. "about US$0.0123", or "no price known for some:model".
 */
export function costText(model: string, input: number, output: number, digits = 4): string {
  const usd = spendUsd(model, input, output);
  return usd === null ? `no price known for ${model}` : `about US$${usd.toFixed(digits)}`;
}

/**
 * Add one token tally into another, model by model.
 * @param into - The tally to grow.
 * @param from - Tokens per model string to add.
 */
export function addTokens(
  into: Record<string, TokenCount>,
  from: Readonly<Record<string, TokenCount>>,
): void {
  for (const [model, t] of Object.entries(from)) {
    const sum = (into[model] ??= { input: 0, output: 0 });
    sum.input += t.input;
    sum.output += t.output;
  }
}

/**
 * Wrap a client so every chat call's tokens are added to `tally` under the model it went to.
 * Embedding calls pass through uncounted: the client reports no tokens for them.
 * @param ai - Client to wrap.
 * @param tally - Tokens per model string, grown in place.
 * @returns The counting client.
 */
export function countingClient(ai: AiClient, tally: Record<string, TokenCount>): AiClient {
  return {
    complete: async (req) => {
      const res = await ai.complete(req);
      addTokens(tally, {
        [req.model]: { input: res.usage.input ?? 0, output: res.usage.output ?? 0 },
      });
      return res;
    },
    embed: (req) => ai.embed(req),
  };
}

/**
 * Dollars spent so far across a tally, models with no known price counted as nothing.
 * @param tally - Tokens per model string.
 * @returns US dollars.
 */
export function tallyUsd(tally: Readonly<Record<string, TokenCount>>): number {
  return Object.entries(tally).reduce(
    (sum, [model, t]) => sum + (spendUsd(model, t.input, t.output) ?? 0),
    0,
  );
}

/**
 * Wrap a counting client so a chat call is refused once the tally reaches `maxUsd`. The call
 * that crosses the cap still completes, so a run can end slightly over it.
 * @param ai - Client whose calls are already counted into `tally`.
 * @param tally - Tokens per model string.
 * @param maxUsd - Dollars after which no new call starts.
 * @returns The capped client.
 */
export function cappedClient(
  ai: AiClient,
  tally: Readonly<Record<string, TokenCount>>,
  maxUsd: number,
): AiClient {
  return {
    complete: (req) =>
      tallyUsd(tally) >= maxUsd
        ? Promise.reject(new Error(`Spend cap of US$${maxUsd} reached`))
        : ai.complete(req),
    embed: (req) => ai.embed(req),
  };
}

/**
 * Total tokens per provider with their cost at {@link MODEL_PRICES}. The provider is the model
 * string up to its first colon, as the bot's own model strings are split.
 * @param byModel - Tokens per model string.
 * @returns One entry per provider, in name order.
 */
export function providerSpend(byModel: Readonly<Record<string, TokenCount>>): ProviderSpend[] {
  const out = new Map<string, ProviderSpend>();
  for (const [model, t] of Object.entries(byModel)) {
    const at = model.indexOf(":");
    const provider = at > 0 ? model.slice(0, at).toLowerCase() : model;
    const p = out.get(provider) ?? { provider, input: 0, output: 0, dollars: 0, unpriced: [] };
    const usd = spendUsd(model, t.input, t.output);
    p.input += t.input;
    p.output += t.output;
    if (usd === null) p.unpriced.push(model);
    else p.dollars += usd;
    out.set(provider, p);
  }
  return [...out.values()].sort((a, b) => a.provider.localeCompare(b.provider));
}

/**
 * One printed line per provider: tokens in and out, then the cost, or the models it has no
 * price for.
 * @param byModel - Tokens per model string.
 * @returns The lines, empty when nothing was spent.
 */
export function spendLines(byModel: Readonly<Record<string, TokenCount>>): string[] {
  return providerSpend(byModel).map((p) => {
    const priced = p.dollars > 0 || !p.unpriced.length ? `about $${p.dollars.toFixed(2)}` : "";
    const unpriced = p.unpriced.length ? `no price known for ${p.unpriced.join(", ")}` : "";
    const cost = [priced, unpriced].filter(Boolean).join(", ");
    return `  ${p.provider}: ${p.input.toLocaleString()} in, ${p.output.toLocaleString()} out, ${cost}`;
  });
}
