// src/types/persona.ts
// Shape of persona configuration loaded from JSON

/** Post-processing applied to persona-mode replies, outside code, to match the clone's typing. */
export interface StyleRules {
  /** Lowercase all prose; URLs and Discord tokens are left alone. */
  lowercase?: boolean;
  /** Drop a single full stop at the end of each line ("..." is kept). */
  stripTrailingPeriod?: boolean;
  /** Turn em and en dashes into ", ". */
  stripDashes?: boolean;
  /** Drop commas (not those between digits, as in "1,000"). */
  stripCommas?: boolean;
  /** Turn curly quotes and apostrophes into straight ones. */
  straightQuotes?: boolean;
}

/**
 * What the person did when insulted: insulted them back, shrugged it off, showed it hurt,
 * apologised or agreed, or said nothing.
 */
export type InsultReaction = "hitBack" | "brushOff" | "hurt" | "concede" | "ignore";

/** Every reaction, in the order they are listed to the models. */
export const INSULT_REACTIONS: readonly InsultReaction[] = [
  "hitBack",
  "brushOff",
  "hurt",
  "concede",
  "ignore",
];

/** Measured insult reactions, from the builder's pass over the whole export. */
export interface InsultReactions {
  /** Insults counted. */
  n: number;
  /** Share of each reaction, summing to 1. */
  shares: Record<InsultReaction, number>;
  /** The same for death wishes ("kys") alone, when there were enough to measure. */
  kys?: { n: number; shares: Record<InsultReaction, number> };
  /** Of the insults with a slur that they answered, the share answered with a slur back. */
  slurBack?: { n: number; share: number };
}

export interface PersonaConfig {
  cloneUserId: string;
  baseDescription: string;
  /** Display name of the cloned user, used in style samples; the bot's name when absent. */
  name?: string;
  /** Example bank path, relative to the persona file; persona-examples.json beside it when absent. */
  examplesFile?: string;
  /** Reply post-processing; none when absent. */
  styleRules?: StyleRules;
  /** Free text naming what to exaggerate on top of the real voice; a faithful clone when absent. */
  caricature?: string;
  /** How they react to an insult, measured; the bot rolls a reaction at these rates. */
  insultReactions?: InsultReactions;
}
