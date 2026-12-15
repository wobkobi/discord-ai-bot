// src/services/mediaPrompts.ts
// Prompt lines for GIFs, reactions, custom emotes and stickers. With the persona's measured
// media rates each says how often the real person sends one ("about 1 in N of your replies");
// without them the fixed wording stands. Labels from media-labels.json go beside each name.

import type { MediaLabels } from "@/services/mediaLabels";
import { withLabel } from "@/services/mediaLabels";
import {
  isMediaHabit,
  isMediaOccasional,
  type MediaCount,
  type MediaRates,
  type MediaUse,
} from "@/types/persona";

/** GIF instructions, included only when a GIPHY key or the person's GIF library can resolve them. */
export const GIF_GUIDE =
  "To add a GIF, write [GIF: 2-4 keywords] on its own line at the end, e.g. [GIF: happy dance]. It is replaced with a real GIF. At most one per reply; most replies should have none. Never write GIF links or URLs yourself.";

/** How to react: a reaction stands in for a reply, as a person reacts or answers, not both. */
const REACTION_HOW =
  "To react to the latest message in place of a reply, write only [REACT: x], where x is one standard emoji typed as the character itself and not as a :shortcode:, or one :name: from the custom emotes on this server when it lists any. It is added as a reaction and nothing else is sent. You react or you send something, never both: words, a GIF or a sticker with a reaction lose the reaction. A question, or anything that needs an answer, gets words.";

/** How the model reacts to the message it is answering, the way a person would. */
export const REACTION_PROMPT = `${REACTION_HOW} Most replies are words.`;

/**
 * A measured rate as the model reads it.
 * @param count - Uses and days used.
 * @param rates - The measured rates, for the replies counted and the active days.
 * @returns "about 1 in N", or null when it isn't a habit ({@link isMediaHabit}).
 */
export function rateText(count: MediaCount, rates: MediaRates): string | null {
  if (!isMediaHabit(count, rates.activeDays) || rates.replies <= 0) return null;
  return `about 1 in ${Math.max(1, Math.round(rates.replies / count.uses))}`;
}

/**
 * Usual items with their rates, such as ":pog2: (frog with open mouth) about 1 in 40".
 * @param items - Measured uses, most used first.
 * @param rates - The measured rates.
 * @param show - Name as written in the prompt, with any label.
 * @returns The list, or "" when none is a habit.
 */
function usualList(
  items: readonly MediaUse[],
  rates: MediaRates,
  show: (name: string) => string,
): string {
  return items
    .flatMap((u) => {
      const rate = rateText(u, rates);
      return rate ? [`${show(u.name)} ${rate}`] : [];
    })
    .join(", ");
}

/**
 * Items they've used now and then ({@link isMediaOccasional}), named without a rate.
 * @param items - Measured uses.
 * @param rates - The measured rates, for the active days.
 * @param show - Name as written in the prompt, with any label.
 * @returns The list, or "" when there are none.
 */
function occasionalList(
  items: readonly MediaUse[],
  rates: MediaRates,
  show: (name: string) => string,
): string {
  return items
    .filter((u) => isMediaOccasional(u, rates.activeDays))
    .map((u) => show(u.name))
    .join(", ");
}

/**
 * The sentence after a usual list naming their occasional ones, or "" when there are none.
 * @param kind - Plural noun, such as "stickers".
 * @param list - From {@link occasionalList}.
 * @returns The sentence, with a leading space.
 */
function nowAndThen(kind: string, list: string): string {
  return list ? ` ${kind} you've used now and then, only when one fits the moment: ${list}.` : "";
}

/**
 * The GIF line for the static prompt.
 * @param rates - Measured media rates, in persona mode only.
 * @returns The line.
 */
export function gifGuide(rates?: MediaRates): string {
  if (!rates) return GIF_GUIDE;
  const rate = rateText(rates.gif, rates);
  const often = rate
    ? `At most one per reply, in ${rate} of your replies; the rest have none.`
    : "At most one per reply, and you send one rarely or never, so almost every reply has none.";
  return `To add a GIF, write [GIF: 2-4 keywords] on its own line at the end, e.g. [GIF: happy dance]. It is replaced with a real GIF. ${often} Never write GIF links or URLs yourself.`;
}

/**
 * The reaction line, sent on an interjection only. Custom reactions the server no longer has are
 * left out, as they can't be added. When the plan decides whether it reacts, no rate is given.
 * @param rates - Measured media rates, in persona mode only.
 * @param emoteNames - The server's emote names.
 * @param labels - Emote labels, if loaded.
 * @param planned - True when the plan decides; the last system message then says when to react.
 * @returns The line.
 */
export function reactionPrompt(
  rates: MediaRates | undefined,
  emoteNames: readonly string[],
  labels?: MediaLabels | null,
  planned = false,
): string {
  if (!rates) return REACTION_PROMPT;
  const rate = rateText(rates.reactions, rates);
  const live = new Set(emoteNames.map((n) => n.toLowerCase()));
  const usable = rates.reactionEmoji.filter(
    (u) => !/^:.+:$/.test(u.name) || live.has(u.name.slice(1, -1).toLowerCase()),
  );
  const usual = usualList(usable, rates, (n) => withLabel(n, labels?.emotes));
  const others = nowAndThen(
    "Reactions",
    occasionalList(usable, rates, (n) => withLabel(n, labels?.emotes)),
  );
  const usualLine = usual ? ` Your usual reactions: ${usual}.` : "";
  if (planned) {
    return `${REACTION_HOW} React only when the last system message says this one is a reaction; otherwise write words.${usualLine}${others}`;
  }
  const often = rate
    ? `You react in ${rate} of your replies; the rest are words.${usualLine}${others}`
    : `You react rarely or never, so almost every reply is words.${others}`;
  return `${REACTION_HOW} ${often}`;
}

/**
 * The server's emote roster. With measured rates it defers to the persona's emote line, which
 * gives each usual emote its rate, instead of a flat cap.
 * @param names - Emote names to list, already capped.
 * @param rates - Measured media rates, in persona mode only.
 * @param labels - Emote labels, if loaded.
 * @returns The roster message.
 */
export function emoteRoster(
  names: readonly string[],
  rates?: MediaRates,
  labels?: MediaLabels | null,
): string {
  const often = !rates
    ? "Most replies need none; never more than one or two."
    : usualList(rates.emotes, rates, (n) => n) || occasionalList(rates.emotes, rates, (n) => n)
      ? "Use the emotes your emote list names the way it says; any other rarely or never."
      : "You use custom emotes rarely or never, so almost every reply has none.";
  return `Custom emotes on this server (write them as :name:):\n${names
    .map((n) => withLabel(n, labels?.emotes))
    .join(
      ", ",
    )}\nOnly these exist. Never invent a name or write a numeric ID; anything else is removed. ${often}`;
}

/**
 * The server's sticker roster, naming their usual stickers that the server still has.
 * @param names - Sticker names to list, already capped.
 * @param rates - Measured media rates, in persona mode only.
 * @param labels - Sticker labels, if loaded.
 * @returns The roster message.
 */
export function stickerRoster(
  names: readonly string[],
  rates?: MediaRates,
  labels?: MediaLabels | null,
): string {
  let often = "At most one per reply, and most replies should have none.";
  if (rates) {
    const rate = rateText(rates.sticker, rates);
    const live = new Set(names.map((n) => n.toLowerCase()));
    const mine = rates.stickers.filter((u) => live.has(u.name.toLowerCase()));
    const show = (n: string): string => withLabel(n, labels?.stickers);
    const usual = usualList(mine, rates, show);
    const others = nowAndThen("Stickers", occasionalList(mine, rates, show));
    often = rate
      ? `At most one per reply, in ${rate} of your replies.${usual ? ` Your usual stickers: ${usual}.` : ""}${others}`
      : `At most one per reply, and you send one rarely or never, so almost every reply has none.${others}`;
  }
  return `Stickers on this server:\n${names
    .map((n) => withLabel(n, labels?.stickers))
    .join(
      ", ",
    )}\nTo send one, write [STICKER: name] on its own line at the end; it is removed from the text and sent as the sticker. Only these exist. ${often}`;
}

/**
 * The persona's emote line for the static prompt: usual emotes with their measured rates, then occasional ones.
 * @param rates - Measured media rates.
 * @param cloneName - Name the clone goes by in the prompt.
 * @param labels - Emote labels, if loaded.
 * @returns The line.
 */
export function personaEmoteLine(
  rates: MediaRates,
  cloneName: string,
  labels?: MediaLabels | null,
): string {
  const show = (n: string): string => withLabel(`:${n}:`, labels?.emotes);
  const usual = usualList(rates.emotes, rates, show);
  const others = nowAndThen("Emotes", occasionalList(rates.emotes, rates, show));
  if (usual) {
    return `Your emote list, the custom emotes ${cloneName} types, measured over ${rates.replies} real replies: ${usual}.${others} Any other emote rarely or never.`;
  }
  return others
    ? `${cloneName} rarely types a custom emote, so almost every reply has none.${others}`
    : `${cloneName} rarely or never types a custom emote, so almost every reply has none.`;
}
