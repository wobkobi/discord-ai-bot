// Who each person in the chat is to the model, decided by user ID. Shared by the live controller
// and the training-set builder, so a fine-tune is named the same way live as in its training.

import { labelOf } from "@/services/peopleService";
import { userLabel } from "@/services/promptFormat";

/** Whose lines read as the bot's own. */
export interface SpeakerContext {
  /** The bot's user ID; in a training record, the cloned person's. */
  botId: string;
  /**
   * The cloned person's user ID, whose own lines read as "You" too, as they did in every
   * training record. Set in finetune mode only.
   */
  cloneId?: string;
  /** The user ID of whoever is being answered. */
  answeringId?: string;
}

/**
 * The speaker label for one line of channel history. When the cloned person is the one being
 * answered their lines keep their name, or "You" would be talking to itself.
 * @param authorId - The line's author ID.
 * @param username - Their current username, used until they have a label.
 * @param ctx - Whose lines read as the bot's own.
 * @returns "You", or the person's label.
 */
export function historySpeaker(authorId: string, username: string, ctx: SpeakerContext): string {
  if (authorId === ctx.botId) return "You";
  if (ctx.cloneId && authorId === ctx.cloneId && ctx.answeringId !== ctx.cloneId) return "You";
  return userLabel(labelOf(authorId, username));
}
