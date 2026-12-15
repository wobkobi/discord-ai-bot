// src/utils/owner.ts
// Who the bot owner is, for the commands only the owner (or a server admin) may run.

import { getOptional } from "@/utils/env";
import logger from "@/utils/logger";

let warned = false;

/**
 * The owner's user ID. Read on each call rather than at import, so a command module loads
 * even when OWNER_ID is unset.
 * @returns The ID, or "" when OWNER_ID is unset (warned once).
 */
function ownerId(): string {
  const id = getOptional("OWNER_ID").trim();
  if (!id && !warned) {
    warned = true;
    logger.warn("[owner] OWNER_ID not configured; owner-only commands will refuse every user.");
  }
  return id;
}

/**
 * Whether an owner is set at all, so a command can say so instead of refusing everyone.
 * @returns True when OWNER_ID is set.
 */
export function ownerConfigured(): boolean {
  return ownerId() !== "";
}

/**
 * Whether a user is the bot owner.
 * @param userId - The user to test.
 * @returns True for the owner; always false when OWNER_ID is unset.
 */
export function isOwner(userId: string): boolean {
  const id = ownerId();
  return id !== "" && id === userId;
}
