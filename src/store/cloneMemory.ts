// src/store/cloneMemory.ts
// Manages the clone memory store: logs interactions for the cloned user persona and persists
// them to disk.

import { GeneralMemoryEntry } from "@/types/memory";
import { loadCloneMemory, saveCloneMemory, withKeyLock } from "@/utils/fileUtils";
import logger from "@/utils/logger";
import { trimMemory } from "@/utils/trimMemory";

/** In-memory cache of clone memory entries, keyed by Discord user ID. */
export const cloneMemory = new Map<string, GeneralMemoryEntry[]>();

/**
 * Clears and initialises the in-memory clone memory cache.
 */
export function initialiseCloneMemory(): void {
  cloneMemory.clear();
  logger.info("🗂️ Clone memory cache cleared");
}

/**
 * Fill the cache for one user from disk if it holds nothing for them yet. The cache is
 * otherwise filled only when that user speaks, so without this the echo check would miss
 * their lines until the clone user's first message since startup. Runs under the same lock as
 * {@link updateCloneMemory} so a load cannot overwrite an entry appended meanwhile. A failed
 * read is logged and left uncached, so the next call tries again.
 * @param userId - Discord user ID whose clone memory to load.
 * @returns Promise that resolves once the cache holds the user's entries or the read failed.
 */
export async function ensureCloneMemoryLoaded(userId: string): Promise<void> {
  if (cloneMemory.has(userId)) return;
  try {
    await withKeyLock(`clone:${userId}`, async () => {
      if (!cloneMemory.has(userId)) cloneMemory.set(userId, await loadCloneMemory(userId));
    });
  } catch (err) {
    logger.error(`[cloneMemory] Failed to load memory for userId=${userId}:`, err);
  }
}

/**
 * Appends a new memory entry for the clone persona, trims to the size cap, updates the cache, and persists to disk.
 * The whole load-append-save runs under a per-user lock: without it, two calls for an
 * uncached user both load the same file and the second save drops the first entry.
 * @param userId - Discord user ID for which to update the clone memory.
 * @param entry - The memory entry to append, containing timestamp and content.
 * @returns Promise that resolves when the memory has been successfully updated.
 */
export async function updateCloneMemory(userId: string, entry: GeneralMemoryEntry): Promise<void> {
  try {
    await withKeyLock(`clone:${userId}`, async () => {
      const existing = cloneMemory.get(userId) ?? (await loadCloneMemory(userId));
      const trimmed = trimMemory(existing.concat(entry));
      cloneMemory.set(userId, trimmed);
      await saveCloneMemory(userId, trimmed);
    });
    logger.debug(`📥 Clone memory persisted for user ${userId}`);
  } catch (err) {
    logger.error(`[cloneMemory] Failed to update memory for userId=${userId}:`, err);
  }
}
