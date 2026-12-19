// src/services/peopleService.ts
// data/people.json: everyone the bot has seen, keyed by Discord user ID, with what friends call
// them. `label` is the one name the model knows a person by: set when they are first seen (or
// seeded from the chat exports, so a fine-tune sees the names it trained on) and never changed
// by the bot, so a rename doesn't turn them into a stranger. The bot keeps `username` and
// `nickname` current; `names` (real names, what friends call them) and the optional `about` (who
// they are to the group) are filled in by hand and never touched by the bot:
//   { "123456789012345678": { "label": "sam_99", "username": "sam_99", "nickname": "Sammy",
//     "names": ["Sam"], "about": "emma's brother; the group calls him the landlord" } }

import { DATA_DIR } from "@/config/paths";
import { ensureDir, withKeyLock, writeFileAtomic } from "@/utils/fileUtils";
import logger from "@/utils/logger";
import type { GuildMember, User } from "discord.js";
import { readFileSync, statSync } from "fs";
import { readFile } from "fs/promises";
import { dirname, join } from "path";

export const PEOPLE_FILE = join(DATA_DIR, "people.json");

const FILE_COMMENT =
  "Kept up to date by the bot: it adds people as it sees them and refreshes username and " +
  "nickname. label is the name the bot calls them by; it is set once and kept through renames. " +
  "Fill in names with what friends call each person (real names included), and " +
  "optionally about with who they are to the group (a partner, what friends call them as a " +
  "couple); the bot never changes either.";

// Sightings are batched so a busy channel costs one write every few seconds, not one per message
const FLUSH_DELAY_MS = 5_000;

export interface Person {
  /** The fixed name the model knows them by; see {@link labelOf}. */
  label?: string;
  username?: string;
  /** What the server shows, when it differs from the username. */
  nickname?: string;
  names: string[];
  /** Hand-written note on who they are to the group, shown to the model beside their names. */
  about?: string;
}

/**
 * One look at a person. `nickname` is undefined when no server member was available (a DM),
 * which leaves the stored nickname alone; null means they have no nickname, which clears it.
 */
export interface Sighting {
  id: string;
  username: string;
  nickname?: string | null;
}

/**
 * Check a parsed people file. Bad entries are skipped with a warning rather than thrown,
 * since a typo in one entry should not stop the bot.
 * @param raw - Parsed JSON.
 * @param file - Path named in warnings.
 * @returns Each person by user ID.
 */
export function parsePeople(raw: unknown, file: string): Map<string, Person> {
  const people = new Map<string, Person>();
  if (typeof raw !== "object" || raw === null || Array.isArray(raw)) {
    logger.warn(`[peopleService] ${file} is not an object of user ID > person; ignoring it`);
    return people;
  }
  for (const [id, value] of Object.entries(raw)) {
    if (id === "comment") continue;
    if (!/^\d+$/.test(id) || typeof value !== "object" || value === null || Array.isArray(value)) {
      logger.warn(`[peopleService] ${file}: skipping "${id}" (needs a user ID and an object)`);
      continue;
    }
    const entry = value as Record<string, unknown>;
    // A lone string is the likely hand edit for one name, so it counts as a list of one
    const listed = typeof entry.names === "string" ? [entry.names] : entry.names;
    const names = (Array.isArray(listed) ? listed : [])
      .filter((n): n is string => typeof n === "string")
      .map((n) => n.trim())
      .filter(Boolean);
    const text = (v: unknown): string | undefined =>
      typeof v === "string" && v.trim() ? v.trim() : undefined;
    const about = text(entry.about);
    const label = text(entry.label);
    people.set(id, {
      ...(label ? { label } : {}),
      username: text(entry.username),
      nickname: text(entry.nickname),
      names,
      ...(about ? { about } : {}),
    });
  }
  return people;
}

let cached: { file: string; mtimeMs: number; people: Map<string, Person> } | null = null;

/**
 * The people list, reread whenever the file changes, so hand edits apply without a restart.
 * @param file - Path to read; {@link PEOPLE_FILE} by default.
 * @returns Each person by user ID; empty when the file is absent or unreadable.
 */
export function loadPeople(file = PEOPLE_FILE): Map<string, Person> {
  let mtimeMs: number;
  try {
    mtimeMs = statSync(file).mtimeMs;
  } catch {
    if (cached?.file === file) cached = null;
    return new Map();
  }
  if (cached?.file === file && cached.mtimeMs === mtimeMs) return cached.people;
  let people = new Map<string, Person>();
  try {
    people = parsePeople(JSON.parse(readFileSync(file, "utf-8")), file);
    logger.debug(`👥 People list loaded: ${people.size} from ${file}`);
  } catch (err) {
    logger.warn(`[peopleService] Could not read ${file}; ignoring it:`, err);
  }
  cached = { file, mtimeMs, people };
  return people;
}

/**
 * A person's Discord username as last seen, kept current from their messages and mentions.
 * @param userId - Discord user ID.
 * @param file - Path to read; {@link PEOPLE_FILE} by default.
 * @returns The username, or undefined when they aren't in the list yet.
 */
export function usernameOf(userId: string, file = PEOPLE_FILE): string | undefined {
  return loadPeople(file).get(userId)?.username;
}

/**
 * The name the model knows someone by, keyed by user ID so a rename never changes it. Every
 * speaker label, `@` mention and turn name goes through this.
 * @param userId - Discord user ID.
 * @param fallback - Their current username, used until they have a label.
 * @param file - People file; {@link PEOPLE_FILE} by default.
 * @returns Their label, or the fallback.
 */
export function labelOf(userId: string, fallback: string, file = PEOPLE_FILE): string {
  return loadPeople(file).get(userId)?.label ?? fallback;
}

/**
 * What friends call one person.
 * @param userId - Discord user ID.
 * @returns Their names from the people list, or none.
 */
export function namesFor(userId: string): string[] {
  return loadPeople().get(userId)?.names ?? [];
}

/**
 * The hand-written note on who someone is to the group, if the people list has one.
 * @param userId - Discord user ID.
 * @returns The note, or undefined.
 */
export function aboutFor(userId: string): string | undefined {
  return loadPeople().get(userId)?.about;
}

/**
 * People from the list whose name appears in some text, so the model can tie "emma said"
 * to the right person even when Emma isn't in the conversation. A name matches as a whole
 * word, ignoring case; letters and digits on either side (including accented ones) rule a
 * match out, so "Sam" doesn't match "Samuel" or "salsam".
 * @param text - Text the model will see.
 * @param file - People file; {@link PEOPLE_FILE} by default.
 * @returns User IDs, in list order.
 */
export function peopleNamedIn(text: string, file = PEOPLE_FILE): string[] {
  const ids: string[] = [];
  for (const [id, { names }] of loadPeople(file)) {
    const named = names.some((name) => {
      const escaped = name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      return new RegExp(`(?<![\\p{L}\\p{N}])${escaped}(?![\\p{L}\\p{N}])`, "iu").test(text);
    });
    if (named) ids.push(id);
  }
  return ids;
}

/**
 * A sighting of a Discord user, with the server nickname when a member is at hand.
 * @param user - The user.
 * @param member - Their member object in the current server, if any.
 * @returns The sighting to pass to {@link notePeople}.
 */
export function sightingOf(user: User, member?: GuildMember | null): Sighting {
  const shown = member?.displayName;
  return {
    id: user.id,
    username: user.username,
    nickname: member ? (shown && shown !== user.username ? shown : null) : undefined,
  };
}

/**
 * Whether a sighting would change the stored entry.
 * @param person - Stored entry, if any.
 * @param seen - The sighting.
 * @returns True when the entry is missing, has no label yet, or its username or nickname is out
 *   of date.
 */
function isNews(person: Person | undefined, seen: Sighting): boolean {
  if (!person?.label) return true;
  if (person.username !== seen.username) return true;
  return seen.nickname !== undefined && (person.nickname ?? null) !== seen.nickname;
}

const pending = new Map<string, Map<string, Sighting>>();
const timers = new Map<string, NodeJS.Timeout>();

/**
 * Record people the bot has seen. Anyone new or renamed is queued and written to the
 * people file a few seconds later; sightings that change nothing cost no write.
 * @param sightings - People seen; bots should already be left out.
 * @param file - People file; {@link PEOPLE_FILE} by default.
 */
export function notePeople(sightings: Sighting[], file = PEOPLE_FILE): void {
  const people = loadPeople(file);
  const queue = pending.get(file) ?? new Map<string, Sighting>();
  for (const seen of sightings) {
    if (!/^\d+$/.test(seen.id) || !seen.username) continue;
    if (!isNews(people.get(seen.id), seen) && !queue.has(seen.id)) continue;
    const earlier = queue.get(seen.id);
    // A later DM sighting knows no nickname; keep the one an earlier server sighting found
    // (null means "no nickname" and must survive, so ?? would be wrong here)
    const nickname = seen.nickname === undefined ? earlier?.nickname : seen.nickname;
    queue.set(seen.id, { ...seen, nickname });
  }
  if (!queue.size) return;
  pending.set(file, queue);
  if (timers.has(file)) return;
  const timer = setTimeout(() => {
    timers.delete(file);
    void flushPeople(file).catch((err: unknown) => {
      logger.warn(`[peopleService] Could not update ${file}:`, err);
    });
  }, FLUSH_DELAY_MS);
  timer.unref();
  timers.set(file, timer);
}

/**
 * Write queued sightings into the people file now. The file is reread inside the lock and
 * only `username` and `nickname` are changed (plus `label` when an entry has none), so hand
 * edits (names, extra fields, key order) made while the bot runs survive. An unparseable file
 * is left alone rather than overwritten.
 * @param file - People file; {@link PEOPLE_FILE} by default.
 * @returns How many people were added.
 */
export function flushPeople(file = PEOPLE_FILE): Promise<number> {
  const timer = timers.get(file);
  if (timer) clearTimeout(timer);
  timers.delete(file);
  const queue = pending.get(file);
  pending.delete(file);
  if (!queue?.size) return Promise.resolve(0);
  return withKeyLock(`file:${file}`, async () => {
    let raw: Record<string, unknown> = { comment: FILE_COMMENT };
    let before = "";
    try {
      before = await readFile(file, "utf-8");
    } catch {
      // No file yet: it gets created with the comment explaining it
    }
    if (before) {
      let parsed: unknown;
      try {
        parsed = JSON.parse(before);
      } catch {
        logger.warn(`[peopleService] ${file} is not valid JSON; not updating it until fixed`);
        return 0;
      }
      if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
        logger.warn(`[peopleService] ${file} is not an object; not updating it until fixed`);
        return 0;
      }
      raw = parsed as Record<string, unknown>;
    }
    let added = 0;
    for (const seen of queue.values()) {
      const current = raw[seen.id];
      if (current !== undefined && (typeof current !== "object" || current === null)) continue;
      if (Array.isArray(current)) continue;
      const entry = (current ?? {}) as Record<string, unknown>;
      if (current === undefined) added++;
      // Set once: a rename later updates username but leaves the label alone
      if (typeof entry.label !== "string" || !entry.label.trim()) entry.label = seen.username;
      entry.username = seen.username;
      if (seen.nickname) entry.nickname = seen.nickname;
      else if (seen.nickname === null) delete entry.nickname;
      if (!Array.isArray(entry.names) && typeof entry.names !== "string") entry.names = [];
      // Keep a predictable field order on new entries: label, username, nickname, names
      raw[seen.id] =
        current === undefined
          ? {
              label: entry.label,
              username: entry.username,
              nickname: entry.nickname,
              names: entry.names,
            }
          : entry;
    }
    const after = `${JSON.stringify(raw, null, 2)}\n`;
    if (after === before) return 0;
    await ensureDir(dirname(file));
    await writeFileAtomic(file, after);
    if (added) logger.info(`👥 Added ${added} new ${added === 1 ? "person" : "people"} to ${file}`);
    return added;
  });
}
