// src/utils/version.ts
// What this process is, for the boot log. A restart that quietly kept the previous image
// looks identical to one that pulled a new build, so the answer has to be in the logs.

import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";

/** Levels to climb looking for package.json before giving up. */
const MAX_CLIMB = 4;

/**
 * Find the version in the nearest package.json at or above a directory. Climbs rather than
 * taking a fixed relative path because this module sits at a different depth once compiled
 * (`src/utils/` under tsx, `build/utils/` in the image).
 * @param startDir - Directory to start climbing from.
 * @returns The version, or undefined when no package.json has one.
 */
export function findVersion(startDir: string): string | undefined {
  let dir = startDir;
  for (let i = 0; i <= MAX_CLIMB; i++) {
    const candidate = path.join(dir, "package.json");
    if (fs.existsSync(candidate)) {
      try {
        const parsed = JSON.parse(fs.readFileSync(candidate, "utf-8")) as { version?: unknown };
        if (typeof parsed.version === "string" && parsed.version) return parsed.version;
      } catch {
        // An unreadable package.json is not worth failing a boot over; keep climbing
      }
    }
    const parent = path.dirname(dir);
    if (parent === dir) break;
    dir = parent;
  }
  return undefined;
}

/**
 * The running version, read from the package.json shipped beside the code.
 * @returns The version, or "unknown" when it cannot be read.
 */
export function botVersion(): string {
  return findVersion(path.dirname(fileURLToPath(import.meta.url))) ?? "unknown";
}

/**
 * Shorten a commit hash the way git and GitHub show one, so it can be read against the
 * commit list by eye.
 * @param sha - The full hash the image build baked in.
 * @returns The 7-character form, or undefined when there is nothing usable.
 */
export function shortCommit(sha: string | undefined): string | undefined {
  const trimmed = sha?.trim();
  if (!trimmed || !/^[0-9a-f]{7,40}$/i.test(trimmed)) return undefined;
  return trimmed.slice(0, 7);
}
