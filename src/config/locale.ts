// src/config/locale.ts
// BOT_LOCALE: the language and region replies are written for, as a BCP 47 tag ("en-NZ").

import { getOptional } from "@/utils/env";

/**
 * Read BOT_LOCALE afresh on every call, so it can be exercised with different values.
 * Canonicalised, so "en-nz" becomes "en-NZ".
 * @returns The locale tag, or undefined when unset (the model's default).
 * @throws {Error} When BOT_LOCALE is not a valid language tag (such as "en_NZ").
 */
export function botLocale(): string | undefined {
  const raw = getOptional("BOT_LOCALE").trim();
  if (!raw) return undefined;
  try {
    return Intl.getCanonicalLocales(raw)[0];
  } catch {
    throw new Error(`BOT_LOCALE is "${raw}"; it must be a language tag such as en-NZ`);
  }
}
