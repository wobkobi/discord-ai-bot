// How often a person calls someone by name in their replies to someone, measured over every reply
// like the typing stats. Pure, so the smoke test runs it on a fixture.

import type { ExampleExchange } from "@/types/exampleBank";
import type { NameAddress } from "@/types/persona";
import type { DceExport } from "@/utils/dceExchanges";
import { addressesByName } from "@/utils/nameAddress";

/**
 * Every known name of everyone in the chat but the person, by lower-cased username: their
 * username and every nickname they posted under, plus any names the people list holds for them.
 * @param exports - Parsed exports.
 * @param targetId - The person's user ID, left out.
 * @param listed - Names from the people list, by user ID.
 * @returns Names by lower-cased username.
 */
export function participantNames(
  exports: readonly DceExport[],
  targetId: string,
  listed: ReadonlyMap<string, readonly string[]> = new Map(),
): Map<string, string[]> {
  const byId = new Map<string, { username: string; names: Set<string> }>();
  for (const m of exports.flatMap((e) => e.messages)) {
    if (m.author.id === targetId || m.author.isBot) continue;
    const entry = byId.get(m.author.id) ?? { username: m.author.name, names: new Set<string>() };
    entry.names.add(m.author.name);
    if (m.author.nickname?.trim()) entry.names.add(m.author.nickname.trim());
    byId.set(m.author.id, entry);
  }
  const out = new Map<string, string[]>();
  for (const [id, { username, names }] of byId) {
    out.set(username.toLowerCase(), [...names, ...(listed.get(id) ?? [])]);
  }
  return out;
}

/**
 * Share of the replies that call the person they answer by name, by {@link addressesByName}:
 * a name of whoever spoke last, set off by a comma or opening or closing a line. Naming anyone
 * else is left out, since the bot's own tally only sees the person it answers and the two
 * have to count the same thing. Only replies with someone to name count, both above and below
 * the line: the last line before them is someone else's.
 * @param exchanges - Every reply of theirs, with the lines before it.
 * @param names - From {@link participantNames}.
 * @param selfName - The person's own username, whose lines give nobody to name.
 * @returns The share, or undefined when no reply has someone to name.
 */
export function measureNameAddress(
  exchanges: readonly ExampleExchange[],
  names: ReadonlyMap<string, readonly string[]>,
  selfName: string,
): NameAddress | undefined {
  const self = selfName.toLowerCase();
  const answering = exchanges.filter((ex) => {
    const speaker = ex.context.at(-1)?.name.toLowerCase();
    return speaker !== undefined && speaker !== self;
  });
  if (!answering.length) return undefined;
  const named = answering.filter((ex) => {
    const theirs = names.get(ex.context.at(-1)!.name.toLowerCase()) ?? [];
    return addressesByName(ex.reply, theirs, theirs);
  }).length;
  return { replies: answering.length, share: named / answering.length };
}
