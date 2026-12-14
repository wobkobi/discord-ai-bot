// scripts/build-gifs.ts
// Builds a persona's GIF library from DiscordChatExporter JSON exports: every GIF link or GIF
// attachment the person sent, with keywords, the lines before it, how often and when they last
// sent it, and an embedding. Each URL is checked and dead ones dropped (Discord CDN attachment
// links are signed and expire, so most of those go). Writes persona-gifs.json into --out, which
// belongs beside persona-examples.json.
//
//   npx tsx scripts/build-gifs.ts --export <folder> --user <id|name> --out <folder>

import { getAiClient } from "@/services/ai/client";
import { checkModelConfig } from "@/services/ai/providers";
import type { ExampleLine } from "@/types/exampleBank";
import type { GifLibraryFile, StoredGif } from "@/types/gifLibrary";
import {
  CHAT_TYPES,
  RELAY_RE,
  cleanContent,
  resolveTarget,
  type DceExport,
  type DceMessage,
} from "@/utils/dceExchanges";
import { getOptional } from "@/utils/env";
import { gifUrlKey, slugToQuery } from "@/utils/gifResolver";
import {
  DEFAULT_EMBEDDING_DIMENSIONS,
  DEFAULT_EMBEDDING_MODEL,
  embedAll,
  readExports,
} from "./lib/exportFiles";

import { mkdirSync, writeFileSync } from "fs";
import path from "path";
import { parseArgs } from "util";

/** Lines kept before each GIF, matching the example bank's context. */
const MAX_CONTEXT = 3;
/** How far back a line still counts as what the GIF answered. */
const CONTEXT_WINDOW_MS = 10 * 60_000;
const MAX_CONTEXT_CHARS = 300;
/** Longest text kept as keywords when the GIF came with words of its own. */
const MAX_KEYWORD_CHARS = 100;
const CHECK_TIMEOUT_MS = 8_000;
const CHECK_CONCURRENCY = 8;

const { values: args } = parseArgs({
  options: {
    export: { type: "string" },
    user: { type: "string" },
    out: { type: "string" },
  },
});

/**
 * Links with any trailing punctuation or markdown cut off. Discord's `<url>` (no embed) and
 * `||url||` (spoiler) wrappers end in characters a GIF URL never does.
 */
const URL_RE = /https?:\/\/[^\s<>|]+/g;
const TRAILING_RE = /[)\].,!?*_~'"]+$/;
/** A markdown link, `[label](url)`; the export writes stickers this way. */
const MARKDOWN_LINK_RE = /\[([^\]]*)\]\((https?:\/\/[^)\s]+)\)/g;
/** Signed Discord CDN links last about a day; one expiring sooner than this is dropped. */
const MIN_SIGNED_LIFE_MS = 7 * 24 * 60 * 60_000;

/**
 * Whether a URL is a GIF the person could send again, and what kind.
 * @param url - A link from a message.
 * @returns "page" for a Tenor, Klipy or Giphy page (keywords in its slug), "media" for a direct
 *   GIF file, or null for anything else.
 */
function gifLinkKind(url: string): "page" | "media" | null {
  let u: URL;
  try {
    u = new URL(url);
  } catch {
    return null;
  }
  const host = u.hostname.toLowerCase().replace(/^www\./, "");
  const file = /\.(?:gif|webp)$/i.test(u.pathname);
  // Tenor pages may carry a locale segment: tenor.com/en-GB/view/...
  if (host === "tenor.com" && /^\/(?:[a-z]{2}(?:-[a-z]{2})?\/)?view\//i.test(u.pathname)) {
    return "page";
  }
  if ((host === "klipy.com" || host === "giphy.com") && u.pathname.startsWith("/gifs/")) {
    return "page";
  }
  if (host === "media.tenor.com" || host === "gif.fxtwitter.com" || host === "i.giphy.com") {
    return "media";
  }
  if (/^media\d*\.giphy\.com$/.test(host)) return "media";
  // Attachments only: server stickers also sit on the CDN, and the bot sends those as stickers
  const discord = host === "cdn.discordapp.com" || host === "media.discordapp.net";
  if (discord && file && u.pathname.startsWith("/attachments/")) return "media";
  return null;
}

/**
 * Keywords carried in a GIF page's slug. A Giphy slug ends in an alphanumeric ID rather than a
 * number, so that segment is dropped by hand; a slug that is only an ID has no keywords.
 * @param url - A page link.
 * @returns Space-separated keywords, possibly empty.
 */
function pageKeywords(url: string): string {
  const u = new URL(url);
  const slug = u.pathname.replace(/\/+$/, "").split("/").at(-1) ?? "";
  // Exact host or a subdomain, so a host such as notgiphy.com does not match
  const host = u.hostname.toLowerCase();
  if (host === "giphy.com" || host.endsWith(".giphy.com")) {
    const parts = slug.split("-");
    return parts.length > 1 ? slugToQuery(parts.slice(0, -1).join("-")) : "";
  }
  return slugToQuery(slug);
}

/** File names that say nothing about the GIF. */
const GENERIC_FILE_RE = /^(?:image|unknown|tenor|giphy|gif|video|ezgif|img|untitled)\d*$/i;

/**
 * Keywords from an attachment's file name, when it names something.
 * @param fileName - Attachment file name.
 * @returns Space-separated keywords, possibly empty.
 */
function fileKeywords(fileName: string): string {
  const stem = fileName.replace(/\.[^.]+$/, "");
  if (GENERIC_FILE_RE.test(stem.replace(/[-_ ]/g, ""))) return "";
  return slugToQuery(stem.replace(/[_ .]+/g, "-"));
}

/** One sending of one GIF. */
interface GifUse {
  url: string;
  keywords: string;
  context: ExampleLine[];
  at: number;
}

/** A chat message read in channel order, with a link bot's relay credited to the sharer. */
interface ChannelLine {
  message: DceMessage;
  authorId: string;
  name: string;
  isBot: boolean;
  text: string;
  at: number;
  /** True for a link bot's repost; its attachments are the bot's, not the person's. */
  relayed: boolean;
}

/**
 * Every GIF the person sent in one channel. Relays by a link-fixing bot (`from @Name`) count
 * as theirs when the name is one of theirs.
 * @param channel - One parsed export.
 * @param targetId - The person's user ID.
 * @param targetNames - Their usernames and nicknames, lower-cased.
 * @returns Each use, in channel order.
 */
function channelGifUses(
  channel: DceExport,
  targetId: string,
  targetNames: ReadonlySet<string>,
): GifUse[] {
  const lines: ChannelLine[] = channel.messages
    .filter((m) => CHAT_TYPES.has(m.type))
    .map((m) => {
      const text = cleanContent(m);
      const relay = m.author.isBot ? RELAY_RE.exec(text) : null;
      const base = { message: m, at: Date.parse(m.timestamp), relayed: false };
      if (relay && targetNames.has(relay[1]!.trim().toLowerCase())) {
        return {
          ...base,
          authorId: targetId,
          name: m.author.name,
          isBot: false,
          text: relay[2]!.trim(),
          relayed: true,
        };
      }
      return {
        ...base,
        authorId: m.author.id,
        name: m.author.name,
        isBot: m.author.isBot === true,
        text,
      };
    })
    .sort((a, b) => a.at - b.at);

  const uses: GifUse[] = [];
  lines.forEach((line, i) => {
    if (line.authorId !== targetId) return;
    const text = line.text.replace(MARKDOWN_LINK_RE, "$2");
    const links = (text.match(URL_RE) ?? []).map((u) => u.replace(TRAILING_RE, ""));
    const said = text.replace(URL_RE, " ").replace(/\s+/g, " ").trim().slice(0, MAX_KEYWORD_CHARS);
    const found: Array<{ url: string; keywords: string }> = [];
    for (const url of links) {
      const kind = gifLinkKind(url);
      if (kind) found.push({ url, keywords: (kind === "page" && pageKeywords(url)) || said });
    }
    if (!line.relayed) {
      for (const a of line.message.attachments ?? []) {
        // A --media export rewrites the URL to a local path, which gifLinkKind rejects
        if (/\.(?:gif|webp)$/i.test(a.fileName) && gifLinkKind(a.url) === "media") {
          found.push({ url: a.url, keywords: said || fileKeywords(a.fileName) });
        }
      }
    }
    if (!found.length) return;

    const context: ExampleLine[] = [];
    for (let j = i - 1; j >= 0 && context.length < MAX_CONTEXT; j--) {
      const prev = lines[j]!;
      if (line.at - prev.at > CONTEXT_WINDOW_MS) break;
      const said = prev.text.replace(MARKDOWN_LINK_RE, "$1").replace(URL_RE, "").trim();
      if (prev.isBot || !said) continue;
      // A cut through an emoji would leave half of it, which the embeddings API rejects
      const cut = said.slice(0, MAX_CONTEXT_CHARS).replace(/[\uD800-\uDBFF]$/, "");
      context.unshift({ name: prev.name, text: cut });
    }
    for (const gif of found) uses.push({ ...gif, context, at: line.at });
  });
  return uses;
}

/**
 * Fold uses of the same GIF into one entry. The newest use supplies the URL (a Discord CDN
 * link's signature is freshest there), keywords and context.
 * @param uses - Every use, any order.
 * @returns One entry per GIF without its vector, most used first.
 */
function mergeUses(uses: GifUse[]): Array<Omit<StoredGif, "vec">> {
  const byKey = new Map<string, GifUse[]>();
  for (const use of uses) {
    const key = gifUrlKey(use.url);
    const list = byKey.get(key);
    if (list) list.push(use);
    else byKey.set(key, [use]);
  }
  return [...byKey.values()]
    .map((all) => {
      const newest = [...all].sort((a, b) => b.at - a.at);
      return {
        url: newest[0]!.url,
        keywords: newest.find((u) => u.keywords)?.keywords ?? "",
        context: newest.find((u) => u.context.length)?.context ?? [],
        uses: all.length,
        lastUsed: new Date(newest[0]!.at).toISOString(),
      };
    })
    .sort((a, b) => b.uses - a.uses || b.lastUsed.localeCompare(a.lastUsed));
}

type Liveness = "live" | "dead" | "unverified";

/**
 * Check that a GIF URL still serves. HEAD first, then GET for hosts that refuse HEAD. Only a
 * definite answer (404, 410 or another plain 4xx, or an unknown host) counts as dead: Klipy
 * answers every scripted request 403, and a timeout says nothing, so those are kept. A signed
 * Discord CDN link (its `ex` parameter is the expiry, in hex seconds) that would die within
 * {@link MIN_SIGNED_LIFE_MS} counts as dead without a request, since the bot can't renew it.
 * @param url - GIF URL.
 * @returns What the check found.
 */
async function checkUrl(url: string): Promise<Liveness> {
  const expiry = new URL(url).searchParams.get("ex");
  if (expiry && parseInt(expiry, 16) * 1000 < Date.now() + MIN_SIGNED_LIFE_MS) return "dead";
  const attempt = async (method: "HEAD" | "GET"): Promise<number> => {
    const res = await fetch(url, {
      method,
      redirect: "follow",
      signal: AbortSignal.timeout(CHECK_TIMEOUT_MS),
    });
    await res.body?.cancel();
    return res.status;
  };
  try {
    let status = await attempt("HEAD");
    if (status === 405 || status === 501) status = await attempt("GET");
    if (status < 400) return "live";
    if ([401, 403, 429].includes(status) || status >= 500) return "unverified";
    return "dead";
  } catch (err) {
    const code = (err as { cause?: { code?: string } }).cause?.code;
    return code === "ENOTFOUND" ? "dead" : "unverified";
  }
}

/**
 * Check every GIF with a few requests in flight, logging the outcome per host.
 * @param gifs - Merged GIFs.
 * @returns The ones not found dead, in the same order.
 */
async function dropDead<T extends { url: string }>(gifs: T[]): Promise<T[]> {
  const results = new Array<Liveness>(gifs.length);
  let next = 0;
  const worker = async (): Promise<void> => {
    while (next < gifs.length) {
      const i = next++;
      results[i] = await checkUrl(gifs[i]!.url);
    }
  };
  await Promise.all(Array.from({ length: CHECK_CONCURRENCY }, worker));

  const byHost = new Map<string, Record<Liveness, number>>();
  gifs.forEach((g, i) => {
    const host = new URL(g.url).hostname.replace(/^www\./, "");
    const tally = byHost.get(host) ?? { live: 0, unverified: 0, dead: 0 };
    tally[results[i]!]++;
    byHost.set(host, tally);
  });
  console.log("\nURL checks by host (live / kept unverified / dropped dead):");
  for (const [host, t] of [...byHost].sort((a, b) => b[1].dead - a[1].dead)) {
    console.log(`  ${host}: ${t.live} / ${t.unverified} / ${t.dead}`);
  }
  return gifs.filter((_, i) => results[i] !== "dead");
}

/**
 * The text embedded for one GIF: its keywords, then the lines before it.
 * @param gif - The GIF.
 * @param gif.keywords - Its keywords.
 * @param gif.context - The lines before it.
 * @returns The text.
 */
function gifText(gif: { keywords: string; context: ExampleLine[] }): string {
  return [gif.keywords, ...gif.context.map((l) => `${l.name}: ${l.text}`)]
    .filter(Boolean)
    .join("\n");
}

void (async () => {
  if (!args.export || !args.user || !args.out) {
    console.error(
      "Usage: npx tsx scripts/build-gifs.ts --export <folder> --user <id|name> --out <folder>",
    );
    process.exit(1);
  }
  const exports = await readExports(args.export, { keepAttachments: true });
  const target = resolveTarget(exports, args.user);
  const targetNames = new Set<string>();
  for (const m of exports.flatMap((e) => e.messages)) {
    if (m.author.id !== target.id) continue;
    targetNames.add(m.author.name.toLowerCase());
    if (m.author.nickname?.trim()) targetNames.add(m.author.nickname.trim().toLowerCase());
  }

  // Same model and size as the example bank, so the bot can query both with one setting
  const embeddingModel = getOptional("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL);
  const requested = Number(
    getOptional("EMBEDDING_DIMENSIONS", String(DEFAULT_EMBEDDING_DIMENSIONS)),
  );
  if (!Number.isInteger(requested) || requested < 1) {
    throw new Error("EMBEDDING_DIMENSIONS must be a positive whole number");
  }
  // Fail on a missing key or unknown provider before checking every GIF link
  checkModelConfig(embeddingModel, "EMBEDDING_MODEL", "embed");

  const uses = exports.flatMap((e) => channelGifUses(e, target.id, targetNames));
  const merged = mergeUses(uses);
  console.log(`\n${target.name} (${target.id}): ${uses.length} GIF sends, ${merged.length} unique`);
  // Nothing to embed for a GIF with neither keywords nor lines before it
  const described = merged.filter((g) => gifText(g));
  if (described.length < merged.length) {
    console.log(`Skipped ${merged.length - described.length} with no keywords or context`);
  }

  const alive = await dropDead(described);
  if (!alive.length) throw new Error(`No live GIFs from ${target.name} in the export`);

  const { vectors, dimensions } = await embedAll(
    getAiClient(),
    embeddingModel,
    requested,
    alive.map(gifText),
  );
  const library: GifLibraryFile = {
    version: 1,
    embeddingModel,
    dimensions,
    builtAt: new Date().toISOString(),
    name: target.name,
    gifs: alive.map((g, i) => ({ ...g, vec: vectors[i]! })),
  };
  mkdirSync(args.out, { recursive: true });
  const file = path.join(args.out, "persona-gifs.json");
  writeFileSync(file, JSON.stringify(library));

  console.log(`\nKept ${alive.length} GIFs. Most used:`);
  for (const g of alive.slice(0, 10)) {
    console.log(`  ${String(g.uses).padStart(3)}x  ${g.keywords || "(no keywords)"}  ${g.url}`);
  }
  console.log(`Wrote ${file}`);
})().catch((err: unknown) => {
  console.error(err instanceof Error ? err.message : err);
  process.exit(1);
});
