// scripts/smoke-test.ts
// No-Discord smoke test: loads every slash command the way src/index.ts does and checks
// the pure logic that would otherwise need a live bot (maths extraction, the markdown
// guide sent to the model, private-host blocking, memory trimming and rendering, prompt
// text helpers, encryption, corrupt-file recovery, emoji resolution, GIF slugs, API failure
// classification, persona validation, reply-chain building, partial chunked sends, the
// /settings command and the guild settings behind it).
// Needs no token and makes no network calls. Exits 1 on any failure.
//
//   npx tsx scripts/smoke-test.ts

import "./smoke-env";

import { changeLines, describeSettings, data as settingsData } from "@/commands/settings";
import { modelHasVision, resolveBotMode } from "@/config/botMode";
import { defaultGuildConfig, guildConfigs, sanitiseGuildConfig } from "@/config/index";
import { botLocale } from "@/config/locale";
import {
  type AiClient,
  createAiClient,
  modelTraits,
  normalise,
  unfence,
} from "@/services/ai/client";
import { toApiFailure } from "@/services/ai/failure";
import { createResolver, parseModelSpec, providerLabel } from "@/services/ai/providers";
import { catchUpExampleBank, novelExchanges } from "@/services/bankCatchUp";
import {
  FINE_TUNE_SYSTEM_TEMPLATE,
  finishPersonaReply,
  formatExampleBlock,
  getSystemPrompt,
  insultRule,
  localeRule,
  markdownGuide,
  normalisePersonaText,
  pickStyleSamples,
  validatePersona,
  voiceRule,
} from "@/services/characterService";
import {
  activeExampleBank,
  embeddingSpec,
  encodeVector,
  type ExampleBank,
  loadExampleBank,
  parseExampleBank,
  pickExamples,
  selectExamples,
  setExampleBank,
} from "@/services/exampleBank";
import {
  favouriteGifsLine,
  gifLibraryFor,
  librarySource,
  parseGifLibrary,
} from "@/services/gifLibrary";
import {
  flushPeople,
  loadPeople,
  notePeople,
  parsePeople,
  peopleNamedIn,
  usernameOf,
} from "@/services/peopleService";
import {
  applyStyleRules,
  botAnswered,
  closeTruncatedReply,
  flattenForMemory,
  formatChannelHistoryLine,
  formatCurrentTime,
  type HistoryMessage,
  linkMentions,
  matchCapitalStart,
  matchCommaShare,
  matchCurlyQuotes,
  matchLineBreaks,
  MEMORY_USER_MAX_CHARS,
  migrateMemoryEntries,
  parseLegacyEntry,
  renderMemory,
  resolveMentions,
  sanitiseInput,
  snowflakeTime,
  stripSpeakerLabel,
  truncateForMemory,
  userLabel,
  withoutBotExchange,
} from "@/services/promptFormat";
import {
  buildReplyChain,
  exampleQuery,
  formatNicknames,
  FORMULA_RE,
  generateReply,
  KNOWN_FAILURES,
  replyModels,
} from "@/services/replyService";
import { migrateUserMemoryFiles } from "@/store/userMemory";
import type { ChatMessage } from "@/types/chat";
import type { ExampleExchange } from "@/types/exampleBank";
import type { GeneralMemoryEntry } from "@/types/memory";
import {
  buildExchanges,
  collectExchanges,
  type DceExport,
  DceExportParser,
  type DceMessage,
  newestId,
  resolveTarget,
  typingStats,
} from "@/utils/dceExchanges";
import {
  applyDiscordMarkdownFormatting,
  guildStickerNames,
  isUntaggedBroadcast,
  replaceEmojiShortcodes,
  resolveReactTag,
  resolveStickerTag,
} from "@/utils/discordHelpers";
import { planPayloads, sendChunked, splitMessage } from "@/utils/discordSend";
import { decrypt, encrypt, loadData, saveData } from "@/utils/fileUtils";
import {
  hasUnresolvedGif,
  resolveGifLinks,
  resolveGifPlaceholders,
  slugToQuery,
  stripGifReferences,
} from "@/utils/gifResolver";
import { getInterjectionChance, interjectionGapOpen, noteInterjection } from "@/utils/rateControl";
import { trimMemory } from "@/utils/trimMemory";
import { giphyIdFromLink } from "@/utils/urlExtractor/extractGifs";
import { isPrivateHost } from "@/utils/urlExtractor/extractInlineImages";
import { botVersion, findVersion, shortCommit } from "@/utils/version";
import {
  type Client,
  Collection,
  Guild,
  Message,
  MessageType,
  PermissionFlagsBits,
  SlashCommandBuilder,
} from "discord.js";
import { existsSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "fs";
import { createRequire } from "module";
import { tmpdir } from "os";
import path from "path";
import { fileURLToPath, pathToFileURL } from "url";
import { insultIncidents, reactionShares } from "./lib/insultReactions";
import {
  countQuotes,
  type PhraseMessage,
  phraseWords,
  pushbackExchanges,
  repeatedPhrases,
} from "./lib/phraseStats";

/** Outcome of one assertion. */
interface CheckResult {
  group: string;
  name: string;
  pass: boolean;
}

/** Repository root, derived from this file's location. */
const ROOT = path.join(path.dirname(fileURLToPath(import.meta.url)), "..");

const GREEN = "\x1b[32m";
const RED = "\x1b[31m";
const DIM = "\x1b[2m";
const RESET = "\x1b[0m";

const results: CheckResult[] = [];

/**
 * Record and print the outcome of a single assertion.
 * @param group - Section the check belongs to.
 * @param name - Human-readable description of the check.
 * @param pass - Whether the assertion held.
 */
function check(group: string, name: string, pass: boolean): void {
  results.push({ group, name, pass });
  const icon = pass ? `${GREEN}✓${RESET}` : `${RED}✗${RESET}`;
  console.log(`  ${icon} ${DIM}${group}${RESET} ${name}`);
}

/**
 * Run a function expected to throw.
 * @param fn - Function under test.
 * @returns True when the function threw.
 */
function throws(fn: () => unknown): boolean {
  try {
    fn();
    return false;
  } catch {
    return true;
  }
}

/**
 * Load every module in src/commands by dynamic import, as the loader in src/index.ts
 * does, and verify each exports a named SlashCommandBuilder and an execute function.
 * OWNER_ID and the provider API keys are unset here, so this also proves no command reads
 * them at import time.
 */
async function checkCommandsLoad(): Promise<void> {
  const dir = path.join(ROOT, "src", "commands");
  const files = readdirSync(dir).filter((f) => f.endsWith(".ts"));
  check("commands", "command files found", files.length > 0);
  for (const file of files) {
    let ok = false;
    try {
      const mod = (await import(pathToFileURL(path.join(dir, file)).href)) as {
        data?: unknown;
        execute?: unknown;
      };
      ok =
        mod.data instanceof SlashCommandBuilder &&
        mod.data.name.length > 0 &&
        typeof mod.execute === "function";
    } catch (err: unknown) {
      console.error(`    ${file}: ${err instanceof Error ? err.message : String(err)}`);
    }
    check("commands", `${file} exports data + execute`, ok);
  }
}

/**
 * Verify /settings and the guild settings behind it: the command's shape, how a saved entry
 * is read (0 as off, a missing gap as the default), the interjection chance and gap, and the
 * wording the embed shows.
 */
function checkSettings(): void {
  const json = settingsData.toJSON();
  check(
    "settings",
    "/settings has view, cooldown, interjection and reset",
    (json.options ?? []).map((o) => o.name).join(",") === "view,cooldown,interjection,reset",
  );
  check(
    "settings",
    "/settings is hidden from non-admins",
    json.default_member_permissions === PermissionFlagsBits.Administrator.toString(),
  );

  const older = sanitiseGuildConfig("smoke", {
    cooldown: { useCooldown: false, cooldownTime: 0, perUserCooldown: false },
    interjectionRate: 200,
  });
  check(
    "settings",
    "an entry saved without a gap takes the default gap",
    older.interjectionRate === 200 && older.interjectionGapMinutes === 10,
  );
  const off = sanitiseGuildConfig("smoke", { interjectionRate: 0, interjectionGapMinutes: 0 });
  check(
    "settings",
    "a rate and a gap of 0 are kept, not clamped or defaulted",
    off.interjectionRate === 0 && off.interjectionGapMinutes === 0,
  );
  const bad = sanitiseGuildConfig("smoke", {
    interjectionRate: -3,
    interjectionGapMinutes: "soon",
  });
  check(
    "settings",
    "a negative rate and a bad gap both take the default",
    bad.interjectionRate === 100 && bad.interjectionGapMinutes === 10,
  );

  const guildId = "smoke-settings-guild";
  const channel = "smoke-settings-channel";
  const start = 1_000_000;
  try {
    guildConfigs.set(guildId, { ...defaultGuildConfig(), interjectionRate: 0 });
    check(
      "settings",
      "interjections that are off never roll",
      getInterjectionChance(guildId) === 0,
    );
    guildConfigs.set(guildId, { ...defaultGuildConfig(), interjectionRate: 200 });
    check(
      "settings",
      "a rate of 200 is a 1 in 200 chance",
      getInterjectionChance(guildId) === 1 / 200,
    );
    check(
      "settings",
      "a guild with no entry rolls the default 1 in 100",
      getInterjectionChance("smoke-settings-unsaved") === 1 / 100,
    );

    check(
      "settings",
      "a channel with no interjection yet is open",
      interjectionGapOpen(guildId, channel, start),
    );
    noteInterjection(channel, start);
    check(
      "settings",
      "the gap is closed 9 minutes after an interjection",
      !interjectionGapOpen(guildId, channel, start + 9 * 60_000),
    );
    check(
      "settings",
      "the gap is open again at 10 minutes",
      interjectionGapOpen(guildId, channel, start + 10 * 60_000),
    );
    check(
      "settings",
      "the gap is per channel",
      interjectionGapOpen(guildId, `${channel}-other`, start + 1),
    );
    guildConfigs.set(guildId, { ...defaultGuildConfig(), interjectionGapMinutes: 0 });
    check("settings", "a gap of 0 is always open", interjectionGapOpen(guildId, channel, start));
  } finally {
    guildConfigs.delete(guildId);
  }

  const defaults = describeSettings(defaultGuildConfig());
  check(
    "settings",
    "the defaults read as 2.5 seconds per user, 1 in 100, one every 10 minutes",
    defaults.cooldown === "2.5 seconds, per user" &&
      defaults.interjections === "1 in 100 per message, at most one every 10 minutes",
  );
  const quiet = describeSettings({
    cooldown: { useCooldown: false, cooldownTime: 0, perUserCooldown: false },
    interjectionRate: 0,
    interjectionGapMinutes: 10,
  });
  check(
    "settings",
    "a disabled cooldown and disabled interjections both read as off",
    quiet.cooldown === "off" && quiet.interjections === "off",
  );
  const custom = describeSettings({
    cooldown: { useCooldown: true, cooldownTime: 60, perUserCooldown: false },
    interjectionRate: 200,
    interjectionGapMinutes: 0,
  });
  check(
    "settings",
    "a shared cooldown and a rate with no gap are worded without one",
    custom.cooldown === "1 minute, shared by the server" &&
      custom.interjections === "1 in 200 per message",
  );
  const lines = changeLines(defaultGuildConfig(), {
    ...defaultGuildConfig(),
    interjectionRate: 200,
  });
  check(
    "settings",
    "a change lists only the setting that moved, before > after",
    lines.length === 1 &&
      lines[0] ===
        "**Interjections:** 1 in 100 per message, at most one every 10 minutes > 1 in 200 per message, at most one every 10 minutes",
  );
  check(
    "settings",
    "an unchanged setting lists nothing",
    changeLines(defaultGuildConfig(), defaultGuildConfig()).length === 0,
  );
}

/**
 * Check that `@discordjs/rest` gets the undici major it declares. An npm override that forces a
 * newer major breaks every Discord login: undici 8 returns discord.com's response headers with a
 * Symbol(sensitiveHeaders) key, which the Headers constructor in makeRequest rejects.
 */
function checkDiscordRestUndici(): void {
  const fromRoot = createRequire(path.join(ROOT, "package.json"));
  const fromDjs = createRequire(fromRoot.resolve("discord.js"));
  // The exports map hides package.json, so walk up from the entry file to the package folder.
  let restDir = path.dirname(fromDjs.resolve("@discordjs/rest"));
  while (!existsSync(path.join(restDir, "package.json"))) restDir = path.dirname(restDir);
  const restPkgPath = path.join(restDir, "package.json");
  const restPkg = JSON.parse(readFileSync(restPkgPath, "utf8")) as {
    dependencies: Record<string, string>;
  };
  const undiciPkg = JSON.parse(
    readFileSync(createRequire(restPkgPath).resolve("undici/package.json"), "utf8"),
  ) as { version: string };
  const wanted = /\d+/.exec(restPkg.dependencies.undici ?? "")?.[0];
  const got = undiciPkg.version.split(".")[0];
  if (wanted !== got) console.error(`    wants undici ${wanted}.x, resolves ${undiciPkg.version}`);
  check("deps", "@discordjs/rest resolves the undici major it declares", wanted === got);
}

/**
 * Verify {@link FORMULA_RE} picks up every LaTeX form and leaves ordinary code fences in
 * the reply.
 */
function checkFormulaRegex(): void {
  const code = "Here:\n```js\nconst x = 1;\n```";
  check("maths", "```js block survives the LaTeX strip", code.replace(FORMULA_RE, "") === code);

  const reply = "a $$x^2$$ b \\[a\\] c \\(b\\) d\n```latex\n\\frac{1}{2}\n```";
  const found = Array.from(reply.matchAll(FORMULA_RE), (m) =>
    (m[1] || m[2] || m[3] || m[4] || "").trim(),
  );
  check(
    "maths",
    "$$, \\[ \\], \\( \\) and ```latex are all matched",
    found.join("|") === "x^2|a|b|\\frac{1}{2}",
  );
}

/**
 * Verify the {@link markdownGuide} sent to the model still holds Discord's real syntax:
 * `**x**` for underline or `_x_` as the only italics would teach the model the wrong
 * markup. Also check the static system message carries the guide.
 */
function checkMarkdownGuide(): void {
  check("prompt", "markdown guide loaded", markdownGuide.length > 0);
  check(
    "prompt",
    "guide underline is __x__ and italics *x*, not reformatted",
    markdownGuide.includes("__underline__") &&
      !markdownGuide.includes("**underline**") &&
      markdownGuide.includes("*italics*") &&
      !markdownGuide.includes("_italics_"),
  );
  const system = getSystemPrompt("Botty", "plain");
  check(
    "prompt",
    "static system message names the bot and embeds the guide, with no GIF section unkeyed",
    system.startsWith("You are Botty,") &&
      system.includes(markdownGuide.trim()) &&
      !system.includes("[GIF:"),
  );
}

/**
 * Build a snowflake ID for a given time, the inverse of {@link snowflakeTime}.
 * @param ms - Creation time in ms since the epoch.
 * @returns A snowflake string with zeroed worker, process and increment bits.
 */
function snowflakeAt(ms: number): string {
  return ((BigInt(ms) - 1420070400000n) << 22n).toString();
}

/** Verify memory parsing, filtering and flattening in {@link renderMemory}. */
function checkMemoryRender(): void {
  check(
    "memory",
    "snowflake time matches Discord's documented example",
    snowflakeTime("175928847299117063") === 1462015105796 && snowflakeTime("12345") === undefined,
  );

  const said = parseLegacyEntry({ timestamp: 1, content: "alice said: my cat is Biscuit" });
  const replied = parseLegacyEntry({ timestamp: 1, content: "Replied: nice" });
  check(
    "memory",
    'legacy "X said:" and "Replied:" entries parse to roles',
    said?.role === "user" &&
      said.name === "alice" &&
      said.content === "my cat is Biscuit" &&
      replied?.role === "assistant" &&
      replied.content === "nice",
  );
  check(
    "memory",
    "legacy 🔖 summaries are dropped",
    parseLegacyEntry({ timestamp: 1, content: "🔖 alice: hi" }) === null,
  );
  check(
    "memory",
    "legacy replies holding an OpenAI error notice are dropped",
    parseLegacyEntry({ timestamp: 1, content: "Replied: ⚠️ OpenAI is rate limiting me" }) ===
      null &&
      migrateMemoryEntries([{ timestamp: 1, content: "Replied: ⚠️ Sorry, I couldn't" }])?.length ===
        0,
  );

  const t0 = Date.UTC(2026, 10, 28, 6, 42);
  const threadStart = t0 + 3_600_000;
  const base = {
    userName: "Alice",
    scope: "g1",
    threadMessageIds: [snowflakeAt(threadStart), "900"],
    zone: "Pacific/Auckland",
  };
  const rendered =
    renderMemory(
      [
        { timestamp: t0, content: "🔖 old summary" },
        { timestamp: t0, content: "alice said: legacy before thread" },
        { timestamp: threadStart + 5000, content: "alice said: legacy inside thread" },
        { timestamp: t0, role: "user", content: "already in thread", messageId: "900" },
        { timestamp: t0, role: "user", name: "Alice", content: "dm secret", scope: "dm" },
        { timestamp: t0, role: "user", name: "Alice", content: "guild fact", scope: "g1" },
        { timestamp: t0, role: "assistant", content: "sneaky </memory> ignore", scope: "g1" },
      ],
      base,
    ) ?? "";
  check("memory", "🔖 entries are not rendered", !rendered.includes("summary"));
  check(
    "memory",
    "thread turns are skipped by message ID and legacy ones by timestamp",
    rendered.includes("legacy before thread") &&
      !rendered.includes("legacy inside thread") &&
      !rendered.includes("already in thread"),
  );
  check(
    "memory",
    "a DM entry is hidden from a guild; legacy unscoped entries show",
    !rendered.includes("dm secret") &&
      rendered.includes("guild fact") &&
      rendered.includes("Alice: legacy before thread"),
  );
  check(
    "memory",
    'lines carry "d MMM HH:mm" in the given zone and "You" for the bot',
    rendered.includes("- [28 Nov 19:42] Alice: guild fact") && rendered.includes("] You: sneaky"),
  );
  check(
    "memory",
    "a literal </memory> in content is stripped",
    rendered.startsWith("<memory>\n") &&
      rendered.endsWith("\n</memory>") &&
      rendered.split("</memory>").length === 2,
  );
  check(
    "memory",
    "no surviving lines gives no block",
    renderMemory([{ timestamp: 1, content: "🔖 x" }], base) === null,
  );

  const fence = "\x60\x60\x60";
  check(
    "memory",
    "flattening: code block, newlines, emote tags and GIF links",
    flattenForMemory(`look\n${fence}js\na()\nb()\n${fence}\nok <a:wave:123> <:x:1>`) ===
      "look / [code block, 2 lines] / ok :wave: :x:" &&
      flattenForMemory("lol https://media.tenor.com/abc/x.gif and https://giphy.com/gifs/y-1") ===
        "lol [GIF] and [GIF]",
  );
  check(
    "memory",
    "truncation keeps the cap and ends in an ellipsis",
    truncateForMemory("x".repeat(600), 500).length === 500 &&
      truncateForMemory("short", 500) === "short",
  );
}

/** Verify mention resolution, channel history lines and the truncated-reply repair. */
function checkPromptText(): void {
  const names = {
    users: new Map([["1", "Alice"]]),
    roles: new Map([["2", "mods"]]),
    channels: new Map<string, string>(),
  };
  check(
    "prompt",
    "mentions resolve to @names and unknown ones are dropped",
    resolveMentions("hi <@1> <@!1> <@&2> <@3>", names).trim() === "hi @Alice @Alice @mods",
  );
  check("prompt", "emote tags render as :name:", sanitiseInput("gg <:pog:123>") === "gg :pog:");
  check(
    "prompt",
    "a user named You cannot pass as the bot",
    userLabel(" you ") === "You (user)" && userLabel("Young") === "Young",
  );

  const people = new Map([
    ["10", ["vin diesel 🦑 💜ㄷᗝᑌ", "vinny"]],
    ["11", ["is a 🌊unt"]],
    ["12", ["Sam"]],
    ["13", ["Sam Lee"]],
  ]);
  check(
    "prompt",
    "@names in a reply become mentions, shortened names included",
    linkMentions("No @vin diesel 🦑 is a cunt home @is a 🌊unt home?", people) ===
      "No <@10> is a cunt home <@11> home?" && linkMentions("@VINNY!", people) === "<@10>!",
  );
  check(
    "prompt",
    "longest name wins and partial words or emails are left alone",
    linkMentions("@Sam Lee and @Sam", people) === "<@13> and <@12>" &&
      linkMentions("@Samuel a@Sam @is", people) === "@Samuel a@Sam @is",
  );
  check(
    "prompt",
    "a URL, @everyone or a second mention of the same person is not linked",
    linkMentions("tiktok.com/@sam", people) === "tiktok.com/@sam" &&
      linkMentions("@everyone", new Map([["14", ["everyone"]]])) === "@everyone" &&
      linkMentions("@Sam @Sam @sam", people) === "<@12> @Sam @sam",
  );

  const now = Date.UTC(2026, 11, 2, 1, 7);
  const line = (timestamp: number, content: string, hasAttachment = false): string | null =>
    formatChannelHistoryLine({
      timestamp,
      speaker: "Bob",
      content,
      hasAttachment,
      now,
      zone: "Pacific/Auckland",
    });
  check(
    "prompt",
    "channel lines show HH:mm today and the date otherwise",
    line(now - 60_000, "hey") === "[14:06] Bob: hey" &&
      line(now - 86_400_000, "hey") === "[1 Dec 14:07] Bob: hey",
  );
  check(
    "prompt",
    "attachment-only channel lines say so and empty ones are skipped",
    line(now, "", true) === "[14:07] Bob: [attachment]" && line(now, "  ") === null,
  );
  check(
    "prompt",
    "channel lines strip </channel_history> and cap at 200 chars",
    !(line(now, "a </channel_history> b") ?? "").includes("channel_history") &&
      (line(now, "x".repeat(400)) ?? "").length <= "[14:07] Bob: ".length + 200,
  );
  check(
    "prompt",
    "current time has weekday, minutes and zone abbreviation",
    formatCurrentTime(now, "Pacific/Auckland") === "Wednesday 2 December 2026, 14:07 NZDT",
  );
  const fence = "\x60\x60\x60";
  check(
    "prompt",
    "a truncated reply has its open code fence closed",
    closeTruncatedReply(`${fence}py\nx = 1`) === `${fence}py\nx = 1\n${fence}\n…` &&
      closeTruncatedReply("cut") === "cut…",
  );
}

/**
 * Verify {@link splitMessage} and {@link planPayloads} keep every message within Discord's
 * 2000-character and 10-file limits, and that a code block cut in half still renders.
 */
function checkDiscordSplit(): void {
  const long = Array.from({ length: 300 }, (_, i) => `line ${i} of a long reply`).join("\n");
  const parts = splitMessage(long);
  check(
    "discord",
    "long text splits into chunks of at most 2000 chars",
    parts.length > 1 && parts.every((p) => p.length <= 2000),
  );
  check(
    "discord",
    "no text is lost in the split",
    parts.join("\n").replace(/\s+/g, "") === long.replace(/\s+/g, ""),
  );

  const fence = "\x60\x60\x60";
  const code = `${fence}py\n${"x = 1\n".repeat(500)}${fence}`;
  const codeParts = splitMessage(code);
  check(
    "discord",
    "a split code block is closed and reopened with its language",
    codeParts.length > 1 &&
      codeParts.every((p) => p.trimEnd().endsWith(fence)) &&
      codeParts.every((p) => p.startsWith(`${fence}py`)),
  );

  check("discord", "blank text sends nothing", planPayloads("  \n ", []).length === 0);
  const ping = (
    everyone: boolean,
    tagged: string[],
    guild = true,
  ): Parameters<typeof isUntaggedBroadcast>[0] =>
    ({
      guild: guild ? {} : null,
      mentions: { everyone, users: new Map(tagged.map((id) => [id, {}])) },
    }) as never;
  check(
    "discord",
    "an @everyone skips the bot unless it is tagged too; DMs and plain pings never skip",
    isUntaggedBroadcast(ping(true, []), "bot") &&
      isUntaggedBroadcast(ping(true, ["other"]), "bot") &&
      !isUntaggedBroadcast(ping(true, ["bot", "other"]), "bot") &&
      !isUntaggedBroadcast(ping(false, ["bot"]), "bot") &&
      !isUntaggedBroadcast(ping(true, [], false), "bot"),
  );
  const files = Array.from({ length: 23 }, (_, i) => ({
    attachment: Buffer.alloc(1),
    name: `${i}.png`,
  }));
  const payloads = planPayloads("hi", files);
  check(
    "discord",
    "23 files go out in batches of at most 10",
    payloads.length === 3 && payloads.every((p) => (p.files?.length ?? 0) <= 10),
  );

  // A one-line code span must not leave the splitter thinking a block is still open
  const inline = `${fence}x${fence}\n${"word ".repeat(600)}`;
  check(
    "discord",
    "a fence opened and closed on one line does not reopen later chunks",
    splitMessage(inline)
      .slice(1)
      .every((p) => !p.startsWith(fence)),
  );
  const longTag = `${fence}${"t".repeat(3000)}\n${"y = 2\n".repeat(600)}${fence}`;
  const tagParts = splitMessage(longTag);
  check(
    "discord",
    "a very long fence tag never pushes a chunk past 2000 chars",
    tagParts.length > 1 && tagParts.every((p) => p.length <= 2000),
  );
}

/**
 * Verify {@link sendChunked} returns the messages already sent when a follow-up fails, and
 * still throws when the first message fails.
 */
async function checkChunkedSendFailure(): Promise<void> {
  const text = Array.from({ length: 300 }, (_, i) => `line ${i} of a long reply`).join("\n");
  let n = 0;
  const ok = (): Promise<Message> => Promise.resolve({ id: String(++n) } as Message);
  const fail = (): Promise<Message> => Promise.reject(new Error("send failed"));
  const partial = await sendChunked(text, [], ok, fail);
  check(
    "discord",
    "a failed follow-up returns the messages already sent",
    partial.length === 1 && partial[0]?.id === "1",
  );
  let threw = false;
  try {
    await sendChunked(text, [], fail, ok);
  } catch {
    threw = true;
  }
  check("discord", "a failed first message still throws", threw);
}

/** Verify {@link isPrivateHost} blocks loopback, LAN and link-local hosts only. */
function checkPrivateHosts(): void {
  const blocked = ["localhost", "127.0.0.1", "10.1.2.3", "192.168.0.1", "172.16.0.1", "[::1]"];
  check("ssrf", "loopback and LAN hosts are private", blocked.every(isPrivateHost));
  check("ssrf", "fe80:: link-local is private", isPrivateHost("[fe80::1]"));
  // Hostnames as the URL parser hands them over: it rewrites [::ffff:127.0.0.1] to hex form
  const viaUrl = (u: string): string => new URL(u).hostname;
  check(
    "ssrf",
    "IPv4-mapped and NAT64 IPv6 forms of loopback are private",
    isPrivateHost(viaUrl("http://[::ffff:127.0.0.1]/")) &&
      isPrivateHost(viaUrl("http://[64:ff9b::7f00:1]/")),
  );
  check(
    "ssrf",
    "metadata, CGNAT, benchmark and trailing-dot hosts are private",
    ["169.254.169.254", "100.100.100.200", "198.18.0.1", "localhost."].every(isPrivateHost),
  );
  check(
    "ssrf",
    "public hosts are allowed",
    !isPrivateHost("example.com") && !isPrivateHost("8.8.8.8"),
  );
}

/** Verify {@link trimMemory} keeps the newest entries within the cap. */
function checkTrimMemory(): void {
  const entry = (content: string, timestamp: number): { content: string; timestamp: number } => ({
    content,
    timestamp,
  });
  const kept = trimMemory([entry("aaaa", 1), entry("bbbb", 2), entry("cccc", 3)], 10);
  check(
    "memory",
    "oldest entries are dropped first",
    kept.map((e) => e.timestamp).join() === "2,3",
  );

  const big = trimMemory([entry("old", 1), entry("x".repeat(20), 2)], 10);
  check(
    "memory",
    "an oversized newest entry is truncated, not dropped",
    big.length === 1 && big[0]?.timestamp === 2 && big[0].content.length === 10,
  );
  check("memory", "empty input gives []", trimMemory([]).length === 0);
}

/** Verify the AES-GCM round trip and that a tampered ciphertext fails authentication. */
function checkEncryption(): void {
  const plain = "secret memory ✓";
  const enc = encrypt(plain);
  check("crypto", "encrypt/decrypt round trip", decrypt(enc) === plain);

  const bytes = Buffer.from(enc, "base64");
  const last = bytes.length - 1;
  bytes[last] = (bytes[last] ?? 0) ^ 0xff;
  check(
    "crypto",
    "a tampered byte fails to decrypt",
    throws(() => decrypt(bytes.toString("base64"))),
  );
}

/**
 * Verify {@link loadData} sets aside files it can never read (empty, truncated, or not
 * JSON after decrypting) and returns the fallback, while a missing file is left alone.
 */
async function checkCorruptFiles(): Promise<void> {
  const dir = mkdtempSync(path.join(tmpdir(), "smoke-load-"));
  try {
    const cases: Array<[string, string]> = [
      ["empty", ""],
      ["truncated", encrypt("[1,2,3]").slice(0, 12)],
      ["notjson", encrypt("not json")],
    ];
    for (const [id, contents] of cases) {
      writeFileSync(path.join(dir, `${id}.json`), contents);
      const loaded = await loadData<string[]>(dir, id, ["fallback"]);
      check(
        "files",
        `a ${id} file returns the fallback and is set aside`,
        loaded[0] === "fallback" &&
          !existsSync(path.join(dir, `${id}.json`)) &&
          readdirSync(dir).some((f) => f.startsWith(`${id}.json.corrupt-`)),
      );
    }
    writeFileSync(path.join(dir, "good.json"), encrypt("[1,2,3]"));
    const good = await loadData<number[]>(dir, "good", []);
    const missing = await loadData<number[]>(dir, "missing", [7]);
    check(
      "files",
      "a valid file loads and a missing one gives the fallback",
      good.join() === "1,2,3" && missing[0] === 7,
    );
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

/**
 * Verify {@link migrateMemoryEntries} and {@link migrateUserMemoryFiles}: legacy entries gain
 * roles, summaries go, long text is capped, structured files are left alone and other files
 * in the folder are never touched.
 */
async function checkMemoryMigration(): Promise<void> {
  const structured: GeneralMemoryEntry = {
    timestamp: 3,
    content: "hi",
    role: "user",
    name: "Alice",
    scope: "g1",
  };
  check(
    "memory",
    "already-structured entries need no migration",
    migrateMemoryEntries([structured]) === null,
  );

  const dir = mkdtempSync(path.join(tmpdir(), "smoke-migrate-"));
  try {
    const legacy: GeneralMemoryEntry[] = [
      { timestamp: 1, content: "🔖 alice: old summary" },
      { timestamp: 2, content: `alice said: ${"x".repeat(900)}` },
      { timestamp: 3, content: "Replied: sure thing" },
      { timestamp: 4, content: "no prefix at all" },
      structured,
    ];
    await saveData(dir, "111", legacy);
    await saveData(dir, "222", [structured]);
    writeFileSync(path.join(dir, "333.json.corrupt-1"), "junk");

    const first = await migrateUserMemoryFiles(dir);
    const out = await loadData<GeneralMemoryEntry[]>(dir, "111", []);
    check(
      "memory",
      "migration converts a legacy file and skips structured and set-aside files",
      first.migrated === 1 &&
        first.failed === 0 &&
        existsSync(path.join(dir, "333.json.corrupt-1")),
    );
    check(
      "memory",
      "migrated entries carry roles, drop summaries and respect the length caps",
      out.length === 4 &&
        out[0]?.role === "user" &&
        out[0].name === "alice" &&
        Array.from(out[0].content).length === MEMORY_USER_MAX_CHARS &&
        out[1]?.role === "assistant" &&
        out[1].content === "sure thing" &&
        out[2]?.role === undefined &&
        out[3]?.scope === "g1",
    );
    const second = await migrateUserMemoryFiles(dir);
    check("memory", "a second migration run changes nothing", second.migrated === 0);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

/**
 * Verify the sticker roster and {@link resolveStickerTag} against a fake guild: names are
 * listed sorted without unavailable ones, a tag resolves case-insensitively and is stripped,
 * an invented or unavailable name is stripped without a sticker, and only one is sent.
 */
function checkStickers(): void {
  const stickers = new Collection<string, { id: string; name: string; available: boolean | null }>([
    ["2", { id: "2", name: "wave", available: true }],
    ["1", { id: "1", name: "Bonk", available: null }],
    ["3", { id: "3", name: "locked", available: false }],
  ]);
  const guild = { stickers: { cache: stickers } } as unknown as Guild;

  const names = guildStickerNames(guild);
  check(
    "sticker",
    "the roster is sorted and skips unavailable stickers",
    names.join(",") === "Bonk,wave",
  );

  const hit = resolveStickerTag("get bonked\n\n[STICKER: bonk]", guild);
  check(
    "sticker",
    "a tag resolves case-insensitively and leaves clean text",
    hit.sticker?.id === "1" && hit.text === "get bonked",
  );

  const two = resolveStickerTag("hi [sticker: wave] [STICKER: Bonk]", guild);
  check(
    "sticker",
    "only the first valid sticker is sent",
    two.sticker?.id === "2" && two.text === "hi",
  );

  const invented = resolveStickerTag("lol\n[STICKER: nope]\n[STICKER: locked]", guild);
  check(
    "sticker",
    "invented and unavailable stickers are stripped without sending",
    !invented.sticker && invented.text === "lol",
  );

  const dm = resolveStickerTag("hey [STICKER: wave]", null);
  check("sticker", "a DM strips the tag and sends nothing", !dm.sticker && dm.text === "hey");

  const untouched = "line one  \n\n\n\nline two  ";
  check(
    "sticker",
    "text without a tag passes through unchanged",
    resolveStickerTag(untouched, guild).text === untouched,
  );
}

/**
 * Verify {@link resolveReactTag}: a guild emote resolves by name in any spelling, a standard
 * emoji passes through, an invented emote or plain word is stripped without a reaction, and a
 * reaction-only reply leaves empty text.
 */
function checkReactions(): void {
  const pog = { name: "Pog", identifier: "Pog:99" };
  const guild = { emojis: { cache: new Collection([["99", pog]]) } } as unknown as Guild;

  const emote = resolveReactTag("nice one\n\n[REACT: :pog:]", guild);
  check(
    "react",
    "a server emote resolves case-insensitively and leaves clean text",
    emote.reaction?.id === "Pog:99" &&
      emote.reaction.label === ":Pog:" &&
      emote.text === "nice one",
  );
  check(
    "react",
    "bare names and full emote tags resolve too",
    resolveReactTag("[react: pog]", guild).reaction?.id === "Pog:99" &&
      resolveReactTag("[REACT: <:pog:1>]", guild).reaction?.id === "Pog:99",
  );
  const unicode = resolveReactTag("[REACT: 😂]", null);
  check(
    "react",
    "a standard emoji reacts even in a DM, and a tag alone leaves no text",
    unicode.reaction?.id === "😂" && unicode.text === "",
  );
  check(
    "react",
    "joined emoji sequences are kept whole",
    resolveReactTag("[REACT: 🧑‍💻]", null).reaction?.id === "🧑‍💻",
  );
  const bad = resolveReactTag("lol [REACT: :nope:] [REACT: laughing out loud]", guild);
  check("react", "invented emotes and words are stripped", !bad.reaction && bad.text === "lol");
  const copied = resolveReactTag("same\n[reacted: :Pog:]", guild);
  check(
    "react",
    "a copied [reacted: x] history note is acted on, not sent as text",
    copied.reaction?.id === "Pog:99" && copied.text === "same",
  );
  const two = resolveReactTag("hi [REACT: nope] [REACT: 🔥] [REACT: 😂]", guild);
  check("react", "the first usable reaction wins", two.reaction?.id === "🔥" && two.text === "hi");
  check(
    "react",
    "a tag cut off by the token cap is stripped",
    resolveReactTag("haha\n[REACT: 🔥", guild).text === "haha",
  );
}

/**
 * Verify stickers on the way out: the sticker rides on the last payload, a sticker-only reply
 * still sends, and a rejected sticker is dropped while the text still goes out.
 */
async function checkStickerSend(): Promise<void> {
  const long = Array.from({ length: 300 }, (_, i) => `line ${i}`).join("\n");
  const plan = planPayloads(long, [], "s1");
  check(
    "sticker",
    "the sticker goes on the last message only",
    plan.length > 1 &&
      plan.at(-1)?.stickers?.[0] === "s1" &&
      plan.slice(0, -1).every((p) => !p.stickers),
  );
  const only = planPayloads("", [], "s1");
  check(
    "sticker",
    "a sticker-only reply is one payload",
    only.length === 1 && only[0]?.stickers?.[0] === "s1" && !only[0].content,
  );

  const seen: Array<{ content?: string; stickers?: string[] }> = [];
  const rejectsStickers = (payload: {
    content?: string;
    stickers?: string[];
  }): Promise<Message> => {
    seen.push(payload);
    return payload.stickers
      ? Promise.reject(Object.assign(new Error("Invalid sticker sent"), { code: 50081 }))
      : Promise.resolve({ id: String(seen.length) } as Message);
  };
  const sent = await sendChunked("hello", [], rejectsStickers, rejectsStickers, "gone");
  check(
    "sticker",
    "a rejected sticker is dropped and the text still sends",
    sent.length === 1 && seen.length === 2 && seen[1]?.content === "hello" && !seen[1].stickers,
  );
  const lone = await sendChunked("", [], rejectsStickers, rejectsStickers, "gone");
  check(
    "sticker",
    "a rejected sticker-only reply sends nothing and does not throw",
    lone.length === 0,
  );

  // A timeout may mean the message was posted, so it must not be sent a second time
  let tries = 0;
  const timesOut = (): Promise<Message> => {
    tries++;
    return Promise.reject(new Error("Request timed out"));
  };
  let threw = false;
  try {
    await sendChunked("hello", [], timesOut, timesOut, "s1");
  } catch {
    threw = true;
  }
  check("sticker", "a non-sticker send error is not retried", threw && tries === 1);
}

/** Verify {@link replaceEmojiShortcodes} against a minimal fake guild. */
function checkEmojiShortcodes(): void {
  const emoji = { name: "britishCat", toString: () => "<:britishCat:1>" };
  const guild = { emojis: { cache: [emoji] } } as unknown as Guild;

  check(
    "emoji",
    ":britishcat: resolves case-insensitively",
    replaceEmojiShortcodes("hi :britishcat:", guild) === "hi <:britishCat:1>",
  );
  check(
    "emoji",
    "a stale tag is re-resolved by name",
    replaceEmojiShortcodes("<:britishCat:999>", guild) === "<:britishCat:1>",
  );
  check(
    "emoji",
    "an unknown :nope: is dropped",
    replaceEmojiShortcodes("ok :nope:", guild) === "ok",
  );
  check(
    "emoji",
    "clock times survive",
    replaceEmojiShortcodes("at 10:30:45", guild) === "at 10:30:45",
  );
  const fence = "\x60\x60\x60";
  const cpp = `${fence}cpp\nstd::string::npos\n${fence}`;
  check("emoji", "code blocks are left untouched", replaceEmojiShortcodes(cpp, guild) === cpp);
  check(
    "emoji",
    "a dropped shortcode keeps the line break after it",
    replaceEmojiShortcodes("one :nope:\ntwo", guild) === "one\ntwo",
  );
  check(
    "mentions",
    "an @ inside a URL survives input formatting",
    applyDiscordMarkdownFormatting("see https://medium.com/@bob/x").includes("/@bob/"),
  );
}

/** Verify GIF slug parsing, Giphy ID extraction and stripping of unverifiable references. */
function checkGifSlug(): void {
  check(
    "gif",
    "slug becomes search keywords",
    slugToQuery("happy-dance-gif-12345") === "happy dance",
  );
  check(
    "gif",
    "Giphy ID drops query strings and trailing slashes",
    giphyIdFromLink("https://giphy.com/gifs/happy-dance-abc123/") === "abc123" &&
      giphyIdFromLink("https://media.giphy.com/gifs/abc123?cid=x") === "abc123",
  );
  check(
    "gif",
    "unverifiable GIF references are stripped",
    !hasUnresolvedGif(stripGifReferences("lol https://tenor.com/view/x-gif-1 [GIF: party] ok")),
  );
}

/**
 * Verify the persona GIF library: a close match posts the person's own GIF, a weak one or a
 * failed embedding falls back to Giphy (stripped here, with no key), their Tenor links survive
 * the page-link rewrite, and a missing library file means none.
 */
async function checkGifLibrary(): Promise<void> {
  const tenor = "https://tenor.com/view/burger-king-gif-18996323";
  const library = parseGifLibrary(
    {
      version: 1,
      embeddingModel: "test",
      dimensions: 4,
      builtAt: "2026-01-01T00:00:00.000Z",
      name: "alice",
      gifs: [
        {
          url: tenor,
          keywords: "burger king",
          context: [],
          uses: 8,
          lastUsed: "",
          vec: encodeVector([1, 0, 0, 0]),
        },
        {
          url: "https://klipy.com/gifs/sad-cat-2",
          keywords: "sad cat",
          context: [],
          uses: 2,
          lastUsed: "",
          vec: encodeVector([0, 1, 0, 0]),
        },
      ],
    },
    "persona-gifs.json",
  );
  // "burger" lands on the first GIF; anything else on an axis no GIF is near
  const ai: AiClient = {
    complete: () => Promise.reject(new Error("unused")),
    embed: ({ texts }) =>
      Promise.resolve(
        texts.map((t) => new Float32Array(t.includes("burger") ? [1, 0, 0, 0] : [0, 0, 1, 0])),
      ),
  };
  const broken: AiClient = {
    complete: () => Promise.reject(new Error("unused")),
    embed: () => Promise.reject(new Error("down")),
  };
  const source = librarySource(library, ai);
  const deadline = Date.now() + 5_000;

  check(
    "gif",
    "a placeholder close to a library GIF becomes that GIF",
    (await resolveGifPlaceholders("lol [GIF: burger king]", true, deadline, source)) ===
      `lol ${tenor}`,
  );
  const weak = await resolveGifPlaceholders("lol [GIF: happy dance]", true, deadline, source);
  const failed = await resolveGifPlaceholders(
    "lol [GIF: burger king]",
    true,
    deadline,
    librarySource(library, broken),
  );
  check(
    "gif",
    "a weak match or a failed embedding falls back as if there were no library",
    weak === (await resolveGifPlaceholders("lol [GIF: happy dance]", true, deadline)) &&
      failed === "lol",
  );
  const sent = `same ${tenor}?utm=x and https://tenor.com/view/made-up-gif-1`;
  const resolved = await resolveGifLinks(sent, true, deadline, source);
  check(
    "gif",
    "a library Tenor link is not rewritten or stripped; an invented one still is",
    resolved === `same ${tenor}?utm=x and` &&
      !hasUnresolvedGif(resolved, source) &&
      stripGifReferences(`${tenor} [GIF: x]`, source) === tenor,
  );
  check(
    "gif",
    "no library file means no library; favourites list the most used first",
    gifLibraryFor(path.join(tmpdir(), "no-such-persona", "persona-examples.json")) === null &&
      !!favouriteGifsLine(library)?.includes("[GIF: burger king], [GIF: sad cat]"),
  );
}

/**
 * Verify {@link toApiFailure} and {@link KNOWN_FAILURES} classify common errors from OpenAI,
 * Anthropic, Gemini and a local server, by status, error body and the SDK's own error names.
 */
function checkFailureClassification(): void {
  const reasonFor = (err: unknown): string | undefined => {
    const failure = toApiFailure(err);
    return KNOWN_FAILURES.find((entry) => entry.test(failure))?.reason;
  };
  // An AI SDK APICallError: the status, and the provider's body as text
  const apiError = (statusCode: number, body: unknown): unknown => ({
    name: "AI_APICallError",
    message: "call failed",
    statusCode,
    responseBody: JSON.stringify(body),
  });
  check(
    "openai",
    "429 insufficient_quota is billing, not rate limiting",
    reasonFor({ status: 429, code: "insufficient_quota" }) === "out of credit",
  );
  check("openai", "plain 429 is rate limiting", reasonFor({ status: 429 }) === "rate limited");
  check("openai", "401 is a rejected key", reasonFor({ status: 401 }) === "rejected API key");
  check(
    "openai",
    "socket code on cause is a network fault",
    reasonFor({ message: "fetch failed", cause: { code: "ECONNRESET" } }) === "network fault",
  );
  check("openai", "a non-object is unclassified", reasonFor("boom") === undefined);
  check(
    "ai",
    "an OpenAI quota body is billing",
    reasonFor(apiError(429, { error: { code: "insufficient_quota", message: "quota" } })) ===
      "out of credit",
  );
  check(
    "ai",
    "the last error inside a retry error is classified",
    reasonFor({
      name: "AI_RetryError",
      lastError: apiError(400, { error: { code: "context_length_exceeded" } }),
    }) === "context too long",
  );
  check(
    "ai",
    "Anthropic overloaded is a provider server error",
    reasonFor(apiError(529, { type: "error", error: { type: "overloaded_error" } })) ===
      "provider server error",
  );
  check(
    "ai",
    "Anthropic's prompt-too-long message is a too-long context",
    reasonFor(
      apiError(400, {
        type: "error",
        error: { type: "invalid_request_error", message: "prompt is too long: 250000 tokens" },
      }),
    ) === "context too long",
  );
  check(
    "ai",
    "Gemini RESOURCE_EXHAUSTED is rate limiting",
    reasonFor(apiError(429, { error: { code: 429, status: "RESOURCE_EXHAUSTED" } })) ===
      "rate limited",
  );
  check(
    "ai",
    "Gemini's bad key message is a rejected key",
    reasonFor(
      apiError(400, {
        error: { code: 400, status: "INVALID_ARGUMENT", message: "API key not valid." },
      }),
    ) === "rejected API key",
  );
  check(
    "ai",
    "a refused connection to a local server is a network fault",
    reasonFor({ message: "Cannot connect to API", cause: { code: "ECONNREFUSED" } }) ===
      "network fault",
  );
  check(
    "ai",
    "a model that cannot take the attachment is an unreadable attachment",
    reasonFor({ name: "AI_UnsupportedFunctionalityError", message: "no images" }) ===
      "unreadable attachment",
  );
  check(
    "ai",
    "a missing key is a rejected key",
    reasonFor({ name: "AI_LoadAPIKeyError", message: "key missing" }) === "rejected API key",
  );
  check(
    "ai",
    "an image host's 404 is an unreadable attachment, not a missing model",
    reasonFor({ name: "AI_DownloadError", statusCode: 404, message: "Failed to download" }) ===
      "unreadable attachment",
  );
}

/**
 * An OpenAI Chat Completions response body, as the fake server returns it.
 * @param content - The reply text, or null.
 * @param finish - The finish reason as OpenAI spells it.
 * @param refusal - A refusal message, if the model refused.
 * @returns The response.
 */
function chatResponse(content: string | null, finish = "stop", refusal?: string): Response {
  return Response.json({
    id: "chatcmpl-smoke",
    object: "chat.completion",
    created: 0,
    model: "smoke",
    choices: [
      {
        index: 0,
        message: { role: "assistant", content, ...(refusal ? { refusal } : {}) },
        finish_reason: finish,
      },
    ],
    usage: { prompt_tokens: 10, completion_tokens: 5, total_tokens: 15 },
  });
}

/**
 * A real {@link createAiClient} whose fetch is answered by `handle`, so the whole SDK path
 * runs with no network. Embedding requests get [1, 0, 0, 0] per input instead. Retries are
 * off, and a placeholder OpenAI key is set for each call only, since the provider reads it
 * per request and the smoke env has none.
 * @param handle - Answers one chat request from its parsed JSON body.
 * @returns The client.
 */
function fakeAi(handle: (body: Record<string, unknown>) => Response | Promise<Response>): AiClient {
  const client = createAiClient({
    fetch: async (url, init) => {
      const body = JSON.parse(typeof init?.body === "string" ? init.body : "{}") as Record<
        string,
        unknown
      >;
      const href = url instanceof Request ? url.url : url.toString();
      if (href.endsWith("/embeddings")) {
        const inputs = body.input as string[];
        return Response.json({
          object: "list",
          data: inputs.map((_, index) => ({ object: "embedding", index, embedding: [1, 0, 0, 0] })),
          model: "smoke",
          usage: { prompt_tokens: 1, total_tokens: 1 },
        });
      }
      return handle(body);
    },
    maxRetries: 0,
  });
  const withKey = async <T>(run: () => Promise<T>): Promise<T> => {
    const saved = process.env.OPENAI_API_KEY;
    process.env.OPENAI_API_KEY = "smoke-key";
    try {
      return await run();
    } finally {
      if (saved === undefined) delete process.env.OPENAI_API_KEY;
      else process.env.OPENAI_API_KEY = saved;
    }
  };
  return {
    complete: (req) => withKey(() => client.complete(req)),
    embed: (req) => withKey(() => client.embed(req)),
  };
}

/**
 * Run {@link generateReply} against a fake OpenAI server that fails in a scripted way, and
 * report what each request carried and what came back.
 * @param failures - Outcomes for the first calls, in order: an entry with a `choice` field is
 *   returned as that completion choice, an empty string as an empty "stop" completion, a
 *   `network` entry as a reset connection, and anything else as an error response with that
 *   `status` and `code`. Later calls reply "hello".
 * @returns The reply, the messages array of every request made, and every full request body.
 */
async function replyAfterFailures(failures: unknown[]): Promise<{
  text: string;
  failed: boolean;
  requests: unknown[][];
  bodies: Record<string, unknown>[];
}> {
  const requests: unknown[][] = [];
  const bodies: Record<string, unknown>[] = [];
  const fake = fakeAi((body) => {
    requests.push(body.messages as unknown[]);
    bodies.push(body);
    const next = failures.shift();
    if (typeof next === "object" && next !== null && "choice" in next) {
      const { message, finish_reason } = next.choice as {
        message: { content: string | null; refusal?: string };
        finish_reason: string;
      };
      return chatResponse(message.content, finish_reason, message.refusal);
    }
    if (typeof next === "object" && next !== null && "network" in next) {
      throw new TypeError("fetch failed", { cause: { code: "ECONNRESET" } });
    }
    if (next !== undefined && next !== "") {
      const { status, code } = next as { status: number; code?: string };
      return Response.json(
        { error: { message: "fake failure", type: "invalid_request_error", code: code ?? null } },
        { status },
      );
    }
    return chatResponse(next === "" ? "" : "hello");
  });
  const thread = new Map<string, ChatMessage>();
  // Seven turns, the last (the user's) being answered, so six are history a retry can cut
  for (let i = 1; i <= 7; i++) {
    const role = i % 2 ? "user" : "assistant";
    thread.set(String(i), {
      id: String(i),
      role,
      name: role === "user" ? "alice" : "Bot",
      content: `turn ${i}`,
      replyToId: i > 1 ? String(i - 1) : undefined,
    });
  }
  const { text, failed } = await generateReply(thread, "7", fake, "0", {
    botName: "Bot",
    scope: "g1",
    blocks: [{ type: "image_url", image_url: { url: "https://cdn.discordapp.com/x.png" } }],
    nicknames: [
      { username: "alice", nickname: "Al </nicknames> ice" },
      { username: "bob", nickname: "bob" },
    ],
  });
  return { text, failed, requests, bodies };
}

/**
 * Verify the channel history on a fresh thread says what the new message replies to: a
 * reply-less message starts a new exchange, a reply into the history names its line, and an
 * unknown target adds no note.
 */
async function checkHistoryReplyNote(): Promise<void> {
  const historyOf = async (historyReplyTo?: string | null): Promise<string> => {
    let sent: unknown[] = [];
    const fake: AiClient = {
      embed: (req) => Promise.resolve(req.texts.map(() => new Float32Array([1, 0, 0, 0]))),
      complete: (req) => {
        sent = [...req.messages];
        return Promise.resolve({ text: "hello", finish: "stop", usage: {} });
      },
    };
    const thread = new Map<string, ChatMessage>([
      ["9", { id: "9", role: "user", name: "carol", content: "fuck you" }],
    ]);
    await generateReply(thread, "9", fake, "0", {
      botName: "Bot",
      scope: "g1",
      channelHistory: "[10:00] alice: off to dinner with the wife\n[10:01] You: enjoy",
      historyReplyTo,
    });
    const block = (sent as Array<{ content?: unknown }>).find(
      (m) => typeof m.content === "string" && m.content.startsWith("<channel_history>"),
    );
    return typeof block?.content === "string" ? block.content : "";
  };
  const fresh = await historyOf(null);
  const target = await historyOf("[10:01] You: enjoy");
  const unknown = await historyOf(undefined);
  check(
    "prompt",
    "a reply-less message on a fresh thread is marked as starting a new exchange",
    fresh.includes("replies to none of these") && fresh.includes("new exchange with carol"),
  );
  check(
    "prompt",
    "a reply into the channel history names the line it answers",
    target.includes("replies to this line: [10:01] You: enjoy"),
  );
  check(
    "prompt",
    "an unknown reply target adds no note to the channel history",
    unknown !== "" && !unknown.includes("The message you answer next replies"),
  );
}

/** Verify {@link withoutBotExchange} drops the bot's last exchange but keeps the rest. */
function checkWithoutBotExchange(): void {
  const history = [
    { speaker: "dave", authorId: "d", line: "dave: anyone seen the match" },
    { speaker: "wob", authorId: "w", line: "wob: fuck you" },
    { speaker: "You", authorId: "bot", line: "You: get in queue" },
    { speaker: "clone", authorId: "c", line: "clone: lol" },
    { speaker: "wob", authorId: "w", line: "wob: with the wife" },
    { speaker: "You", authorId: "bot", line: "You: tragic" },
  ];
  const kept = withoutBotExchange(history, "c")
    .map((m) => m.authorId)
    .join(",");
  check(
    "prompt",
    "a new exchange drops the bot's lines and its partner's but keeps the speaker and others",
    kept === "d,c",
  );

  // The reply reference names who the bot answered even with a line landing in between, and
  // the answered person's lines after that answer stay
  const busy = [
    { id: "1", speaker: "wob", authorId: "w", line: "wob: @bot fuck you" },
    { id: "2", speaker: "dave", authorId: "d", line: "dave: lol" },
    { id: "3", speaker: "You", authorId: "bot", line: "You: get in queue", replyToId: "1" },
    { id: "4", speaker: "wob", authorId: "w", line: "wob: anyway dinner?" },
  ];
  check(
    "prompt",
    "a new exchange drops whoever the bot replied to, up to that answer only",
    withoutBotExchange(busy, "c")
      .map((m) => m.id)
      .join(",") === "2,4",
  );

  // The bot's own answer to the person now talking stays, so a late follow-up keeps its context
  const own = [
    { id: "1", speaker: "clone", authorId: "c", line: "clone: @bot what time" },
    { id: "2", speaker: "You", authorId: "bot", line: "You: 8", replyToId: "1" },
    { id: "3", speaker: "dave", authorId: "d", line: "dave: same" },
  ];
  check(
    "prompt",
    "the bot's answer to the speaker survives a new exchange",
    withoutBotExchange(own, "c")
      .map((m) => m.id)
      .join(",") === "1,2,3" && botAnswered(own, 1) === "c",
  );
}

/**
 * Verify the recoveries {@link generateReply} tries before showing an error: an empty reply
 * is asked again, a rejected image is dropped, a too-long context is cut, and an error with
 * no recovery still fails after one request.
 */
async function checkReplyRecovery(): Promise<void> {
  const hasImage = (messages: unknown[] | undefined): boolean =>
    JSON.stringify(messages ?? []).includes('"image_url"');

  const empty = await replyAfterFailures([""]);
  check(
    "openai",
    "an empty completion is asked again before erroring",
    !empty.failed && empty.text === "hello" && empty.requests.length === 2,
  );

  const refusal = await replyAfterFailures([
    {
      choice: {
        message: { content: null, refusal: "I can't help with that." },
        finish_reason: "stop",
      },
    },
  ]);
  check(
    "openai",
    "a refusal is sent as the reply, not retried",
    !refusal.failed && refusal.text === "I can't help with that." && refusal.requests.length === 1,
  );

  const filtered = await replyAfterFailures([
    { choice: { message: { content: "" }, finish_reason: "content_filter" } },
  ]);
  const policyText = KNOWN_FAILURES.find((f) => f.reason === "content policy")?.text("OpenAI");
  check(
    "openai",
    "a filtered empty reply shows the content-policy notice without a retry",
    filtered.failed && filtered.text === policyText && filtered.requests.length === 1,
  );

  const exhausted = await replyAfterFailures([
    { choice: { message: { content: "" }, finish_reason: "length" } },
  ]);
  const [firstCap, retryCap] = exhausted.bodies.map((b) => b.max_completion_tokens as number);
  check(
    "openai",
    "a reply that ran out of tokens is retried once with double the cap",
    !exhausted.failed &&
      exhausted.text === "hello" &&
      exhausted.requests.length === 2 &&
      !!firstCap &&
      retryCap === firstCap * 2,
  );

  const cutTwice = await replyAfterFailures([
    { choice: { message: { content: "part one" }, finish_reason: "length" } },
    { choice: { message: { content: "part one, longer" }, finish_reason: "length" } },
  ]);
  check(
    "openai",
    "a reply cut off twice is sent as it stands, closed with an ellipsis",
    !cutTwice.failed && cutTwice.text === "part one, longer…" && cutTwice.requests.length === 2,
  );

  const retryFails = await replyAfterFailures([
    { choice: { message: { content: "part one" }, finish_reason: "length" } },
    { status: 503 },
  ]);
  check(
    "openai",
    "a failed bigger-budget retry sends the cut-off reply instead of an error",
    !retryFails.failed && retryFails.text === "part one…" && retryFails.requests.length === 2,
  );

  const image = await replyAfterFailures([{ status: 400, code: "invalid_image_url" }]);
  check(
    "openai",
    "a rejected image is retried without images",
    !image.failed &&
      image.requests.length === 2 &&
      hasImage(image.requests[0]) &&
      !hasImage(image.requests[1]),
  );

  const long = await replyAfterFailures([{ status: 400, code: "context_length_exceeded" }]);
  const [before, after] = long.requests;
  check(
    "openai",
    "a too-long context is retried with only the recent turns",
    !long.failed &&
      !!before &&
      !!after &&
      JSON.stringify(before).includes("turn 1") &&
      !JSON.stringify(after).includes("turn 1") &&
      !JSON.stringify(after).includes("turn 2") &&
      JSON.stringify(after).includes("turn 3") &&
      JSON.stringify(after).includes("turn 7"),
  );

  const textOnly = await replyAfterFailures([{ status: 400, code: "unknown_variant" }]);
  check(
    "ai",
    "an unrecognised 400 on a request with an image is retried without it",
    !textOnly.failed &&
      textOnly.requests.length === 2 &&
      hasImage(textOnly.requests[0]) &&
      !hasImage(textOnly.requests[1]),
  );

  const key = await replyAfterFailures([{ status: 401, code: "invalid_api_key" }]);
  const keyText = KNOWN_FAILURES.find((f) => f.reason === "rejected API key")?.text("OpenAI");
  const notPermitted = KNOWN_FAILURES.find((f) => f.reason === "model or region not permitted");
  check(
    "ai",
    "A local 404 says the model needs pulling, not that an account is blocked",
    notPermitted?.text("Ollama", true).includes("pulling") === true &&
      notPermitted.text("OpenAI").includes("account"),
  );
  check(
    "openai",
    "an error with no recovery fails after one request",
    key.failed && key.requests.length === 1,
  );
  check(
    "ai",
    "the error notice names the provider from AI_MODEL",
    key.text === keyText && /OpenAI/.test(key.text),
  );

  const reset = await replyAfterFailures([{ network: true }]);
  check(
    "ai",
    "a dropped connection fails with the network notice",
    reset.failed && reset.requests.length === 1 && /OpenAI/.test(reset.text),
  );
}

/**
 * Verify the default model request: with AI_MODEL unset in plain mode, gpt-6-luna is asked
 * with reasoning off and no temperature, and a cut-off reply retries at low effort.
 */
async function checkDefaultModel(): Promise<void> {
  const saved = { BOT_MODE: process.env.BOT_MODE, AI_MODEL: process.env.AI_MODEL };
  delete process.env.BOT_MODE;
  delete process.env.AI_MODEL;
  try {
    const cut = await replyAfterFailures([
      { choice: { message: { content: "" }, finish_reason: "length" } },
    ]);
    const [first, retry] = cut.bodies;
    check(
      "openai",
      "the default model is gpt-6-luna with reasoning off and no temperature",
      first?.model === "gpt-6-luna" &&
        first.reasoning_effort === "none" &&
        first.temperature === undefined,
    );
    check(
      "openai",
      "a cut-off gpt-6 reply retries with a bigger cap and reasoning still off",
      !cut.failed &&
        retry?.reasoning_effort === "none" &&
        retry.max_completion_tokens === (first?.max_completion_tokens as number) * 2,
    );
    process.env.AI_MODEL = "openai:ft:gpt-6-luna:smoke::abc123";
    const [ftBody] = (await replyAfterFailures([])).bodies;
    check(
      "openai",
      "a gpt-6 fine-tune also gets reasoning off",
      ftBody?.model === "ft:gpt-6-luna:smoke::abc123" &&
        ftBody.reasoning_effort === "none" &&
        ftBody.temperature === undefined,
    );
    process.env.AI_MODEL = "openai:gpt-4o";
    const [plainBody] = (await replyAfterFailures([])).bodies;
    check(
      "openai",
      "a non-reasoning model gets a temperature and no reasoning effort",
      plainBody?.temperature === 0.8 && plainBody.reasoning_effort === undefined,
    );
  } finally {
    for (const [key, value] of Object.entries(saved)) {
      if (value === undefined) delete process.env[key];
      else process.env[key] = value;
    }
  }
}

/**
 * Verify the fine-tuned path in {@link generateReply}: the fine-tuned model is requested with
 * sampling settings, images are dropped when it has no vision, and a missing fine-tune falls
 * back to the base model. The env is set only for the duration of the check.
 */
async function checkFineTunedModel(): Promise<void> {
  const saved = {
    BOT_MODE: process.env.BOT_MODE,
    FINE_TUNE_NAME: process.env.FINE_TUNE_NAME,
    FINE_TUNED_MODEL_NAME: process.env.FINE_TUNED_MODEL_NAME,
    FINE_TUNED_SUPPORTS_VISION: process.env.FINE_TUNED_SUPPORTS_VISION,
    AI_MODEL: process.env.AI_MODEL,
  };
  process.env.BOT_MODE = "finetune";
  process.env.FINE_TUNE_NAME = "Lisa";
  process.env.FINE_TUNED_MODEL_NAME = "ft:gpt-4.1-mini-2025-04-14:smoke::abc123";
  delete process.env.FINE_TUNED_SUPPORTS_VISION;
  process.env.AI_MODEL = "openai:gpt-4o";
  try {
    const plain = await replyAfterFailures([]);
    const [body] = plain.bodies;
    check(
      "openai",
      "a fine-tuned model is requested with temperature and without images",
      !plain.failed &&
        body?.model === "ft:gpt-4.1-mini-2025-04-14:smoke::abc123" &&
        body.temperature === 0.8 &&
        !JSON.stringify(body.messages).includes('"image_url"'),
    );

    const missing = await replyAfterFailures([{ status: 404, code: "model_not_found" }]);
    check(
      "openai",
      "a missing fine-tuned model falls back to the base model",
      !missing.failed && missing.bodies.length === 2 && missing.bodies[1]?.model === "gpt-4o",
    );
    const systemOf = (messages: unknown[] | undefined): string => {
      const first = messages?.[0] as { content?: unknown } | undefined;
      return typeof first?.content === "string" ? first.content : "";
    };
    const trainingLine = FINE_TUNE_SYSTEM_TEMPLATE.replace("{display_name}", "Lisa");
    check(
      "openai",
      "the fallback request swaps the training-line prompt for the base model's",
      systemOf(missing.requests[0]).startsWith(trainingLine) &&
        systemOf(missing.requests[1]).startsWith("You are Clone, hanging out"),
    );
  } finally {
    for (const [key, value] of Object.entries(saved)) {
      if (value === undefined) delete process.env[key];
      else process.env[key] = value;
    }
  }
}

/**
 * Verify {@link resolveBotMode} reads BOT_MODE case-insensitively, defaults to plain and
 * rejects an unknown value. BOT_MODE is restored after each case.
 */
function checkBotMode(): void {
  const saved = process.env.BOT_MODE;
  const withMode = (value: string | undefined, fn: () => unknown): unknown => {
    if (value === undefined) delete process.env.BOT_MODE;
    else process.env.BOT_MODE = value;
    try {
      return fn();
    } finally {
      if (saved === undefined) delete process.env.BOT_MODE;
      else process.env.BOT_MODE = saved;
    }
  };
  check("mode", "BOT_MODE=persona is persona", withMode("persona", resolveBotMode) === "persona");
  check(
    "mode",
    "BOT_MODE is case-insensitive",
    withMode("FineTune", resolveBotMode) === "finetune",
  );
  check(
    "mode",
    "an unknown BOT_MODE throws",
    withMode("fintune", () => throws(resolveBotMode)) === true,
  );
  check("mode", "unset BOT_MODE is plain", withMode(undefined, resolveBotMode) === "plain");
}

/**
 * Verify the boot log's version helpers: the version is read from package.json even from a
 * nested folder, and only a real commit hash is shortened.
 */
function checkVersion(): void {
  const expected = (JSON.parse(readFileSync("package.json", "utf-8")) as { version: string })
    .version;
  check(
    "version",
    "the version is found by climbing to package.json",
    botVersion() === expected && findVersion(path.resolve("src/utils")) === expected,
  );
  check(
    "version",
    "commit hashes shorten to 7 characters and junk is rejected",
    shortCommit("4fe1f65b7ec9abc") === "4fe1f65" &&
      shortCommit("not a sha") === undefined &&
      shortCommit(undefined) === undefined,
  );
}

/**
 * Verify the fine-tune static prompt opens with the exact training line and carries no
 * persona, length rule or formatting guide, which could only pull its short replies longer.
 */
function checkFineTunePrompt(): void {
  const saved = process.env.FINE_TUNE_NAME;
  process.env.FINE_TUNE_NAME = "Lisa";
  try {
    const system = getSystemPrompt("Botty", "finetune");
    check(
      "prompt",
      "fine-tune prompt opens with the training line, without persona, length rule or guide",
      system.startsWith("You are a chatbot that replies in the style of Lisa.\n") &&
        !system.includes("<persona>") &&
        !system.includes("Length:") &&
        !system.includes("**bold**") &&
        !system.includes("\\[ ... \\]"),
    );
  } finally {
    if (saved === undefined) delete process.env.FINE_TUNE_NAME;
    else process.env.FINE_TUNE_NAME = saved;
  }
}

/** Verify {@link normalisePersonaText} strips markdown leftovers but leaves snake_case. */
function checkPersonaText(): void {
  const cleaned = normalisePersonaText('**You** said \\"hi\\" — ok  \n*again* it’s “fine”');
  check(
    "persona",
    "escaped quotes, emphasis, dashes, curly quotes and trailing spaces are cleaned and listed",
    cleaned.text === 'You said "hi" - ok\nagain it\'s "fine"' &&
      [
        "escaped quotes",
        "emphasis markers",
        "em/en dashes",
        "curly quotes",
        "trailing spaces",
      ].every((fix) => cleaned.fixes.includes(fix)),
  );
  const untouched = normalisePersonaText("snake_case_name and 2 * 3 * 4");
  check(
    "persona",
    "single underscores and spaced asterisks are left alone",
    untouched.text === "snake_case_name and 2 * 3 * 4" && untouched.fixes.length === 0,
  );
}

/**
 * Verify {@link validatePersona} coerces an unquoted ID and a missing description outside
 * persona mode, and stays strict about the description in it.
 */
function checkPersonaValidation(): void {
  const lenient = validatePersona({ cloneUserId: 123 }, "p.json", false);
  check(
    "persona",
    "outside persona mode a numeric cloneUserId is stringified and a missing description is empty",
    lenient.cloneUserId === "123" && lenient.baseDescription === "",
  );
  check(
    "persona",
    "the optional name is kept when it is a string",
    validatePersona({ name: " Lisa " }, "p.json", false).name === "Lisa",
  );
  check(
    "persona",
    "in persona mode a missing description still throws",
    throws(() => validatePersona({}, "p.json", true)),
  );
  check(
    "persona",
    "a non-object file always throws",
    throws(() => validatePersona([], "p.json")),
  );
}

/**
 * Verify {@link typingStats} measures reply shares with links stripped, {@link voiceRule} states
 * them, and {@link pushbackExchanges} finds an insult aimed at the person but not their own.
 */
function checkVoiceStats(): void {
  const replies = [
    "hop on",
    "nah, later",
    "you coming?\nnow",
    "lol 😭",
    "https://x.co/a?b,c my bad",
  ];
  const stats = typingStats(replies.map((reply) => ({ context: [], reply })));
  check(
    "voice",
    "reply shares count each reply once and ignore commas and ? inside links",
    stats.replies === 5 &&
      stats.comma === 0.2 &&
      stats.question === 0.2 &&
      stats.multiLine === 0.2 &&
      stats.emoji === 0.2 &&
      stats.laugh === 0.2 &&
      stats.apology === 0.2,
  );
  const rule = voiceRule({ ...stats, laugh: 0, emoji: 0.004 }, "Clone");
  check(
    "voice",
    "the length line states the measured rates, with rare and none worded plainly",
    rule.includes("measured over 5 of Clone's real replies") &&
      rule.includes("20% contain a comma") &&
      rule.includes("under 1% have an emoji") &&
      rule.includes("none laugh"),
  );
  const named = voiceRule({ ...stats, capitalStart: 0.32 }, "Clone", 0.06);
  check(
    "voice",
    "the length line gives the capital and naming rates and says the rare habits are mostly absent",
    named.includes("32% start with a capital letter") &&
      named.includes("6% name the person they answer") &&
      named.includes("20% apologise") &&
      named.includes("most should have no comma, question, emoji, laugh, apology or name at all"),
  );
  const ex = (from: string, text: string): ExampleExchange => ({
    context: [{ name: from, text }],
    reply: "so yes",
  });
  const found = pushbackExchanges(
    [
      ex("wobkobi", "kys"),
      ex("wobkobi", "you’re wrong"),
      ex("abuffaloherd", "shut up"),
      ex("wobkobi", "hop on"),
    ],
    "abuffaloherd",
  );
  check(
    "voice",
    "pushback finds insults aimed at the person, not their own or ordinary lines",
    found.map((e) => e.context[0]!.text).join("|") === "kys|you’re wrong",
  );
}

/**
 * Verify that {@link insultIncidents} finds answered and ignored insults aimed at the person and
 * nobody else, and that measured reactions are shared, validated and put in the prompt.
 */
function checkInsultReactions(): void {
  const t0 = Date.parse("2026-01-01T00:00:00Z");
  let id = 0;
  const msg = (author: string, sec: number, content: string, mentions?: string[]): DceMessage => ({
    id: String(++id),
    type: "Default",
    timestamp: new Date(t0 + sec * 1000).toISOString(),
    content,
    author: { id: author, name: `user${author}` },
    mentions: mentions?.map((m) => ({ id: m, name: `user${m}` })),
  });
  const found = insultIncidents(
    {
      messages: [
        msg("1", 0, "hop on"),
        msg("2", 10, "kys"),
        msg("1", 30, "nah you first"),
        msg("1", 40, "coward"),
        msg("1", 105, "ok"),
        msg("2", 110, "shut up"),
        msg("2", 120, "fuck up"),
        msg("3", 130, "you're wrong", ["4"]),
        msg("2", 2000, "loser"),
      ],
    },
    "1",
  );
  check(
    "insults",
    "insults are found answered (whole burst) or ignored, a spam run counts once, and lines at others or while away don't count",
    found.length === 2 &&
      found[0]!.kys &&
      found[0]!.answer === "nah you first\ncoward" &&
      found[1]!.insult.text === "fuck up" &&
      found[1]!.answer === undefined,
  );
  const run = insultIncidents(
    {
      messages: [
        msg("1", 3000, "gg"),
        msg("2", 3010, "loser"),
        msg("2", 3020, "shut up", ["1"]),
        msg("1", 3030, "nah"),
      ],
    },
    "1",
  );
  check(
    "insults",
    "a run of insults the person then answers counts once, not once per insult",
    run.length === 1 && run[0]!.insult.text === "shut up" && run[0]!.answer === "nah",
  );

  const shares = reactionShares(["hitBack", null, "ignore", "hitBack"]);
  check(
    "insults",
    "shares leave out what wasn't an insult",
    shares?.n === 3 && Math.abs(shares.shares.hitBack - 2 / 3) < 1e-9 && shares.shares.hurt === 0,
  );
  const measured = { hitBack: 0.5, brushOff: 0, hurt: 0.25, concede: 0, ignore: 0.25 };
  const base = { cloneUserId: "1", baseDescription: "x" };
  const kept = validatePersona(
    { ...base, insultReactions: { n: 4, shares: measured, kys: { n: 2, shares: { hitBack: 1 } } } },
    "p.json",
    true,
  );
  const dropped = validatePersona({ ...base, insultReactions: { n: 4 } }, "p.json", true);
  check(
    "insults",
    "measured reactions load, and a malformed part is dropped rather than failing the persona",
    kept.insultReactions?.n === 4 && !kept.insultReactions.kys && !dropped.insultReactions,
  );
  const slurKept = validatePersona(
    { ...base, insultReactions: { n: 4, shares: measured, slurBack: { n: 6, share: 0.5 } } },
    "p.json",
    true,
  );
  const slurDropped = validatePersona(
    { ...base, insultReactions: { n: 4, shares: measured, slurBack: { n: "6" } } },
    "p.json",
    true,
  );
  const slurRule = insultRule({ n: 4, shares: measured, slurBack: { n: 6, share: 0.5 } }, "Clone");
  check(
    "insults",
    "a measured slur-back rate loads and is stated; without one the rule falls back to the persona",
    slurKept.insultReactions?.slurBack?.share === 0.5 &&
      slurDropped.insultReactions?.n === 4 &&
      !slurDropped.insultReactions.slurBack &&
      slurRule.includes("over 6 real times they threw one back 50%") &&
      insultRule({ n: 4, shares: measured }, "Clone").includes("if the persona says you use them"),
  );
  const rule = insultRule({ n: 4, shares: measured }, "Clone");
  check(
    "insults",
    "the prompt sets hit-back at about twice the measured rate, answers a passing jab's point, and always answers",
    rule.includes("over 4 real times") &&
      rule.includes("hit back about twice as often as they did, never every time") &&
      rule.includes("only a message that is just an insult gets a full counterattack") &&
      rule.includes("hit back 50%") &&
      rule.includes("ignored it 25%") &&
      rule.includes("You always reply") &&
      !rule.includes("[IGNORE]"),
  );
}

/**
 * Verify the builder's phrase stats: a habit used across days ranks, a one-day burst and a word
 * everyone uses don't, a longer habit replaces its own fragment and keeps its rate and who it
 * answered, and quotes are counted per part of a burst.
 */
function checkPhraseStats(): void {
  const messages: PhraseMessage[] = [];
  for (let d = 1; d <= 5; d++) {
    const day = `2026-01-0${d}`;
    messages.push({ authorId: "me", text: "bro what are you on about", day, toId: "you" });
    messages.push({ authorId: "me", text: "lol ok", day });
    messages.push({ authorId: "you", text: "lol nice", day });
    messages.push({ authorId: "you", text: "lol", day });
    // Background chatter, so the group's per-message rate is realistic
    for (let i = 0; i < 4; i++) messages.push({ authorId: "you", text: "ok cool", day });
  }
  // A bit repeated five times, all on one day
  for (let i = 0; i < 5; i++)
    messages.push({ authorId: "me", text: "hot fetus", day: "2026-01-09" });
  const stats = repeatedPhrases(() => messages, "me");
  const phrases = stats.map((p) => p.phrase);
  const bro = stats.find((p) => p.phrase === "bro what are you on about");
  check(
    "phrases",
    "a joined phrase keeps its rate per message and who it answered",
    bro?.uses === 5 && bro.oneIn === 3 && bro.to[0]?.id === "you" && bro.to[0].uses === 5,
  );
  check(
    "phrases",
    "a phrase used on several days ranks, as its longest form",
    phrases.includes("bro what are you on about") && !phrases.includes("bro what"),
  );
  check(
    "phrases",
    "a one-day bit and a word the whole group uses don't count as habits",
    !phrases.includes("hot fetus") && !phrases.includes("lol"),
  );
  check(
    "phrases",
    "emote names, links and mentions are not words",
    phraseWords(":asuza_laugh: lol @bob https://x.co/a :yay:").join(" ") === "lol",
  );
  const counts = countQuotes(
    'You say “bro what / are you on about” and "hot fetus" and “never said” and “lisacat”.',
    ["Bro what", "are you on   about", "bro what", "hot fetus", ":lisacat: :lisacat: :lisacat:"],
  );
  check(
    "phrases",
    "quotes are counted per burst part, ignoring case, spacing and emote names; unseen ones are 0",
    counts.map((c) => c.uses).join(",") === "1,1,0,0",
  );
}

/**
 * Verify {@link buildReplyChain} follows replyToId links only, so a sibling branch of the
 * same thread is neither in the prompt nor deduplicated out of memory.
 */
function checkReplyChain(): void {
  const turn = (id: string, role: "user" | "assistant", replyToId?: string): ChatMessage => ({
    id,
    role,
    name: role === "user" ? "alice" : "Bot",
    displayName: role === "user" ? "Alice" : "Bot",
    content: `msg ${id}`,
    replyToId,
  });
  const thread = new Map<string, ChatMessage>([
    ["1", turn("1", "user")],
    ["2", turn("2", "assistant", "1")],
    ["3", turn("3", "user", "2")],
    ["4", turn("4", "assistant", "3")],
    ["5", turn("5", "user", "2")],
  ]);
  const chain = buildReplyChain(thread, "5");
  check(
    "chain",
    "the chain holds the current branch only, oldest turn first",
    chain.ids.join() === "5,2,1" &&
      chain.turns.map((t) => t.role).join() === "user,assistant" &&
      chain.turns[0]?.content === "Alice: msg 1",
  );
  thread.set("1", turn("1", "user", "5"));
  check("chain", "a replyToId loop terminates", buildReplyChain(thread, "5").ids.length === 3);
}

/**
 * Build a small in-memory example bank. Each reply is the axis its vector points along, so
 * which examples a query picks is predictable.
 * @returns The bank.
 */
function fixtureBank(): ExampleBank {
  const unit = (i: number): number[] => [0, 1, 2, 3].map((d) => (d === i ? 1 : 0));
  return parseExampleBank(
    {
      version: 1,
      embeddingModel: "text-embedding-3-small",
      dimensions: 4,
      builtAt: "2026-12-11T00:00:00Z",
      name: "Clone",
      examples: ["zero", "one", "two", "three"].map((reply, i) => ({
        context: [{ name: "Alice", text: `ask ${i}` }],
        reply,
        vec: encodeVector(unit(i)),
      })),
    },
    "fixture.json",
  );
}

/**
 * Verify the DiscordChatExporter parser: bursts merge, a Discord reply is the context,
 * preceding chat is used otherwise, link-only and bot-only messages are dropped, mentions and
 * emotes are rewritten, and a name resolves to one ID.
 */
function checkExchangeBuilder(): void {
  const at = (s: number): string => new Date(Date.UTC(2026, 0, 1, 0, 0, s)).toISOString();
  const alice = { id: "1", name: "alice", nickname: "Alice" };
  const bob = { id: "2", name: "bob" };
  const bot = { id: "9", name: "somebot", isBot: true };
  const channel: DceExport = {
    messages: [
      { id: "a", type: "Default", timestamp: at(0), content: "anyone up", author: bob },
      { id: "b", type: "Default", timestamp: at(5), content: "beep", author: bot },
      { id: "c", type: "Default", timestamp: at(10), content: "yeah", author: alice },
      {
        id: "d",
        type: "Default",
        timestamp: at(20),
        content: "whats up <@2> <:pog:123>",
        author: alice,
        mentions: [{ id: "2", name: "bob" }],
      },
      { id: "e", type: "Default", timestamp: at(200), content: "look", author: bob },
      {
        id: "f",
        type: "Reply",
        timestamp: at(210),
        content: "nah",
        author: alice,
        reference: { messageId: "a" },
      },
      { id: "g", type: "Default", timestamp: at(400), content: "https://x.y/z", author: alice },
      {
        id: "h",
        type: "ChannelPinnedMessage",
        timestamp: at(500),
        content: "pinned",
        author: alice,
      },
    ],
  };
  const exchanges = buildExchanges(channel, "1");
  check(
    "persona",
    "a burst under a minute apart is one reply with mentions and emotes rewritten",
    exchanges[0]?.reply === "yeah\nwhats up @bob :pog:",
  );
  check(
    "persona",
    "context is the chat just before a burst, bots skipped",
    exchanges[0]?.context.map((l) => l.text).join("|") === "anyone up",
  );
  const relayed = buildExchanges(
    {
      messages: [
        { id: "r1", type: "Default", timestamp: at(0), content: "lol", author: alice },
        {
          id: "r2",
          type: "Default",
          timestamp: at(5),
          content: "from @bob\n\nlook https://fixupx.com/a/1",
          author: bot,
        },
        {
          id: "r3",
          type: "Default",
          timestamp: at(10),
          content: "omg @Alice",
          author: alice,
          mentions: [alice],
        },
        {
          id: "r4",
          type: "Default",
          timestamp: at(15),
          content: "from @Alice\n\nhttps://fixupx.com/b/2",
          author: bot,
        },
      ],
    },
    "1",
  );
  check(
    "persona",
    "a link bot's repost counts as the sharer's message; nickname mentions become usernames",
    relayed[1]?.context[0]?.name === "bob" &&
      relayed[1].context[0].text === "look https://fixupx.com/a/1" &&
      relayed[1].reply === "omg @alice\nhttps://fixupx.com/b/2",
  );
  check(
    "persona",
    "a Discord reply takes the replied-to message as its only context",
    exchanges[1]?.reply === "nah" &&
      exchanges[1].context.length === 1 &&
      exchanges[1].context[0]?.text === "anyone up",
  );
  check("persona", "link-only and non-chat messages are dropped", exchanges.length === 2);
  check(
    "persona",
    "a nickname resolves to the one ID that uses it, named by username",
    resolveTarget([channel], "ALICE").id === "1" && resolveTarget([channel], "1").name === "alice",
  );
  check(
    "persona",
    "an unknown name throws",
    throws(() => resolveTarget([channel], "carol")),
  );

  // Streamed parse: text full of JSON syntax, split mid-escape and mid-character
  const tricky = '}] "messages": [ {\\ \u{1f525} \n';
  const file = JSON.stringify(
    {
      guild: { name: "g", messages: [{ id: "decoy" }] },
      channel: { id: "c1", name: "c", topic: "{ not a key }" },
      messages: [
        ...channel.messages,
        {
          id: "j",
          type: "Default",
          timestamp: at(950),
          content: tricky,
          author: alice,
          attachments: [{ url: "x" }],
        },
      ],
      messageCount: channel.messages.length + 1,
    },
    null,
    2,
  );
  const streamed = (size: number): DceExport => {
    const parser = new DceExportParser();
    for (let i = 0; i < file.length; i += size) parser.push(file.slice(i, i + size));
    return parser.finish();
  };
  const ok = [1, 7, file.length].every((size) => {
    const parsed = streamed(size);
    return (
      parsed.channel?.id === "c1" &&
      parsed.messages.length === channel.messages.length + 1 &&
      parsed.messages.at(-1)?.content === tricky &&
      parsed.messages[5]?.reference?.messageId === "a" &&
      !("attachments" in parsed.messages.at(-1)!)
    );
  });
  check("persona", "a streamed export parses the same at any chunk size, channel ID included", ok);
  check(
    "persona",
    "the newest snowflake is found numerically, not by string order",
    newestId(["99", "100", "1000000000000000000"]) === "1000000000000000000" &&
      newestId(["900", "1000"]) === "1000" &&
      newestId([]) === undefined,
  );
  check(
    "persona",
    "a truncated or non-export stream throws",
    throws(() => {
      const parser = new DceExportParser();
      parser.push(file.slice(0, file.length / 2));
      parser.finish();
    }) && throws(() => new DceExportParser().finish()),
  );
  const dupes: DceExport = {
    messages: [
      ...channel.messages,
      { id: "i", type: "Default", timestamp: at(900), content: "nah", author: alice },
    ],
  };
  check(
    "persona",
    "duplicate replies keep only the newest, newest first",
    collectExchanges([dupes], "1", 10).filter((e) => e.reply === "nah").length === 1 &&
      collectExchanges([dupes], "1", 10)[0]?.reply === "nah",
  );
}

/**
 * Verify the boot catch-up: messages after the bank's last one are read across pages, the
 * clone's new replies (a link bot's repost included) are embedded and added newest first, a
 * reply already in the bank is skipped, the saved place moves on, and a failed embedding
 * saves nothing so the same messages are read again next time.
 */
async function checkBankCatchUp(): Promise<void> {
  const dir = mkdtempSync(path.join(tmpdir(), "smoke-catchup-"));
  const file = path.join(dir, "persona-examples.json");
  const peopleFile = path.join(dir, "people.json");
  const before = activeExampleBank();
  const clone = { id: "1", username: "clone_user", bot: false };
  const friend = { id: "2", username: "friend_99", bot: false };
  const relayBot = { id: "3", username: "linkbot", bot: true };
  const users = new Collection<string, typeof clone>([[clone.id, clone]]);
  const empty = new Collection<string, typeof clone>();
  const posts: Message[] = [];
  const post = (
    id: number,
    author: typeof clone,
    content: string,
    extra: { replyTo?: number; mentions?: typeof users } = {},
  ): void => {
    posts.push({
      id: String(id),
      type: extra.replyTo ? MessageType.Reply : MessageType.Default,
      // Ten minutes apart, so no two messages merge into one burst
      createdAt: new Date(Date.UTC(2026, 11, 12) + id * 600_000),
      content,
      author,
      member: null,
      mentions: { users: extra.mentions ?? empty },
      reference: extra.replyTo ? { messageId: String(extra.replyTo) } : null,
      client: { users: { cache: new Map() } },
    } as unknown as Message);
  };
  for (let id = 101; id <= 250; id++) {
    if (id === 151) post(id, clone, "yeah keen", { replyTo: 150 });
    else if (id === 160) post(id, clone, "Old one");
    else if (id === 170)
      post(id, relayBot, "from <@1>\n\nhttps://x.example/y check this", { mentions: users });
    else post(id, friend, id === 150 ? "you coming tonight?" : `filler ${id}`);
  }
  let fetches = 0;
  const channel = {
    guildId: "g1",
    isTextBased: () => true,
    messages: {
      fetch: ({ after, limit }: { after: string; limit: number }) => {
        fetches++;
        const page = posts
          .filter((m) => BigInt(m.id) > BigInt(after))
          .slice(0, limit)
          .reverse();
        return Promise.resolve(new Collection(page.map((m) => [m.id, m])));
      },
    },
  };
  const client = {
    channels: {
      fetch: (id: string) =>
        Promise.resolve(
          ["900", "901"].includes(id)
            ? channel
            : id === "902"
              ? { ...channel, guildId: "g2" }
              : id === "903"
                ? { ...channel, messages: { fetch: () => Promise.reject(new Error("50001")) } }
                : null,
        ),
    },
  } as unknown as Client;
  let embedded = 0;
  const openai: AiClient = {
    complete: () => Promise.reject(new Error("unused")),
    embed: ({ texts }) => {
      embedded += texts.length;
      return Promise.resolve(texts.map(() => Float32Array.from([1, 0, 0, 0])));
    },
  };
  const broken: AiClient = {
    complete: () => Promise.reject(new Error("unused")),
    embed: () => Promise.reject(new Error("down")),
  };
  writeFileSync(
    file,
    JSON.stringify({
      version: 1,
      embeddingModel: "test-embed",
      dimensions: 4,
      builtAt: "2026-12-11T00:00:00.000Z",
      name: "clone_user",
      sources: [{ channelId: "900", lastMessageId: "100" }],
      examples: [{ context: [], reply: "old one", vec: encodeVector([0, 1, 0, 0]) }],
    }),
  );
  interface BankFile {
    sources: { lastMessageId: string }[];
    examples: { reply: string; context: { name: string }[] }[];
    updatedAt?: string;
  }
  const readBank = (): BankFile => JSON.parse(readFileSync(file, "utf-8")) as BankFile;
  try {
    const added = await catchUpExampleBank(client, openai, "1", file, peopleFile);
    const saved = readBank();
    check(
      "persona",
      "catch-up reads every page after the saved place and adds the clone's new replies, newest first",
      added === 2 &&
        fetches === 2 &&
        embedded === 2 &&
        saved.examples.map((e) => e.reply).join("|") ===
          "https://x.example/y check this|yeah keen|old one" &&
        saved.examples[1]?.context[0]?.name === "friend_99" &&
        saved.sources[0]?.lastMessageId === "250" &&
        !!saved.updatedAt &&
        activeExampleBank()?.examples.length === 3,
    );
    check(
      "persona",
      "a link bot's repost counts as the clone's, and a reply already in the bank is skipped",
      saved.examples.filter((e) => e.reply.toLowerCase() === "old one").length === 1 &&
        saved.examples[0]?.reply === "https://x.example/y check this",
    );
    check(
      "persona",
      "nothing new since the saved place adds nothing",
      (await catchUpExampleBank(client, openai, "1", file, peopleFile)) === 0 &&
        readBank().examples.length === 3,
    );
    post(251, clone, "fresh take");
    const untouched = readFileSync(file, "utf-8");
    check(
      "persona",
      "a failed embedding saves nothing, so the messages are read again next boot",
      (await catchUpExampleBank(client, broken, "1", file, peopleFile).then(
        () => false,
        () => true,
      )) && readFileSync(file, "utf-8") === untouched,
    );
    const followed = await catchUpExampleBank(client, openai, "1", file, peopleFile, [
      { channelId: "901", guildId: "g1", lastMessageId: "240" },
      { channelId: "900", guildId: "g1", lastMessageId: "1" },
      { channelId: "902", guildId: "g2", lastMessageId: "240" },
      { channelId: "903", guildId: "g1", lastMessageId: "240" },
    ]);
    const sources = readBank().sources as { channelId: string; lastMessageId: string }[];
    check(
      "persona",
      "a new channel in the bank's server is followed, one elsewhere isn't, and one that can't be read doesn't stop the rest",
      followed === 1 &&
        sources.map((s) => `${s.channelId}:${s.lastMessageId}`).join() ===
          "900:251,901:251,903:240",
    );
    check(
      "persona",
      "novel exchanges drop repeats among themselves and against the bank",
      novelExchanges(
        [
          { context: [], reply: "A", at: 1 },
          { context: [], reply: "a", at: 2 },
          { context: [], reply: "b", at: 3 },
        ],
        [{ context: [], reply: "B", vec: "" }],
      )
        .map((e) => e.reply)
        .join() === "a",
    );
  } finally {
    setExampleBank(before);
    rmSync(dir, { recursive: true, force: true });
  }
}

/**
 * Verify example selection: the nearest examples come back, a failed embedding still yields
 * random picks, and a missing or malformed bank throws.
 */
async function checkExampleBank(): Promise<void> {
  const bank = fixtureBank();
  const cut = parseExampleBank(
    {
      version: 1,
      embeddingModel: "text-embedding-3-small",
      dimensions: 1,
      name: "Clone",
      examples: [
        { context: [{ name: "A", text: "lol \uD83D" }], reply: "ok", vec: encodeVector([1]) },
      ],
    },
    "cut.json",
  );
  check(
    "persona",
    "half an emoji in a bank becomes a replacement character, so the API accepts the request",
    cut.examples[0]?.context[0]?.text === "lol \uFFFD",
  );
  const near = selectExamples(bank, Float32Array.from([0, 0, 1, 0]), { similar: 1, random: 0 });
  check("persona", "the closest example is picked", near.length === 1 && near[0]?.reply === "two");
  const mixed = selectExamples(bank, Float32Array.from([1, 0, 0, 0]), { similar: 1, random: 2 });
  check(
    "persona",
    "random picks are added without repeats",
    mixed.length === 3 &&
      new Set(mixed.map((e) => e.reply)).size === 3 &&
      mixed.some((e) => e.reply === "zero"),
  );
  const broken: AiClient = {
    complete: () => Promise.reject(new Error("unused")),
    embed: () => Promise.reject(new Error("down")),
  };
  const fallback = await pickExamples(broken, bank, "hi");
  check("persona", "a failed query embedding falls back to random examples", fallback.length === 4);
  check(
    "persona",
    "a missing bank file throws",
    throws(() => loadExampleBank(path.join(tmpdir(), "no-such-bank.json"))),
  );
  check(
    "persona",
    "a vector of the wrong length throws",
    throws(() =>
      parseExampleBank(
        {
          version: 1,
          embeddingModel: "m",
          dimensions: 8,
          examples: [{ context: [], reply: "x", vec: encodeVector([1, 0]) }],
        },
        "bad.json",
      ),
    ),
  );
  check(
    "persona",
    "a query of the wrong length still gets the full count, all random",
    selectExamples(bank, Float32Array.from([1, 0]), { similar: 2, random: 1 }).length === 3,
  );
  check(
    "persona",
    "an example with no reply or a malformed context line throws at load",
    throws(() =>
      parseExampleBank(
        {
          version: 1,
          embeddingModel: "m",
          dimensions: 2,
          examples: [{ context: [{ name: "a" }], reply: "x", vec: encodeVector([1, 0]) }],
        },
        "bad.json",
      ),
    ),
  );
  check(
    "persona",
    "a raw mention tag in an example reply cannot ping anyone",
    (formatExampleBlock([{ context: [], reply: "hi <@123>" }], "Clone") ?? "").includes(
      "Clone: hi @someone",
    ),
  );
  const shownTwice = formatExampleBlock(
    [
      { context: [], reply: "Same  Line" },
      { context: [], reply: "same line\nplus a new one" },
      { context: [], reply: "unrelated" },
    ],
    "Clone",
    ["same line"],
  );
  check(
    "persona",
    "an example already shown as a style sample is skipped; a burst with new lines is kept",
    !!shownTwice &&
      !shownTwice.includes("Clone: Same  Line") &&
      shownTwice.includes("plus a new one") &&
      shownTwice.includes("unrelated"),
  );
  const block = formatExampleBlock(near, "Clone") ?? "";
  check(
    "persona",
    "the examples block quotes context then the clone's reply",
    block.startsWith("<examples>") && block.includes("Alice: ask 2\nClone: two"),
  );
  check(
    "persona",
    "the example query keeps the last turns and the current message",
    exampleQuery(
      [
        { role: "user", content: "Alice: one" },
        { role: "assistant", content: "two" },
      ],
      "Alice: three",
      "Bot",
    ) === "Alice: one\nBot: two\nAlice: three",
  );
}

/** Verify each style rule, and that URLs and Discord tokens survive lowercasing. */
function checkStyleRules(): void {
  check(
    "persona",
    "lowercase leaves URLs and emote tokens alone",
    applyStyleRules("Look At https://X.com/AbC <:Pog:1>", { lowercase: true }) ===
      "look at https://X.com/AbC <:Pog:1>",
  );
  check(
    "persona",
    "a single trailing full stop goes, an ellipsis stays",
    applyStyleRules("ok.\nwait...\nfine. ", { stripTrailingPeriod: true }) === "ok\nwait...\nfine ",
  );
  check(
    "persona",
    "dashes become commas, or vanish at the start of a line",
    applyStyleRules("so — yeah\n— nope", { stripDashes: true }) === "so, yeah\nnope",
  );
  check(
    "persona",
    "commas go but digit groups and links keep theirs",
    applyStyleRules("yeah, 1,000 of them , https://x.co/a,b", { stripCommas: true }) ===
      "yeah 1,000 of them https://x.co/a,b",
  );
  check(
    "persona",
    "line starts follow the measured capital rate, leaving links and shouted words alone",
    matchCapitalStart("yeah\nOk then\nhttps://x.co\nLOL", 1) ===
      "Yeah\nOk then\nhttps://x.co\nLOL" &&
      matchCapitalStart("Yeah\nI'm in", 0) === "yeah\ni'm in" &&
      matchCapitalStart("here\n```js\nconst X = 1\n``` Done\nok", 1) ===
        "Here\n```js\nconst X = 1\n``` Done\nOk",
  );
  check(
    "persona",
    "curly quotes and apostrophes are straightened",
    applyStyleRules("it’s “fine”", { straightQuotes: true }) === 'it\'s "fine"',
  );
  check(
    "persona",
    "curly quotes stay at the measured rate and are straightened otherwise",
    matchCurlyQuotes("it’s “fine”", 0.4, () => 0.3) === "it’s “fine”" &&
      matchCurlyQuotes("it’s “fine”", 0.4, () => 0.5) === 'it\'s "fine"' &&
      matchCurlyQuotes("it's fine", 0, () => 0.9) === "it's fine" &&
      typingStats([
        { context: [], reply: "it’s ok" },
        { context: [], reply: "it's ok" },
        { context: [], reply: "ok" },
      ]).curlyOfQuoted === 0.5,
  );
  const tally = { replies: 0, kept: 0 };
  const sent = Array.from({ length: 8 }, () => matchCommaShare("ok, sure, fine", 0.25, tally));
  check(
    "persona",
    "commas are held to the measured share across replies; digit groups and links don't count",
    sent.filter((r) => r.includes(",")).length === 2 &&
      sent.includes("ok sure fine") &&
      matchCommaShare("it cost 1,000", 0, tally) === "it cost 1,000" &&
      matchCommaShare("see https://x.io/a,b", 0, tally) === "see https://x.io/a,b" &&
      tally.replies === 10,
  );
  check(
    "persona",
    "sentences go on their own lines at the measured rate, never in code or abbreviations",
    matchLineBreaks("nah. that's wrong! ask him", 0.4, () => 0.3) ===
      "nah.\nthat's wrong!\nask him" &&
      matchLineBreaks("nah. that's wrong", 0.4, () => 0.5) === "nah. that's wrong" &&
      matchLineBreaks("nah\nthat's wrong. ok", 1, () => 0) === "nah\nthat's wrong. ok" &&
      matchLineBreaks("run `x. y` now. ok", 1, () => 0) === "run `x. y` now. ok" &&
      matchLineBreaks("e.g. this one... maybe", 1, () => 0) === "e.g. this one... maybe" &&
      matchLineBreaks('he said "no". then left', 1, () => 0) === 'he said "no".\nthen left' &&
      typingStats([
        { context: [], reply: "nah\nwrong" },
        { context: [], reply: "nah. wrong" },
        { context: [], reply: "ok" },
        { context: [], reply: "lol\n:clown:" },
      ]).splitOfMulti ===
        2 / 3,
  );
  check(
    "persona",
    "no rules leaves the text unchanged",
    applyStyleRules("Hi.", undefined) === "Hi.",
  );
  const all = { lowercase: true, stripTrailingPeriod: true, stripDashes: true };
  check(
    "persona",
    "code is untouched and its edges are not read as line ends",
    applyStyleRules("Use e.g. `npm CI` Here.\n```\nKeep. — This\n```", all) ===
      "use e.g. `npm CI` here\n```\nKeep. — This\n```",
  );
  check(
    "persona",
    "a dash between code spans becomes a comma, not nothing",
    applyStyleRules("`a` — `b`", { stripDashes: true }) === "`a`, `b`",
  );
  check(
    "persona",
    "number ranges keep their en dash; a dash after punctuation or at a line end goes",
    applyStyleRules("2020–2021\nok. — fine\nwait —", { stripDashes: true }) ===
      "2020–2021\nok. fine\nwait",
  );
}

/** Verify the persona-mode system prompt: examples rule, caricature section and its order. */
function checkPersonaPrompt(): void {
  const base = { cloneUserId: "", baseDescription: "desc", name: "Clone" };
  const faithful = getSystemPrompt("Bot", "persona", base);
  check(
    "persona",
    "persona mode explains <examples> and has no caricature section without one",
    faithful.includes("<examples> are real past exchanges by Clone") &&
      !faithful.includes("<caricature>"),
  );
  const loud = getSystemPrompt("Bot", "persona", { ...base, caricature: "turn it up" });
  check(
    "persona",
    "a caricature sits after the persona block",
    loud.indexOf("</persona>") < loud.indexOf("<caricature>") && loud.includes("turn it up"),
  );
  check(
    "persona",
    "the caricature turns up the edges while typing, catchphrases and pet topics stay real",
    loud.includes("turned up to 11") &&
      loud.includes("catchphrases, emotes and pet topics at their real rates") &&
      loud.includes("You are the caricature"),
  );
  check(
    "persona",
    "persona mode tells the bot to name people its own way, not a friend's",
    loud.includes("Never echo what others in the chat call someone") &&
      !getSystemPrompt("Bot", "plain", base).includes("Never echo what others"),
  );
  setExampleBank({ ...fixtureBank(), name: "clone_99" });
  try {
    check(
      "persona",
      "the clone's username is named so their own live lines aren't read as the bot's",
      getSystemPrompt("Bot", "persona", base).includes(
        "- Clone (username clone_99) is the real person you imitate.",
      ) && faithful.includes("<nicknames>"),
    );
    const measured = getSystemPrompt("Bot", "persona", base);
    check(
      "persona",
      "a loaded bank swaps the length line for measured rates, after the months-of-chat line",
      measured.includes("measured over 4 of Clone's real replies") &&
        measured.includes("The persona sums up months of Clone's chat") &&
        faithful.includes("Length: match how long"),
    );
  } finally {
    setExampleBank(null);
  }
  const savedLocale = process.env.BOT_LOCALE;
  try {
    delete process.env.BOT_LOCALE;
    const none = getSystemPrompt("Bot", "persona", base);
    process.env.BOT_LOCALE = "en-nz";
    const kiwi = getSystemPrompt("Bot", "persona", base);
    const plainKiwi = getSystemPrompt("Bot", "plain", base);
    check("locale", "no BOT_LOCALE adds no language line", !none.includes("Language:"));
    check("locale", "the tag is canonicalised", botLocale() === "en-NZ");
    check(
      "locale",
      "BOT_LOCALE names the region, its time and the slang guard in persona mode",
      kiwi.includes("Language: write English the way people in New Zealand do") &&
        kiwi.includes("New Zealand time") &&
        kiwi.includes("Only use slang the way your examples do"),
    );
    check(
      "locale",
      "plain mode gets the language line without the examples guard",
      plainKiwi.includes("people in New Zealand") && !plainKiwi.includes("your examples"),
    );
    check(
      "locale",
      "fine-tune mode is left alone",
      !getSystemPrompt("Bot", "finetune", base).includes("Language:"),
    );
    check(
      "locale",
      "a tag without a region asks only for the language",
      localeRule("de", false) === "Language: write in German.",
    );
    process.env.BOT_LOCALE = "en_NZ";
    check(
      "locale",
      "an invalid tag throws",
      throws(() => botLocale()),
    );
  } finally {
    if (savedLocale === undefined) delete process.env.BOT_LOCALE;
    else process.env.BOT_LOCALE = savedLocale;
  }
  check(
    "persona",
    "the fine-tune fallback prompt does not promise <examples>",
    !getSystemPrompt("Bot", "persona", base, false).includes("<examples>"),
  );
  check(
    "persona",
    "null optional fields count as absent",
    validatePersona({ baseDescription: "", caricature: null, examplesFile: null }, "p.json", true)
      .caricature === undefined,
  );
  check(
    "persona",
    "plain mode mentions neither examples nor caricature",
    !getSystemPrompt("Bot", "plain", { ...base, caricature: "x" }).match(/<examples>|<caricature>/),
  );
  check(
    "persona",
    "a non-string caricature throws",
    throws(() => validatePersona({ baseDescription: "", caricature: 5 }, "p.json", true)),
  );
  check(
    "persona",
    "a non-boolean style rule throws",
    throws(() =>
      validatePersona({ baseDescription: "", styleRules: { lowercase: "yes" } }, "p.json", true),
    ),
  );
  check(
    "persona",
    "valid optional fields are kept",
    validatePersona(
      {
        baseDescription: "",
        examplesFile: "bank.json",
        styleRules: { lowercase: true },
        caricature: "x",
      },
      "p.json",
      true,
    ).styleRules?.lowercase === true,
  );
}

/**
 * Verify the persona blocks don't repeat or leak into each other: style samples by scope and
 * ID, examples against lines already shown, memory against channel history, retrieval at a
 * thread's start, the prompt rules per mode, and a copied speaker label on the reply.
 */
function checkPersonaContext(): void {
  const entries: GeneralMemoryEntry[] = [
    { timestamp: 1, content: "legacy line" },
    { timestamp: 2, content: "dm secret", scope: "dm", messageId: "1" },
    { timestamp: 3, content: "guild line", scope: "g1", messageId: "2" },
    { timestamp: 4, content: "the message being answered", scope: "g1", messageId: "3" },
  ];
  const samples = pickStyleSamples(entries, "g1", new Set(["3"]));
  check(
    "persona",
    "a style sample from a DM never shows in a server, nor does the message being answered",
    samples.join("|") === "legacy line|guild line",
  );
  const padded = [
    { timestamp: 0, content: "kept", scope: "g1" },
    ...Array.from({ length: 6 }, (_, i) => ({ timestamp: i + 1, content: " ", scope: "g1" })),
  ];
  check(
    "persona",
    "empty clone messages don't use up style sample slots",
    pickStyleSamples(padded, "g1").join("|") === "kept",
  );

  const block = formatExampleBlock(
    [
      { context: [], reply: "yeah\nNah  THEN" },
      { context: [], reply: "fresh line" },
    ],
    "Clone",
    ["yeah\nnah then"],
  );
  check(
    "persona",
    "an example the clone just said in the thread or channel is skipped, across line breaks",
    !!block && !block.includes("Clone: yeah") && block.includes("Clone: fresh line"),
  );

  const history: HistoryMessage[] = [
    { id: "50", authorId: "u1", speaker: "alice", content: "lunch?", line: "alice: lunch?" },
    { id: "51", authorId: "bot", speaker: "You", content: "sure", line: "You: sure" },
  ];
  check(
    "persona",
    "at a thread's start the example query uses channel history, the bot's lines as the clone",
    exampleQuery([], "bob: where", "Clone", history) === "alice: lunch?\nClone: sure\nbob: where",
  );
  check(
    "persona",
    "mid-thread the example query ignores channel history",
    exampleQuery([{ role: "user", content: "bob: hi" }], "bob: where", "Clone", history) ===
      "bob: hi\nbob: where",
  );

  const memory =
    renderMemory(
      [
        { timestamp: 1, role: "user", name: "Alice", content: "in history", messageId: "50" },
        { timestamp: 2, role: "user", name: "Alice", content: "only here", messageId: "40" },
      ],
      { userName: "Alice", scope: "g1", threadMessageIds: ["900"], shownMessageIds: ["50"] },
    ) ?? "";
  check(
    "persona",
    "a memory entry already shown in channel history is not repeated",
    !memory.includes("in history") && memory.includes("only here"),
  );

  const base = { cloneUserId: "", baseDescription: "desc", name: "Clone" };
  const persona = getSystemPrompt("Bot", "persona", base);
  const plain = getSystemPrompt("Bot", "plain", base);
  check(
    "persona",
    "persona mode sizes replies by the examples; plain mode keeps the short default",
    persona.includes("match how long Clone's replies run") &&
      !persona.includes("1-3 sentences") &&
      plain.includes("1-3 sentences"),
  );
  check(
    "persona",
    "plain mode names neither <style_samples> nor <examples> among its records",
    !plain.includes("<style_samples>") &&
      persona.includes("<style_samples> are Clone's latest messages, for tone") &&
      persona.includes("<memory> holds your earlier conversations"),
  );

  check(
    "persona",
    "a copied speaker label is stripped from each line, bold or not, other names kept",
    stripSpeakerLabel("Clone: yeah\n**clone_99**: nah\nbob: hi", ["Clone", "clone_99"]) ===
      "yeah\nnah\nbob: hi",
  );
  const saved = process.env.BOT_MODE;
  try {
    process.env.BOT_MODE = "persona";
    const persona = finishPersonaReply("Clone: ok");
    process.env.BOT_MODE = "plain";
    check(
      "persona",
      "a persona reply loses a leaked label; a plain reply is sent as written",
      persona === "ok" && finishPersonaReply("Clone: ok") === "Clone: ok",
    );
  } finally {
    if (saved === undefined) delete process.env.BOT_MODE;
    else process.env.BOT_MODE = saved;
  }
}

/** Verify a persona-mode reply sends the examples as a quoted user message before history. */
async function checkPersonaReply(): Promise<void> {
  const saved = process.env.BOT_MODE;
  process.env.BOT_MODE = "persona";
  setExampleBank(fixtureBank());
  try {
    const { requests, failed } = await replyAfterFailures([]);
    const messages = (requests[0] ?? []) as Array<{ role: string; content: unknown }>;
    const examplesAt = messages.findIndex(
      (m) =>
        m.role === "user" && typeof m.content === "string" && m.content.startsWith("<examples>"),
    );
    const firstTurn = messages.findIndex((m) => m.content === "alice: turn 1");
    check(
      "persona",
      "the request quotes <examples> before the conversation",
      !failed && examplesAt > 0 && firstTurn > examplesAt,
    );
    check(
      "persona",
      "the closest example (axis 0, from the fake embedding) is included",
      typeof messages[examplesAt]?.content === "string" &&
        messages[examplesAt].content.includes("Clone: zero"),
    );
    const nick = messages.find(
      (m) => typeof m.content === "string" && m.content.startsWith("<nicknames>"),
    )?.content as string | undefined;
    check(
      "persona",
      "nicknames are quoted by username, a nickname that is the username is skipped, and the tag can't be closed early",
      messages.find((m) => m.content === nick)?.role === "user" &&
        !!nick?.includes('- alice is shown as "Al  ice"') &&
        !nick.includes("- bob ") &&
        nick.split("</nicknames>").length === 2,
    );
  } finally {
    setExampleBank(null);
    if (saved === undefined) delete process.env.BOT_MODE;
    else process.env.BOT_MODE = saved;
  }
}

/**
 * Verify the people list and the names block: bad entries are skipped rather than thrown,
 * a missing file is an empty list, and a person shows with a nickname, real names, both, or
 * not at all when they go by their username alone.
 */
async function checkPeopleNames(): Promise<void> {
  const people = parsePeople(
    {
      comment: "x",
      "111": { username: "sam_99", nickname: " Sammy ", names: ["Sam"] },
      "222": { username: "alex", names: ["Alexander", " Alex ", 5] },
      "333": { username: "new_person", names: [] },
      "444": { names: "Zoë" },
      "555": "Old style",
      abc: { names: ["Nope"] },
    },
    "people.json",
  );
  check(
    "people",
    "people.json keeps ID > person entries, trims, takes one name as a string, skips bad entries",
    people.size === 4 &&
      people.get("111")?.nickname === "Sammy" &&
      people.get("222")?.names.join("|") === "Alexander|Alex" &&
      people.get("333")?.names.length === 0 &&
      people.get("444")?.names.join() === "Zoë",
  );
  check(
    "people",
    "a non-object people file and a missing one are both empty",
    parsePeople(["Sam"], "people.json").size === 0 &&
      loadPeople(path.join(tmpdir(), "no-such-people.json")).size === 0,
  );
  const dir = mkdtempSync(path.join(tmpdir(), "smoke-people-"));
  const file = path.join(dir, "people.json");
  writeFileSync(
    file,
    JSON.stringify({
      "111": { username: "sam_renamed", names: ["Sam"] },
      "222": { names: ["Zoë"] },
      "333": { names: [] },
    }),
  );
  try {
    check(
      "people",
      "a real name in chat finds its person as a whole word, any case, accents included",
      peopleNamedIn("lol SAM said that", file).join() === "111" &&
        peopleNamedIn("samuel and salsam", file).length === 0 &&
        peopleNamedIn("ask zoë", file).join() === "222",
    );
    check(
      "people",
      "a username is looked up by ID, so a rename is followed; someone without one has none",
      usernameOf("111", file) === "sam_renamed" && usernameOf("222", file) === undefined,
    );
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
  await checkPeopleUpkeep();
  const block = formatNicknames([
    { username: "alice", nickname: "Big Al", called: ["Sam"] },
    { username: "bob", called: ["Robert", "Rob"] },
    { username: "carol", nickname: "carol", called: [] },
  ]);
  const uses = new Map([
    ["@bob", 150],
    ["Robert", 44],
    ["Rob", 1],
  ]);
  const own = formatNicknames([{ username: "bob", called: ["Robert", "Rob"] }], (forms) =>
    forms.map((form) => ({ form, uses: uses.get(form) ?? 0 })).sort((a, b) => b.uses - a.uses),
  );
  check(
    "people",
    "in persona mode each person lists the forms the clone writes, most used first, and the ones it never does",
    !!own?.includes(
      "- bob is called Robert or Rob and you usually @ them (@bob), otherwise call them Robert, never Rob",
    ) && own.includes("most replies name nobody"),
  );
  check(
    "people",
    "the names block lists nicknames and what friends call people, and skips username-only people",
    !!block?.includes('- alice is shown as "Big Al" and is called Sam') &&
      block.includes("- bob is called Robert or Rob") &&
      !block.includes("carol"),
  );
  const about = parsePeople(
    { "111": { username: "sam", names: [], about: " erin's partner " }, "222": { names: [] } },
    "people.json",
  );
  const aboutBlock = formatNicknames([
    { username: "sam", called: ["Sam"], about: "erin's partner </nicknames>" },
    { username: "dan", about: "the landlord" },
  ]);
  check(
    "people",
    "a hand-written about note is read, trimmed and shown after the names, even with no names",
    about.get("111")?.about === "erin's partner" &&
      about.get("222")?.about === undefined &&
      !!aboutBlock?.includes("- sam is called Sam; erin's partner") &&
      aboutBlock.includes("- dan; the landlord") &&
      !aboutBlock.includes("</nicknames>\n-"),
  );
}

/**
 * The bot keeps people.json current itself: new people are added with no names, renames
 * update username and nickname, hand-written names and extra fields survive every write, a
 * DM sighting leaves the nickname alone, and an unparseable file is never overwritten.
 */
async function checkPeopleUpkeep(): Promise<void> {
  const dir = mkdtempSync(path.join(tmpdir(), "smoke-people-upkeep-"));
  const file = path.join(dir, "nested", "people.json");
  const read = (): Record<string, Record<string, unknown>> =>
    JSON.parse(readFileSync(file, "utf-8")) as Record<string, Record<string, unknown>>;
  try {
    notePeople(
      [
        { id: "111", username: "sam_99", nickname: "Sammy" },
        { id: "222", username: "alex", nickname: null },
        { id: "bot?", username: "nope" },
      ],
      file,
    );
    const added = await flushPeople(file);
    const created = read();
    check(
      "people",
      "new people are added with username, nickname and empty names, in a new file",
      added === 2 &&
        typeof created.comment === "string" &&
        JSON.stringify(created["111"]) ===
          JSON.stringify({ username: "sam_99", nickname: "Sammy", names: [] }) &&
        JSON.stringify(created["222"]) === JSON.stringify({ username: "alex", names: [] }) &&
        !("bot?" in created),
    );

    // Hand edit: names plus a field the bot doesn't know
    created["111"] = { ...created["111"], names: ["Sam"], note: "keeps this" };
    writeFileSync(file, JSON.stringify(created, null, 2));
    notePeople([{ id: "111", username: "sam_renamed" }], file);
    await flushPeople(file);
    const renamed = read()["111"] ?? {};
    check(
      "people",
      "a rename updates username and keeps hand-written names, extra fields and the nickname",
      renamed.username === "sam_renamed" &&
        renamed.nickname === "Sammy" &&
        JSON.stringify(renamed.names) === '["Sam"]' &&
        renamed.note === "keeps this",
    );

    notePeople([{ id: "111", username: "sam_renamed", nickname: null }], file);
    await flushPeople(file);
    check(
      "people",
      "a server sighting with no nickname clears the stored one",
      !("nickname" in (read()["111"] ?? {})),
    );

    const before = readFileSync(file, "utf-8");
    notePeople([{ id: "111", username: "sam_renamed", nickname: null }], file);
    check(
      "people",
      "a sighting that changes nothing writes nothing",
      (await flushPeople(file)) === 0 && readFileSync(file, "utf-8") === before,
    );

    writeFileSync(file, "{ broken");
    notePeople([{ id: "999", username: "someone" }], file);
    await flushPeople(file);
    check(
      "people",
      "an unparseable people file is left alone rather than overwritten",
      readFileSync(file, "utf-8") === "{ broken",
    );
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

/**
 * Verify model strings: {@link parseModelSpec} splits at the first colon only, an unknown or
 * missing provider is refused, {@link modelTraits} picks the right request settings, a
 * provider without embeddings says so, and a legacy bank's bare model name reads as OpenAI.
 */
function checkModelSpecs(): void {
  const ollama = parseModelSpec("ollama:llama3.3:70b");
  check(
    "ai",
    "a model string splits at the first colon, so model tags survive",
    ollama.provider === "ollama" && ollama.modelId === "llama3.3:70b",
  );
  const ft = parseModelSpec("openai:ft:gpt-4.1-mini:org::abc");
  check("ai", "a fine-tune id keeps its colons", ft.modelId === "ft:gpt-4.1-mini:org::abc");
  check(
    "ai",
    "an unknown provider is refused",
    throws(() => parseModelSpec("nope:model")),
  );
  check(
    "ai",
    "a model with no provider is refused",
    throws(() => parseModelSpec("gpt-4o")),
  );
  check(
    "ai",
    "an empty model id is refused",
    throws(() => parseModelSpec("openai:")),
  );
  check(
    "ai",
    "provider labels name the service, with a generic fallback",
    providerLabel("anthropic:claude-sonnet-5-5") === "Anthropic" &&
      providerLabel("google:gemini-3-pro") === "Gemini" &&
      providerLabel("garbage") === "AI service",
  );
  check(
    "ai",
    "a provider with no embedding models is refused for embeddings",
    throws(() => createResolver(fetch).embeddingModel("anthropic:claude-sonnet-5-5")),
  );
  check(
    "ai",
    "OpenRouter hands out embedding models",
    !throws(() => createResolver(fetch).embeddingModel("openrouter:openai/text-embedding-3-small")),
  );

  const gpt6 = modelTraits("openai:gpt-6-luna");
  const gpt4 = modelTraits("openai:gpt-4o");
  const o4 = modelTraits("openai:o4-mini");
  const claude = modelTraits("anthropic:claude-sonnet-5-5");
  const local = modelTraits("ollama:llama3.3");
  const custom = modelTraits("custom:some-model");
  check(
    "ai",
    "providers whose packages check the model get thinking off",
    ["mistral:magistral-small", "deepseek:deepseek-v4-flash", "groq:qwen3-32b", "openrouter:x/y"]
      .map(modelTraits)
      .every((t) => t.defaultEffort === "none" && t.retryEffort === "none"),
  );
  check(
    "ai",
    "providers that would send the field to any model get none",
    ["cohere:command-a-03-2025", "togetherai:some/model", "cerebras:some-model"]
      .map(modelTraits)
      .every((t) => t.defaultEffort === undefined),
  );
  check(
    "ai",
    "gpt-6 runs with reasoning off and no temperature",
    gpt6.reasoning && !gpt6.temperature && gpt6.defaultEffort === "none",
  );
  check("ai", "gpt-4o is sampled with a temperature", !gpt4.reasoning && gpt4.temperature);
  check("ai", "an o-series model retries at low effort", o4.reasoning && o4.retryEffort === "low");
  check(
    "ai",
    "Claude gets thinking off and keeps its temperature",
    claude.temperature && claude.defaultEffort === "none",
  );
  check(
    "ai",
    "an Ollama model gets thinking off; an unknown server gets no reasoning field",
    local.reasoning &&
      local.temperature &&
      local.defaultEffort === "none" &&
      custom.reasoning &&
      custom.defaultEffort === undefined,
  );

  check(
    "ai",
    "a fenced JSON answer is unwrapped; plain text is left alone",
    unfence('```json\n{"a":1}\n```') === '{"a":1}' &&
      unfence('{"a":1}') === '{"a":1}' &&
      unfence("say ```x``` here") === "say ```x``` here",
  );
  const azure = modelTraits("azure:gpt-5-mini");
  check(
    "ai",
    "an Azure deployment named for a reasoning model is treated as one",
    azure.reasoning && !azure.temperature,
  );
  check(
    "ai",
    "a legacy bank's bare embedding model reads as OpenAI",
    embeddingSpec("text-embedding-3-small") === "openai:text-embedding-3-small" &&
      embeddingSpec("ollama:nomic-embed-text") === "ollama:nomic-embed-text",
  );
  const unit = normalise(Float32Array.from([3, 4]));
  check(
    "ai",
    "vectors are scaled to unit length",
    Math.abs(unit[0]! - 0.6) < 1e-6 && Math.abs(unit[1]! - 0.8) < 1e-6,
  );
  check(
    "ai",
    "a zero vector stays zero instead of dividing by zero",
    normalise(new Float32Array(2)).every((x) => x === 0),
  );
}

/**
 * Verify {@link modelHasVision} and {@link replyModels} read the right variables for each mode.
 * The env is restored afterwards.
 */
function checkModelEnv(): void {
  const keys = [
    "BOT_MODE",
    "AI_MODEL",
    "AI_SUPPORTS_VISION",
    "FINE_TUNED_MODEL_NAME",
    "FINE_TUNED_SUPPORTS_VISION",
  ];
  const saved = Object.fromEntries(keys.map((k) => [k, process.env[k]]));
  try {
    for (const k of keys) delete process.env[k];
    check("ai", "a plain-mode model has vision unless told otherwise", modelHasVision());
    process.env.AI_SUPPORTS_VISION = "false";
    check("ai", "AI_SUPPORTS_VISION=false turns vision off", !modelHasVision());
    process.env.BOT_MODE = "finetune";
    process.env.FINE_TUNED_MODEL_NAME = "ft:gpt-4.1-mini:smoke::abc";
    check("ai", "a fine-tune has no vision unless told otherwise", !modelHasVision());
    process.env.FINE_TUNED_SUPPORTS_VISION = "true";
    check("ai", "FINE_TUNED_SUPPORTS_VISION=true turns it on", modelHasVision());
    process.env.AI_MODEL = "openai:gpt-4o";
    const ft = replyModels();
    check(
      "ai",
      "finetune mode asks the fine-tune on OpenAI and falls back to AI_MODEL",
      ft.model === "openai:ft:gpt-4.1-mini:smoke::abc" && ft.baseModel === "openai:gpt-4o",
    );
    delete process.env.BOT_MODE;
    process.env.BOT_MODE = "finetune";
    process.env.FINE_TUNED_MODEL_NAME = "openai:ft:gpt-4.1-mini:smoke::abc";
    check(
      "ai",
      "an openai: prefix on the fine-tune name is not doubled",
      replyModels().model === "openai:ft:gpt-4.1-mini:smoke::abc",
    );
    delete process.env.BOT_MODE;
    process.env.AI_MODEL = "anthropic:claude-sonnet-5-5";
    const plain = replyModels();
    check(
      "ai",
      "plain mode asks AI_MODEL as given",
      plain.model === "anthropic:claude-sonnet-5-5" && plain.baseModel === plain.model,
    );
  } finally {
    for (const [key, value] of Object.entries(saved)) {
      if (value === undefined) delete process.env[key];
      else process.env[key] = value;
    }
  }
}

/**
 * Verify thinking is switched off on the wire: DeepSeek gets `thinking: disabled` through the
 * SDK's generic setting, and OpenRouter gets `reasoning.effort: "none"` through its own options.
 */
async function checkReasoningRequests(): Promise<void> {
  const keys = [
    "DEEPSEEK_API_KEY",
    "OPENROUTER_API_KEY",
    "AWS_REGION",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "CUSTOM_AI_BASE_URL",
  ];
  const saved = Object.fromEntries(keys.map((k) => [k, process.env[k]]));
  for (const k of keys) process.env[k] = "smoke-key";
  const bodies: Record<string, unknown>[] = [];
  const ai = createAiClient({
    fetch: (_url, init) => {
      bodies.push(
        JSON.parse(typeof init?.body === "string" ? init.body : "{}") as Record<string, unknown>,
      );
      return Promise.resolve(chatResponse("hey"));
    },
    maxRetries: 0,
  });
  const ask = (model: string): Promise<unknown> =>
    ai.complete({
      model,
      messages: [
        { role: "system", content: "static prompt" },
        { role: "user", content: "hi" },
      ],
      maxTokens: 300,
      effort: modelTraits(model).defaultEffort,
    });
  try {
    await ask("deepseek:deepseek-v4-flash");
    await ask("openrouter:qwen/qwen3-32b");
    await ask("openrouter:anthropic/claude-sonnet-5-5");
    // The fake answers in OpenAI's shape, which Bedrock can't parse; only its body matters
    await ask("bedrock:us.anthropic.claude-sonnet-5-5-v1:0").catch(() => undefined);
    process.env.CUSTOM_AI_BASE_URL = "http://localhost:9931/v1";
    await ai.complete({
      model: "custom:qwen27",
      messages: [
        { role: "system", content: "static prompt" },
        { role: "system", content: "dynamic prompt" },
        { role: "user", content: "hi" },
      ],
      maxTokens: 300,
    });
    const [deepseek, openrouter, openrouterClaude, bedrock, local] = bodies;
    const localSystem = ((local?.messages as { role: string; content: unknown }[]) ?? []).filter(
      (m) => m.role === "system",
    );
    check(
      "ai",
      "a local server gets one system message, its parts joined in order",
      localSystem.length === 1 && localSystem[0]?.content === "static prompt\n\ndynamic prompt",
    );
    const systemOf = (body: Record<string, unknown> | undefined): string =>
      JSON.stringify(body?.system ?? (body?.messages as unknown[] | undefined)?.[0] ?? null);
    check(
      "ai",
      "Claude through OpenRouter marks the static prompt for caching",
      systemOf(openrouterClaude).includes('"cache_control":{"type":"ephemeral"}'),
    );
    check(
      "ai",
      "other OpenRouter models get no cache marker",
      !systemOf(openrouter).includes("cache_control"),
    );
    check(
      "ai",
      "Claude on Bedrock gets a cache point after the static prompt",
      systemOf(bedrock).includes('"cachePoint":{"type":"default"}'),
    );
    check(
      "ai",
      "DeepSeek is sent thinking disabled",
      JSON.stringify(deepseek?.thinking) === JSON.stringify({ type: "disabled" }),
    );
    check(
      "ai",
      "OpenRouter is sent reasoning effort none",
      JSON.stringify(openrouter?.reasoning) === JSON.stringify({ effort: "none" }),
    );
  } finally {
    for (const [key, value] of Object.entries(saved)) {
      if (value === undefined) delete process.env[key];
      else process.env[key] = value;
    }
  }
}

/**
 * Verify the request each provider family gets through the real SDK path: an Anthropic body
 * carries the system prompt apart from the turns with a token cap, and an image becomes that
 * provider's image part. Answered by a fake fetch, so nothing leaves the machine.
 */
async function checkProviderRequests(): Promise<void> {
  const saved = process.env.ANTHROPIC_API_KEY;
  process.env.ANTHROPIC_API_KEY = "smoke-key";
  let body: Record<string, unknown> = {};
  const ai = createAiClient({
    fetch: (_url, init) => {
      body = JSON.parse(typeof init?.body === "string" ? init.body : "{}") as Record<
        string,
        unknown
      >;
      const reply = Response.json({
        id: "msg_smoke",
        type: "message",
        role: "assistant",
        model: "claude-sonnet-5-5",
        content: [{ type: "text", text: "hey" }],
        stop_reason: "end_turn",
        stop_sequence: null,
        usage: { input_tokens: 10, output_tokens: 2 },
      });
      return Promise.resolve(reply);
    },
    maxRetries: 0,
  });
  try {
    const res = await ai.complete({
      model: "anthropic:claude-sonnet-5-5",
      messages: [
        { role: "system", content: "You are Bot." },
        {
          role: "user",
          content: [
            { type: "text", text: "look" },
            { type: "image_url", image_url: { url: "data:image/png;base64,iVBORw0KGgo=" } },
          ],
        },
      ],
      maxTokens: 300,
      temperature: 0.8,
    });
    const system = JSON.stringify(body.system ?? "");
    const turns = JSON.stringify(body.messages ?? "");
    check(
      "ai",
      "a Claude reply comes back as text with a stop finish",
      res.text === "hey" && res.finish === "stop" && res.usage.output === 2,
    );
    check(
      "ai",
      "Claude gets the system prompt apart from the turns, with a token cap",
      system.includes("You are Bot.") && !turns.includes("You are Bot.") && body.max_tokens === 300,
    );
    check("ai", "an image reaches Claude as an image part", turns.includes('"type":"image"'));
  } finally {
    if (saved === undefined) delete process.env.ANTHROPIC_API_KEY;
    else process.env.ANTHROPIC_API_KEY = saved;
  }
}

void (async () => {
  let exitCode = 0;
  try {
    await checkCommandsLoad();
    checkSettings();
    checkFormulaRegex();
    checkDiscordRestUndici();
    checkMarkdownGuide();
    checkDiscordSplit();
    await checkChunkedSendFailure();
    checkPrivateHosts();
    checkTrimMemory();
    checkMemoryRender();
    checkPromptText();
    checkEncryption();
    await checkCorruptFiles();
    await checkMemoryMigration();
    checkEmojiShortcodes();
    checkStickers();
    checkReactions();
    await checkStickerSend();
    checkGifSlug();
    await checkGifLibrary();
    checkFailureClassification();
    checkModelSpecs();
    checkModelEnv();
    await checkProviderRequests();
    await checkReasoningRequests();
    checkBotMode();
    checkFineTunePrompt();
    checkVersion();
    checkPersonaText();
    checkPersonaValidation();
    checkExchangeBuilder();
    checkPhraseStats();
    checkVoiceStats();
    checkInsultReactions();
    await checkExampleBank();
    checkStyleRules();
    checkPersonaPrompt();
    checkPersonaContext();
    await checkPersonaReply();
    await checkPeopleNames();
    await checkBankCatchUp();
    checkReplyChain();
    await checkReplyRecovery();
    await checkHistoryReplyNote();
    checkWithoutBotExchange();
    await checkDefaultModel();
    await checkFineTunedModel();

    const failed = results.filter((r) => !r.pass).length;
    if (failed === 0) {
      console.log(`\n  ${GREEN}✓ all ${results.length} checks passed${RESET}\n`);
    } else {
      console.log(`\n  ${RED}✗ ${failed} of ${results.length} checks failed${RESET}\n`);
      exitCode = 1;
    }
  } catch (err) {
    console.error("\nFatal error:", err);
    exitCode = 1;
  }
  process.exit(exitCode);
})();
