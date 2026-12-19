// scripts/build-training-set.ts
// Builds a chat-format JSONL training set for a local fine-tune of one person, from
// DiscordChatExporter exports. Every burst of theirs that answers someone else's line becomes one
// record: the request the bot would send in finetune mode at the moment that line arrived, plus the
// person's real answer as the assistant turn. The request comes from the bot's own generateReply,
// run with a stand-in client that records it and sends nothing, so training sees the same system
// messages, channel history, nicknames and turn layout as the live bot. No API calls are made.
//
//   npx tsx --tsconfig scripts/tsconfig.json scripts/build-training-set.ts --person alice
//     --persona-dir <folder with persona.json> --people <people.json>
//     [--export "fine tuning/data"] [--out "fine tuning/train/<person>"] [--name "Alice"]
//     [--holdout 0.05] [--tz Pacific/Auckland] [--limit N] [--show N] [--no-giphy]
//     [--no-stickers]
// Writes train.jsonl and eval.jsonl (the newest records, held out), and summary.json.
// The live bot's prompt has a GIF section whenever it has GIPHY_API_KEY, so the set includes it
// too; pass --no-giphy for a bot that runs without one. Stickers they sent become
// [STICKER: name] and every record lists the stickers, so a bot running a model trained on this
// set needs FINE_TUNE_STICKERS=true; --no-stickers builds a set without them. Any change to
// fine-tune prompt text in the bot means building the set again and retraining.

import type { AiClient } from "@/services/ai/client";
import type { HistoryMessage } from "@/services/promptFormat";
import type { Nickname, RepliedTo } from "@/services/replyService";
import type { ChatMessage } from "@/types/chat";
import type { DceMessage } from "@/utils/dceExchanges";
import { config } from "dotenv";
import { copyFileSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync } from "fs";
import { tmpdir } from "os";
import path from "path";
import { parseArgs } from "util";

const ROOT = path.resolve(import.meta.dirname, "..");

/** Their messages closer together than this count as one burst, as in buildExchanges. */
const BURST_GAP_MS = 60_000;
/** Longest gap between someone's line and the person's answer for it to count as an answer. */
const ANSWER_WINDOW_MS = 5 * 60_000;
/** Messages the live controller fetches for channel history (CHANNEL_HISTORY_FETCH). */
const HISTORY_FETCH = 20;
/** Recent history lines checked for "already talking" (NEW_EXCHANGE_LOOKBACK). */
const NEW_EXCHANGE_LOOKBACK = 6;
/** Cut for the replied-to text (REPLIED_TO_MAX_CHARS). */
const REPLIED_TO_MAX_CHARS = 600;
/** Answer limits, the same as the example bank's (DEFAULT_EXCHANGE_OPTIONS). */
const MIN_ANSWER_CHARS = 2;
const MAX_ANSWER_CHARS = 600;
/** Emote names listed in the roster: the export's most used, as a stand-in for the guild's. */
const EMOTE_ROSTER = 200;
/** Sticker names listed in the roster, the same way (the bot caps its own roster at 60). */
const STICKER_ROSTER = 60;

const { values: args } = parseArgs({
  options: {
    person: { type: "string" },
    "persona-dir": { type: "string" },
    people: { type: "string" },
    export: { type: "string", default: path.join(ROOT, "fine tuning", "data") },
    out: { type: "string" },
    name: { type: "string" },
    holdout: { type: "string", default: "0.05" },
    tz: { type: "string", default: "Pacific/Auckland" },
    limit: { type: "string" },
    show: { type: "string" },
    "no-giphy": { type: "boolean", default: false },
    "no-stickers": { type: "boolean", default: false },
  },
});

/** One moment to train on: the line the person answered, its context, and their answer. */
interface Moment {
  /** The line answered, sent to the bot as the current turn. */
  said: DceMessage;
  saidAt: number;
  /** Channel messages before it, newest first, as the controller fetches them. */
  before: DceMessage[];
  /** The message `said` replies to, when it is a Discord reply. */
  replyTarget?: DceMessage;
  answer: string;
  answerAt: number;
}

/** One record in the output: OpenAI chat format, which Unsloth and most trainers read. */
interface TrainRecord {
  messages: Array<{ role: "system" | "user" | "assistant"; content: string }>;
}

if (!args.person || !args["persona-dir"] || !args.people) {
  throw new Error("--person, --persona-dir and --people are needed");
}
const person = args.person;
const personaFile = path.join(path.resolve(args["persona-dir"]), "persona.json");
const persona = JSON.parse(readFileSync(personaFile, "utf8")) as { name?: string };
const outDir = path.resolve(args.out ?? path.join(ROOT, "fine tuning", "train", person));
mkdirSync(outDir, { recursive: true });

// The folder and env change before any service module loads: the logger, the data paths and
// the bot mode are read on import. Nothing is sent, whatever the model settings say.
config({ path: path.join(ROOT, ".env"), quiet: true });
const tmp = mkdtempSync(path.join(tmpdir(), `train-${person}-`));
mkdirSync(path.join(tmp, "data"));
copyFileSync(personaFile, path.join(tmp, "data", "persona.json"));
copyFileSync(path.resolve(args.people), path.join(tmp, "data", "people.json"));
process.env.BOT_MODE = "finetune";
// A self-hosted name, so the request goes through the same flattening as the live one
process.env.FINE_TUNED_MODEL_NAME = "custom:training";
// Only its presence matters: it puts the GIF section in the system prompt. No search runs.
if (args["no-giphy"]) delete process.env.GIPHY_API_KEY;
else process.env.GIPHY_API_KEY = "training-placeholder";
process.env.FINE_TUNE_NAME = args.name ?? persona.name ?? person;
process.env.TZ = args.tz;
process.env.LOG_LEVEL = "warn";
delete process.env.PERSONA_FILE;
process.chdir(tmp);

const { readExports } = await import("./lib/exportFiles");
const { CHAT_TYPES, cleanContent, resolveTarget } = await import("@/utils/dceExchanges");
const { generateReply } = await import("@/services/replyService");
const { botAnswered, formatChannelHistoryLine, keepChannelHistory } =
  await import("@/services/promptFormat");
const { labelOf, loadPeople, namesFor, peopleNamedIn } = await import("@/services/peopleService");
const { historySpeaker } = await import("@/services/speakers");

const withStickers = !args["no-stickers"];
const exports = await readExports(path.resolve(args.export), {
  keepAttachments: true,
  keepMedia: withStickers,
});
const target = resolveTarget(exports, person);
console.log(`Target: ${target.name} (${target.id}), trained as "${process.env.FINE_TUNE_NAME}"`);

const at = (m: DceMessage): number => Date.parse(m.timestamp);
const mentionsBot = (m: DceMessage): boolean => m.mentions?.some((u) => u.isBot) ?? false;
const URL_RE = /https?:\/\/\S+/g;
/** A Tenor, Giphy or Klipy page link; group 1 is its slug, such as "shrug-gif-12597733". */
const GIF_PAGE_RE =
  /^https?:\/\/(?:www\.)?(?:tenor\.com\/(?:\w+\/)?view|giphy\.com\/gifs|klipy\.com\/gifs)\/([\w-]+)/i;

/**
 * An answer as the bot is allowed to write it. The GIF guide has the model write [GIF: keywords]
 * on its own last line and never a URL, and the bot strips links it writes, so a real GIF link
 * becomes that tag (keywords from the page slug, the first GIF only) and other links are dropped.
 * @param answer - The real answer.
 * @returns The answer in the bot's own format.
 */
function asBotWrites(answer: string): string {
  let gif: string | undefined;
  const text = answer
    .replace(URL_RE, (url) => {
      const slug = GIF_PAGE_RE.exec(url)?.[1];
      if (slug && !gif) {
        const words = slug
          .replace(/-gif(?:-\d+)?$/i, "")
          .split("-")
          .filter((w) => !/^\d+$/.test(w));
        if (words.length) gif = [...new Set(words)].slice(0, 4).join(" ");
      }
      return "";
    })
    .split("\n")
    .map((l) => l.trim())
    .filter(Boolean)
    .join("\n");
  return gif ? `${text}\n[GIF: ${gif}]`.trim() : text;
}

// Find moments: a burst of theirs answering the line just before it, or the line it replies to
const moments: Moment[] = [];
for (const e of exports) {
  const chat = e.messages.filter((m) => CHAT_TYPES.has(m.type) && Number.isFinite(at(m)));
  const indexOf = new Map(chat.map((m, k) => [m.id, k]));
  for (let j = 0; j < chat.length; j++) {
    const first = chat[j]!;
    if (first.author.id !== target.id) continue;
    const prev = chat[j - 1];
    if (prev?.author.id === target.id && at(first) - at(prev) < BURST_GAP_MS) continue;
    const burst = [first];
    while (
      chat[j + burst.length]?.author.id === target.id &&
      at(chat[j + burst.length]!) - at(burst.at(-1)!) < BURST_GAP_MS
    ) {
      burst.push(chat[j + burst.length]!);
    }
    const raw = burst
      .map((m) => cleanContent(m))
      .filter(Boolean)
      .join("\n");
    // The first sticker of the burst, written the way the bot sends one: its own last line
    const sticker = withStickers ? burst.flatMap((m) => m.stickers ?? [])[0]?.name : undefined;
    if (!sticker && raw.replace(URL_RE, "").trim().length < MIN_ANSWER_CHARS) continue;
    if (raw.length > MAX_ANSWER_CHARS) continue;
    const words = asBotWrites(raw);
    const answer = sticker ? `${words}\n[STICKER: ${sticker}]`.trim() : words;
    if (!sticker && answer.length < MIN_ANSWER_CHARS) continue;

    // A reply-button answer answers the line it points at; otherwise the line just before
    const refIdx = first.reference?.messageId ? indexOf.get(first.reference.messageId) : undefined;
    const saidIdx = refIdx !== undefined ? refIdx : j - 1;
    const said = chat[saidIdx];
    if (!said || said.author.id === target.id || said.author.isBot) continue;
    if (refIdx === undefined && at(first) - at(said) > ANSWER_WINDOW_MS) continue;
    if (!cleanContent(said).trim()) continue;
    // What people say to a bot isn't how they talk to friends (the #234 filter)
    const replyTarget = said.reference?.messageId
      ? chat[indexOf.get(said.reference.messageId) ?? -1]
      : undefined;
    if (mentionsBot(said) || burst.some(mentionsBot) || replyTarget?.author.isBot) continue;

    const before: DceMessage[] = [];
    for (let k = saidIdx - 1; k >= 0 && before.length < HISTORY_FETCH; k--) before.push(chat[k]!);
    moments.push({
      said,
      saidAt: at(said),
      before,
      ...(replyTarget ? { replyTarget } : {}),
      answer,
      answerAt: at(burst.at(-1)!),
    });
  }
}
moments.sort((a, b) => a.answerAt - b.answerAt);
const limit = args.limit ? Number(args.limit) : moments.length;
const chosen = moments.slice(-limit);
console.log(`${moments.length} moments found; building ${chosen.length}`);

// The guild's emote list isn't in the export, so its most used emotes stand in for it
const emoteCounts = new Map<string, number>();
for (const m of exports.flatMap((e) => e.messages)) {
  for (const t of cleanContent(m).match(/:(\w{2,32}):/g) ?? []) {
    emoteCounts.set(t.slice(1, -1), (emoteCounts.get(t.slice(1, -1)) ?? 0) + 1);
  }
}
const emoteNames = [...emoteCounts]
  .sort((a, b) => b[1] - a[1])
  .slice(0, EMOTE_ROSTER)
  .map(([n]) => n);
// The guild's sticker list isn't in the export either; the most sent stand in the same way
const stickerCounts = new Map<string, number>();
for (const m of withStickers ? exports.flatMap((e) => e.messages) : []) {
  for (const s of m.stickers ?? []) stickerCounts.set(s.name, (stickerCounts.get(s.name) ?? 0) + 1);
}
const stickerNames = [...stickerCounts]
  .sort((a, b) => b[1] - a[1])
  .slice(0, STICKER_ROSTER)
  .map(([n]) => n);

const people = loadPeople();
/**
 * The nickname list the controller builds in finetune mode: the speaker, anyone they mention,
 * and anyone named in the turn or the channel history.
 * @param said - The current message.
 * @param historyText - The channel history block text.
 * @returns The nicknames.
 */
function nicknamesFor(said: DceMessage, historyText: string): Nickname[] {
  const ids = new Set<string>([said.author.id]);
  for (const u of said.mentions ?? []) if (!u.isBot && u.id !== target.id) ids.add(u.id);
  for (const id of peopleNamedIn(`${cleanContent(said)}\n${historyText}`)) ids.add(id);
  ids.delete(target.id);
  const out: Nickname[] = [];
  for (const id of ids) {
    const stored = people.get(id);
    if (!stored?.username) continue;
    // Named by their label, as the controller does
    const username = labelOf(id, stored.username);
    const nickname = stored.nickname === username ? undefined : stored.nickname;
    const called = namesFor(id);
    const about = stored.about;
    if (nickname || called.length || about) out.push({ username, nickname, called, about });
  }
  return out;
}

/**
 * Channel history as the controller builds it: their own lines as "You", times relative to the
 * line being answered, and the reply note for a reply into the kept lines or a new exchange.
 * @param mo - The moment.
 * @returns The history fields generateReply takes.
 */
function historyOf(mo: Moment): {
  historyMessages: HistoryMessage[];
  channelHistory?: string;
  historyReplyTo?: string | null;
} {
  const lines: HistoryMessage[] = [];
  for (const m of mo.before) {
    // The person trained on stands where the bot does live
    const speaker = historySpeaker(m.author.id, m.author.name, { botId: target.id });
    const content = cleanContent(m);
    const line = formatChannelHistoryLine({
      timestamp: at(m),
      speaker,
      content,
      hasAttachment: !!m.attachments?.length || !!m.stickers?.length,
      now: mo.saidAt,
    });
    const replyToId = m.reference?.messageId ?? undefined;
    if (line) {
      lines.push({
        id: m.id,
        authorId: m.author.id === target.id ? "bot" : m.author.id,
        speaker,
        content,
        line,
        ...(replyToId ? { replyToId } : {}),
      });
    }
  }
  const historyMessages = keepChannelHistory(lines);
  const channelHistory = historyMessages.map((m) => m.line).join("\n") || undefined;
  const start = Math.max(0, historyMessages.length - NEW_EXCHANGE_LOOKBACK);
  const userId = mo.said.author.id;
  const recentlyTalking = historyMessages
    .slice(start)
    .some(
      (m, i) =>
        m.authorId === userId ||
        (m.speaker === "You" && botAnswered(historyMessages, start + i) === userId),
    );
  const refId = mo.said.reference?.messageId;
  let historyReplyTo: string | null | undefined;
  if (refId) historyReplyTo = historyMessages.find((m) => m.id === refId)?.line;
  else if (!recentlyTalking) historyReplyTo = null;
  return {
    historyMessages,
    ...(channelHistory ? { channelHistory } : {}),
    ...(historyReplyTo !== undefined ? { historyReplyTo } : {}),
  };
}

/**
 * Message content as one string: a multimodal turn's text parts joined by newlines.
 * @param content - String or content parts.
 * @returns The text.
 */
function flat(content: unknown): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content
    .flatMap((p: { type?: string; text?: string }) => (p.type === "text" && p.text ? [p.text] : []))
    .join("\n");
}

// The stand-in client keeps the first request of each reply. It answers "ok", not the real
// reply: a GIF tag in the real one would send the bot off to look the GIF up
let captured: TrainRecord["messages"] | null = null;
const ai: AiClient = {
  complete: (req) => {
    captured ??= req.messages.map((m) => ({ role: m.role, content: flat(m.content) }));
    return Promise.resolve({ text: "ok", finish: "stop", usage: { input: 0, output: 0 } });
  },
  embed: () => Promise.reject(new Error("Finetune mode should not embed anything")),
};

const records: Array<{ record: TrainRecord; at: number }> = [];
const realNow = Date.now;
for (const mo of chosen) {
  const speaker = labelOf(mo.said.author.id, mo.said.author.name);
  const convo = new Map<string, ChatMessage>([
    [
      mo.said.id,
      {
        id: mo.said.id,
        role: "user",
        name: speaker.replace(/[^\w-]/g, "_").slice(0, 64),
        displayName: speaker,
        userId: mo.said.author.id,
        content: cleanContent(mo.said),
      },
    ],
  ]);
  const history = historyOf(mo);
  const repliedTo: RepliedTo | undefined =
    mo.replyTarget && mo.replyTarget.author.id !== target.id
      ? {
          id: mo.replyTarget.id,
          speaker: labelOf(mo.replyTarget.author.id, mo.replyTarget.author.name),
          text: cleanContent(mo.replyTarget).slice(0, REPLIED_TO_MAX_CHARS),
          blocks: [],
        }
      : undefined;
  captured = null;
  // The bot reads the clock for the current-time line, so it is set to the moment answered
  const start = realNow();
  Date.now = () => mo.saidAt + (realNow() - start);
  try {
    await generateReply(convo, mo.said.id, ai, mo.said.author.id, {
      botName: process.env.FINE_TUNE_NAME,
      scope: "train",
      emoteNames,
      stickerNames,
      nicknames: nicknamesFor(mo.said, history.channelHistory ?? ""),
      ...history,
      ...(repliedTo ? { repliedTo } : {}),
      recentOwn: [],
    });
  } finally {
    Date.now = realNow;
  }
  if (!captured) continue;
  records.push({
    record: {
      messages: [
        ...(captured as TrainRecord["messages"]),
        { role: "assistant", content: mo.answer },
      ],
    },
    at: mo.answerAt,
  });
}

// The newest records are held out, so evaluation is on chat the model never saw
const evalCount = Math.round(records.length * Number(args.holdout));
const train = records.slice(0, records.length - evalCount);
const evalSet = records.slice(records.length - evalCount);
const toJsonl = (rs: typeof records): string =>
  rs.map((r) => JSON.stringify(r.record)).join("\n") + "\n";
writeFileSync(path.join(outDir, "train.jsonl"), toJsonl(train));
writeFileSync(path.join(outDir, "eval.jsonl"), toJsonl(evalSet));

const chars = records.map((r) => r.record.messages.reduce((n, m) => n + m.content.length, 0));
const sorted = [...chars].sort((a, b) => a - b);
const summary = {
  person: target.name,
  userId: target.id,
  trainedAs: process.env.FINE_TUNE_NAME,
  // A model trained on a set with stickers needs FINE_TUNE_STICKERS=true on its bot
  stickers: withStickers,
  withSticker: records.filter((r) => r.record.messages.at(-1)!.content.includes("[STICKER:"))
    .length,
  moments: moments.length,
  train: train.length,
  eval: evalSet.length,
  evalFrom: evalSet[0] ? new Date(evalSet[0].at).toISOString() : null,
  requestChars: {
    median: sorted[Math.floor(sorted.length / 2)] ?? 0,
    p95: sorted[Math.floor(sorted.length * 0.95)] ?? 0,
    max: sorted.at(-1) ?? 0,
  },
};
writeFileSync(path.join(outDir, "summary.json"), JSON.stringify(summary, null, 2));
console.log(JSON.stringify(summary, null, 2));
if (args.show !== undefined) {
  console.log(JSON.stringify(records[Number(args.show)]?.record, null, 2));
}
