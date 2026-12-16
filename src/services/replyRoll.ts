// src/services/replyRoll.ts
// The per-reply roll in persona mode: from the person's measured rates, code decides what one
// reply holds (how long, how many lines, whether it may ask, laugh, use an emoji, a GIF, a
// sticker or a reaction, how it takes an insult, what kind of reply it is otherwise), tells the
// model in plain lines, and strips what it can check afterwards. Told the rates alone, the model
// writes every reply the same medium length; drawing per reply gives the person's spread. Pure,
// with a swappable rng.

import {
  REPLY_MOVES,
  type CountedShare,
  type InsultReactions,
  type PersonaStyle,
  type RePingReaction,
  type ReplyMove,
  type ReplyMoves,
  type SampledReaction,
} from "@/types/persona";
import { replyHas, type TypingStats } from "@/utils/dceExchanges";
import {
  mapOutsideCode,
  reactTagIn,
  resolveReactTag,
  resolveStickerTag,
} from "@/utils/discordHelpers";
import { hasUnresolvedGif, stripGifReferences } from "@/utils/gifResolver";

/**
 * Whether this reply may react: the model decides, it may not, or it does nothing else. Only an
 * interjection is ever "free" or "only"; someone who spoke to the bot always gets words.
 */
export type ReactionMode = "free" | "none" | "only";

/** How the reply takes the message if it turns out to be an insult. */
export type PlannedInsultReaction = SampledReaction | "ignore";

/** What one reply holds, decided before the model writes it. */
export interface ReplyPlan {
  /** Which of the ten length bands was drawn, 0 the shortest; absent with no cut points. */
  band?: number;
  /** Shortest the reply should run, in characters. */
  minChars?: number;
  /** Longest the reply should run, in characters. */
  maxChars?: number;
  /** 1 for one line, or the line count of a burst; absent when the persona has no line spread. */
  lines?: number;
  question: boolean;
  emoji: boolean;
  laugh: boolean;
  gif: boolean;
  sticker: boolean;
  /** Shouted: the whole reply in capitals, short and on one line. */
  caps: boolean;
  reaction: ReactionMode;
  /** The message is known to be an insult at them, so the plan holds only the insult part. */
  insulted?: boolean;
  /**
   * How to take an insult, with real answers of that kind and their length band. Once the
   * message is known to be one, the band is the reply's own.
   */
  insult?: {
    reaction: PlannedInsultReaction;
    samples: string[];
    minChars?: number;
    maxChars?: number;
    /** Swear in it, rolled at the person's share for this reaction. */
    swear?: boolean;
  };
  /** How to answer someone chasing a message the bot left unanswered. */
  rePing?: RePingReaction;
  /** What kind of reply this is unless the message is an insult, with real replies of that kind. */
  move?: { move: ReplyMove; samples: string[]; swear?: boolean };
}

/** Habits a plan may allow, each held to the person's share by a window of sent replies. */
export type PlannedHabit =
  "multiLine" | "question" | "emoji" | "laugh" | "gif" | "sticker" | "caps";

/**
 * Draws fixed by the caller, each in [0, 1), so the audit can ask for the same insult reactions,
 * moves and swearing every run. One left out is rolled.
 */
export interface PlanDice {
  insult?: number;
  move?: number;
  swear?: number;
}

/** What {@link rollReply} draws from. */
export interface RollInput {
  /** Measured typing stats; none leaves length and lines undecided. */
  stats?: Pick<TypingStats, "lengthDeciles" | "medianLinesPerMulti" | "p90LinesPerMulti"> | null;
  /** Cut points for an answer to a picture, used in place of the stats' when given. */
  pictureDeciles?: readonly number[];
  /**
   * Per habit, whether the replies sent lately hold it less often than the person does. A
   * habit left out is allowed; multi-line or caps left out means no burst or shout.
   */
  under: Partial<Record<PlannedHabit, boolean>>;
  /** Measured insult reactions; none leaves the insult part out. */
  insult?: InsultReactions;
  /** How the persona is played; the real person when left out. */
  style?: PersonaStyle;
  /**
   * Share of their messages that are reactions; an interjection is a reaction only at it. None
   * leaves an interjection's reaction to the model.
   */
  reactionShare?: number;
  rePing?: RePingReaction;
  /** Measured moves; none, a re-ping or an interjection leaves the move out. */
  moves?: ReplyMoves;
  /**
   * Whether the message insults them: true plans only the insult part, false only the move. Left
   * out, the plan holds both and the model decides which applies.
   */
  insulted?: boolean;
  /**
   * The message has to be answered on its own subject, so `dodge` is never drawn and the other
   * moves keep their ratio. The person's real dodges carry on a chat they were already in.
   */
  onPoint?: boolean;
  /** True when joining in unprompted: one line, no length band and no insult part. */
  interject?: boolean;
  dice?: PlanDice;
}

/** Longest a top-band reply is told it may run; well under Discord's 2000 and the 1800 rule. */
const TOP_BAND_MAX_CHARS = 800;

/** Fewest characters each line of a burst needs, so a band too short for two holds none. */
export const BURST_LINE_CHARS = 10;

/** Longest band a shout is planned in: shouted replies are a word or two. */
const CAPS_MAX_CHARS = 40;

/** Real answers quoted beside the insult line. */
const INSULT_SAMPLES = 3;

/** Real replies quoted beside the move line; a plain answer shows none, as it needs no model. */
const MOVE_SAMPLES = 3;

/** Outcomes other than hitting back, in the order the roll walks them. */
const NOT_HIT_BACK = ["brushOff", "laughOff", "argue", "ignore"] as const;

/**
 * How the insult reactions split. The real style hits back at their own share; turned up, a
 * little more often, capped at 15 points over, as at "twice as often" the model answered nearly
 * every jab with a crafted roast. The rest split by their own ratio; left unsplit, the model
 * always picks the brush-off and makes it a quip.
 * @param shares - Measured shares of each reaction.
 * @param style - How the persona is played.
 * @returns Share of each planned reaction, summing to 1; all of the rest is a brush-off when
 *   none of the four was measured.
 */
export function insultShares(
  shares: Pick<InsultReactions["shares"], PlannedInsultReaction>,
  style: PersonaStyle,
): Record<PlannedInsultReaction, number> {
  const { hitBack: real } = shares;
  const hitBack =
    style === "real" ? real : Math.min(0.9, Math.max(0.1, Math.min(real * 1.5, real + 0.15)));
  const rest = 1 - hitBack;
  const total = NOT_HIT_BACK.reduce((sum, r) => sum + shares[r], 0);
  const part = (r: (typeof NOT_HIT_BACK)[number]): number =>
    total > 0 ? (rest * shares[r]) / total : r === "brushOff" ? rest : 0;
  return {
    hitBack,
    brushOff: part("brushOff"),
    laughOff: part("laughOff"),
    argue: part("argue"),
    ignore: part("ignore"),
  };
}

/**
 * Draw one of the ten length bands the nine cut points make, evenly. The lower half gets a
 * ceiling only; the upper half a floor too, or the model stays medium; the top band a floor and
 * a generous ceiling, as it can run long.
 * @param cuts - Nine cut points in characters, never falling.
 * @param rng - Random source in [0, 1).
 * @param lowest - Shortest band that may be drawn, 0 to 9.
 * @returns The band and its bounds.
 */
function drawBand(
  cuts: readonly number[],
  rng: () => number,
  lowest = 0,
): { band: number; minChars?: number; maxChars: number } {
  const band = Math.min(9, lowest + Math.floor(rng() * (10 - lowest)));
  const at = (i: number): number => Math.max(1, cuts[i] ?? 1);
  if (band === 9) {
    return {
      band,
      minChars: at(8),
      maxChars: Math.max(at(8), Math.min(TOP_BAND_MAX_CHARS, at(8) * 3)),
    };
  }
  return band >= 5
    ? { band, minChars: at(band - 1), maxChars: at(band) }
    : { band, maxChars: at(band) };
}

/**
 * Lines in a burst: half the time from two up to their median, half from the median up to the
 * line count 9 in 10 of their bursts stay under, so the median lands where theirs does.
 * @param median - Median lines in their multi-line replies.
 * @param p90 - Their 90th percentile.
 * @param rng - Random source in [0, 1).
 * @returns At least two.
 */
function drawLines(median: number, p90: number, rng: () => number): number {
  const mid = Math.max(2, median);
  const top = Math.max(mid, p90);
  const [lo, hi] = rng() < 0.5 ? [2, mid] : [mid, top];
  return lo + Math.floor(rng() * (hi - lo + 1));
}

/**
 * Lines an answer to a known insult runs to: as many as one of their real answers of that kind
 * and length, picked at random. Their longer comebacks are mostly a few short lines in a row;
 * held to one line, the model fills the length with a polished roast.
 * @param answers - Their real answers of that kind.
 * @param minChars - Floor of the drawn band, if any.
 * @param maxChars - Ceiling of the drawn band.
 * @param rng - Random source in [0, 1).
 * @returns The line count, that of the answer nearest in length when none is in the band.
 */
function drawAnswerLines(
  answers: readonly string[],
  minChars: number | undefined,
  maxChars: number | undefined,
  rng: () => number,
): number {
  const alike = answers.filter(
    (a) => a.length >= (minChars ?? 0) && a.length <= (maxChars ?? Infinity),
  );
  const off = (a: string): number => Math.abs(a.length - (minChars ?? maxChars ?? 0));
  const nearest = [...answers].sort((a, b) => off(a) - off(b))[0];
  const picked = pickLines(alike, 1, rng)[0] ?? nearest;
  return picked?.split("\n").filter((l) => l.trim()).length || 1;
}

/**
 * Pick up to `count` different lines at random.
 * @param lines - The lines.
 * @param count - How many.
 * @param rng - Random source in [0, 1).
 * @returns The picks.
 */
function pickLines(lines: readonly string[], count: number, rng: () => number): string[] {
  const pool = [...lines];
  for (let i = 0; i < Math.min(count, pool.length); i++) {
    const j = i + Math.floor(rng() * (pool.length - i));
    [pool[i], pool[j]] = [pool[j]!, pool[i]!];
  }
  return pool.slice(0, count);
}

/**
 * Pick real lines to show with an instruction. When the reply is to swear, only lines that swear
 * are shown if there are any: a clean example beside "swear" is the one the model follows.
 * @param lines - The real lines, if any are kept.
 * @param count - How many.
 * @param swear - Whether the reply is to swear.
 * @param rng - Random source in [0, 1).
 * @returns The picks.
 */
function pickShown(
  lines: readonly string[] | undefined,
  count: number,
  swear: boolean,
  rng: () => number,
): string[] {
  if (!lines) return [];
  const sweary = swear ? lines.filter((l) => replyHas(l, "swear")) : [];
  return pickLines(sweary.length ? sweary : lines, count, rng);
}

/**
 * Roll what one reply holds. The length band comes evenly from the ten the cut points make. A
 * burst or a shout comes while its window is under the person's share and the band can hold it:
 * a burst's lines are capped at {@link BURST_LINE_CHARS} each, a shout needs one line and a band
 * of {@link CAPS_MAX_CHARS} at most; one the band can't hold waits for a later reply. Only an
 * interjection may react.
 * @param input - Measured rates, window states and the caller's re-ping choice.
 * @param rng - Random source in [0, 1), swappable for tests.
 * @returns The plan.
 */
export function rollReply(input: RollInput, rng: () => number = Math.random): ReplyPlan {
  const { stats, under } = input;
  const allowed = (habit: PlannedHabit): boolean => under[habit] ?? true;
  const plan: ReplyPlan = {
    question: allowed("question"),
    emoji: allowed("emoji"),
    laugh: allowed("laugh"),
    gif: allowed("gif"),
    sticker: allowed("sticker"),
    caps: false,
    reaction: "none",
  };
  if (input.rePing) plan.rePing = input.rePing;
  if (input.interject) {
    const share = input.reactionShare;
    plan.reaction = share === undefined ? "free" : rng() < share ? "only" : "none";
    return { ...plan, lines: 1 };
  }

  if (input.insult && input.insulted !== false) {
    plan.insult = drawInsult(input.insult, input, rng);
    if (input.insulted) plan.insulted = true;
  }
  // A known insult gets one length and line count, those of their real answers of its kind
  const answers =
    plan.insulted && plan.insult && plan.insult.reaction !== "ignore"
      ? input.insult?.samples?.[plan.insult.reaction]
      : undefined;
  const answerCuts = answers?.deciles;
  const ownLength = answerCuts?.length === 9;
  const cuts = ownLength
    ? answerCuts
    : input.pictureDeciles?.length === 9
      ? input.pictureDeciles
      : stats?.lengthDeciles;
  // Letting an insult slide means saying something else, and those answers run long (a median of
  // 43 characters against 25 over all replies); a one-word band comes out as "right", which
  // reads as taking the insult. So it draws from the longer half
  const slides = plan.insulted && plan.insult?.reaction === "ignore";
  if (cuts?.length === 9) Object.assign(plan, drawBand(cuts, rng, slides ? 5 : 0));
  if (stats?.medianLinesPerMulti !== undefined) {
    const most = stats.p90LinesPerMulti ?? 0;
    const burst = under.multiLine === true && most >= 2;
    const drawn = ownLength
      ? Math.min(drawAnswerLines(answers?.lines ?? [], plan.minChars, plan.maxChars, rng), most)
      : burst
        ? drawLines(stats.medianLinesPerMulti, most, rng)
        : 1;
    // Under two lines' worth the reply is one line; the window stays under for the next reply
    const fits = plan.maxChars === undefined ? drawn : Math.floor(plan.maxChars / BURST_LINE_CHARS);
    const lines = Math.min(drawn, fits);
    plan.lines = lines >= 2 ? lines : 1;
  }
  plan.caps =
    under.caps === true &&
    plan.lines === 1 &&
    plan.maxChars !== undefined &&
    plan.maxChars <= CAPS_MAX_CHARS;

  if (input.moves && !input.rePing && !plan.insulted) {
    const move = drawMove(input.moves, input.onPoint === true, rng, input.dice?.move);
    const swear = swears(input.moves.swear?.[move], input, rng);
    const real = move === "straight" ? undefined : input.moves.samples?.[move];
    plan.move = {
      move,
      samples: pickShown(real?.lines, MOVE_SAMPLES, swear, rng),
      ...(swear ? { swear } : {}),
    };
  }
  return plan;
}

/**
 * Whether the reply is to swear. Told only when it comes up: left to itself the model hardly
 * swears, so there is nothing to ban.
 * @param share - How often they swear in this kind of reply.
 * @param input - The caller's inputs, for a dealt draw.
 * @param rng - Random source in [0, 1).
 * @returns True to swear.
 */
function swears(share: number | undefined, input: RollInput, rng: () => number): boolean {
  return !!share && (input.dice?.swear ?? rng()) < share;
}

/**
 * Draw how an insult is taken, with real answers of that kind. While the message isn't known to
 * be an insult the answers' length band comes along too, beside the reply's own.
 * @param insult - Measured reactions.
 * @param input - The caller's inputs: the style, dealt draws and what is known of the message.
 * @param rng - Random source in [0, 1).
 * @returns The insult part of the plan.
 */
function drawInsult(
  insult: InsultReactions,
  input: RollInput,
  rng: () => number,
): NonNullable<ReplyPlan["insult"]> {
  const split = insultShares(insult.shares, input.style ?? "real");
  let left = input.dice?.insult ?? rng();
  const order: readonly PlannedInsultReaction[] = ["hitBack", ...NOT_HIT_BACK];
  // Rounding can leave the shares a hair under 1, so a draw past them takes the last one held
  const reaction =
    order.find((r) => split[r] > 0 && (left -= split[r]) < 0) ??
    order.findLast((r) => split[r] > 0) ??
    "brushOff";
  const swear = swears(insult.swear?.[reaction], input, rng);
  const real = reaction === "ignore" ? undefined : insult.samples?.[reaction];
  const drawn = {
    reaction,
    samples: pickShown(real?.lines, INSULT_SAMPLES, swear, rng),
    ...(swear ? { swear } : {}),
  };
  if (input.insulted || real?.deciles?.length !== 9) return drawn;
  const { minChars, maxChars } = drawBand(real.deciles, rng);
  return { ...drawn, ...(minChars !== undefined ? { minChars } : {}), maxChars };
}

/**
 * Draw one move at its measured share, with no boost: pushing a share up is what made the bot
 * roast at every jab.
 * @param moves - Measured moves.
 * @param onPoint - Whether to leave `dodge` out.
 * @param rng - Random source in [0, 1).
 * @param die - The draw that picks the move, rolled when left out.
 * @returns The move.
 */
function drawMove(
  moves: ReplyMoves,
  onPoint: boolean,
  rng: () => number,
  die: number = rng(),
): ReplyMove {
  const drawn = REPLY_MOVES.filter((m) => !(onPoint && m === "dodge"));
  const total = drawn.reduce((sum, m) => sum + moves.shares[m], 0);
  let left = die * total;
  return (
    drawn.find((m) => moves.shares[m] > 0 && (left -= moves.shares[m]) < 0) ??
    drawn.findLast((m) => moves.shares[m] > 0) ??
    "straight"
  );
}

/**
 * The log line for what a reply was rolled to be, so a live reply can be traced to its plan.
 * @param plan - The plan.
 * @param notes - Topic notes sent with it.
 * @returns Such as "🎲 Plan: insult hitBack, swear; topic notes: 1".
 */
export function planLogLine(plan: ReplyPlan, notes: number): string {
  const kinds = [
    plan.insult && [`insult ${plan.insult.reaction}`, plan.insult.swear && "swear"],
    plan.move && [`move ${plan.move.move}`, plan.move.swear && "swear"],
    plan.rePing && [`re-ping ${plan.rePing}`],
    plan.caps && ["shout"],
  ].flatMap((k) => (k ? [k.filter(Boolean).join(", ")] : []));
  return `🎲 Plan: ${kinds.join(" | ") || "none"}; topic notes: ${notes}`;
}

/** Number words for line counts, so "three lines" reads as chat and not as a spec. */
const COUNT_WORDS = [
  "zero",
  "one",
  "two",
  "three",
  "four",
  "five",
  "six",
  "seven",
  "eight",
  "nine",
  "ten",
];

/**
 * Characters a reply runs per word the model is told. Bands are told in words: told "at most 5
 * characters" the model still writes a 25-character clause, but it can count to two words. Its
 * words with their spaces come to about 5.4 characters and it runs a word over about one time
 * in four, so a band divided by 6 lands inside the band.
 */
const CHARS_PER_WORD = 6;

/**
 * A character count as a word count, as a number word up to ten. A ceiling rounds down: the
 * model writes up to a ceiling and often a word past it, so one rounded up overshoots the band.
 * @param chars - The characters.
 * @param ceiling - Whether the count is the most the reply may run to.
 * @returns At least one word.
 */
function wordCount(chars: number, ceiling = false): { n: number; text: string } {
  const words = chars / CHARS_PER_WORD;
  const n = Math.max(1, ceiling ? Math.floor(words) : Math.round(words));
  return { n, text: COUNT_WORDS[n] ?? String(n) };
}

/**
 * A length band as words.
 * @param minChars - Floor, if any.
 * @param maxChars - Ceiling, if any.
 * @param top - Whether this is the top band, which may run long.
 * @returns The words, or "" with neither bound.
 */
function lengthWords(
  minChars: number | undefined,
  maxChars: number | undefined,
  top: boolean,
): string {
  // The top band's ceiling is a loose "up to about", so it keeps the nearest count
  const max = maxChars !== undefined ? wordCount(maxChars, !top) : undefined;
  const unit = (n: number): string => (n === 1 ? "word" : "words");
  if (minChars !== undefined) {
    const min = wordCount(minChars);
    if (top || !max) {
      return `at least ${min.text} ${unit(min.n)}; it can run long this time${max && max.n > min.n ? `, up to about ${max.text}` : ""}`;
    }
    return min.n >= max.n
      ? `about ${max.text} ${unit(max.n)}`
      : `between ${min.text} and ${max.text} words`;
  }
  if (!max || maxChars === undefined) return "";
  // Told "one word, two at the very most" the model writes two, which is right for a band of
  // one word's worth; a band under that needs the flat wording
  if (maxChars < CHARS_PER_WORD) return "a single word";
  if (max.n === 1) return "one word, two at the very most";
  return max.n === 2 ? "one or two words" : `at most ${max.text} words`;
}

/**
 * A burst's length band as words on each line. Told a total, the model gives every line a full
 * clause and the burst runs to twice its band; a count per line holds.
 * @param minChars - Floor for the whole burst, if any.
 * @param maxChars - Ceiling for the whole burst.
 * @param lines - Lines in the burst.
 * @param top - Whether this is the top band, which may run long.
 * @returns The words.
 */
function burstWords(
  minChars: number | undefined,
  maxChars: number,
  lines: number,
  top: boolean,
): string {
  const max = wordCount(maxChars / lines, true);
  const min = minChars !== undefined ? wordCount(minChars / lines) : undefined;
  const unit = (n: number): string => (n === 1 ? "word" : "words");
  if (min && top) return `${min.text} ${unit(min.n)} or more on each line`;
  if (min && min.n < max.n) return `${min.text} to ${max.text} words on each line`;
  if (min) return `about ${max.text} ${unit(max.n)} on each line`;
  return max.n === 1 ? "a word or two on each line" : `at most ${max.text} words on each line`;
}

/**
 * Join words into a list: "a", "a or b", "a, b or c".
 * @param words - The items.
 * @param last - The word before the last item.
 * @returns The list.
 */
function listOf(words: readonly string[], last: string): string {
  return words.length > 1
    ? `${words.slice(0, -1).join(", ")} ${last} ${words.at(-1)}`
    : (words[0] ?? "");
}

/**
 * How each insult reaction is told. The hit back rules out comparing them to an object, the
 * model's stock roast: with only one wording of it named, the model moves to the next. Of 6
 * people checked, "built like" came up 6 times in about 158,000 replies.
 */
const INSULT_HOW: Record<PlannedInsultReaction, string> = {
  hitBack:
    'hit back with an actual insult aimed at them, blunt and dumb rather than clever: say it straight out and never compare them to an object, so no "built like a X" and no "you\'re a X with the Y of a Z"',
  brushOff: "brush it off flat, no insult back",
  laughOff: "laugh it off or play along, no insult back",
  argue: "argue the point itself, like a mate would, no insult or name-calling in it",
  ignore:
    'let it slide: no mention of the insult and no sign you are skipping past it, so no "anyway"; answer anything else in their message, or if there is nothing else say something of your own, never just "right" or "ok", which takes the insult',
};

/**
 * Said with every insult reaction, none of which is backing down: the model's politeness gives
 * ground by reflex, even when told to brush it off.
 */
const NO_GIVING_GROUND = 'no apologies, no "fair enough", no "no worries"';

/**
 * How the lines of a burst hang together. Told only a count and the words on each, the model
 * writes a list of matching one-liners, where people carry one thought over uneven lines.
 */
const BURST_HOW =
  "one thought carried on from line to line hitting enter between its parts and never in the middle of a phrase, some lines just a word, not a list of separate quips";

/** Ends an instruction when the reply is to swear. "Swear" alone gets a "damn" from the model. */
const WITH_SWEARING = ", with a real swear word in it";

/**
 * How each move is told. The plain answer is spelled out too: left unsaid, the model often makes
 * a joke instead. Its polite filler is named because the model falls back on it here, in up to a
 * third of one audit's plain answers, where 14 people checked use it in under 0.3% of replies.
 */
const MOVE_HOW: Record<ReplyMove, string> = {
  straight:
    'answer it plainly: no joke, no bit, and no polite filler like "fair enough", "all good", "no worries" or "moving on"',
  joke: "make a joke of it, absurd, dark or silly, not at their expense",
  tease: "take a jab at them, a real dig and not just a comment or a question",
  opinion: "give your own take on it: a view, a complaint or a disagreement",
  warm: "back them up, hyped or kind",
  dodge:
    "skip their point completely, no answer to it, no reaction to it and no sign you are skipping it; say something of your own about something else, as if carrying on your own thread",
};

/**
 * Real lines as the end of a plan line: quoted, with the warning not to copy them.
 * @param samples - The lines.
 * @returns The ending, or "." with none.
 */
function realOnes(samples: readonly string[]): string {
  return samples.length
    ? `, the way these real ones go: ${samples.map(quoteLine).join(" / ")}. Don't reuse one word for word.`
    : ".";
}

/** How each re-ping reaction is told. */
const RE_PING_HOW: Record<RePingReaction, string> = {
  carryOn: "carry on as if nothing happened, without mentioning the gap",
  annoyed: "be a bit put out at being chased",
  explain: "say in a few words why you didn't answer",
};

/**
 * Quote one real answer on a single line, its double quotes made single so the list reads.
 * @param line - The answer.
 * @returns The quoted answer.
 */
function quoteLine(line: string): string {
  return `"${line
    .replace(/\s*\n\s*/g, " ")
    .replace(/"/g, "'")
    .trim()}"`;
}

/**
 * The plan as the lines that end the dynamic system message. Banned habits are named, and
 * allowed ones are said to be fine too, so the model actually uses them when it may.
 * @param plan - The plan.
 * @returns The lines.
 */
export function renderPlan(plan: ReplyPlan): string {
  if (plan.reaction === "only") {
    return "This time just a reaction, nothing else: one [REACT: ...] tag, no words, GIF or sticker.";
  }
  const parts: string[] = [];
  const length = lengthWords(plan.minChars, plan.maxChars, plan.band === 9);
  const burst = plan.lines !== undefined && plan.lines > 1;
  const shape = burst
    ? `${COUNT_WORDS[plan.lines!] ?? String(plan.lines)} short lines, each sent as its own message, ${BURST_HOW}${plan.maxChars !== undefined ? `, ${burstWords(plan.minChars, plan.maxChars, plan.lines!, plan.band === 9)}` : ""}`
    : [plan.caps ? "shouted, all in capitals" : "", length, plan.lines === 1 ? "one line" : ""]
        .filter(Boolean)
        .join(", ");
  if (shape) parts.push(`This reply: ${shape}.`);
  if (length) parts.push("A request for detail, code or steps overrides the length.");

  const words: Array<[boolean, string, string]> = [
    [plan.question, "a question", "question"],
    [plan.emoji, "an emoji", "emoji"],
    [plan.laugh, "a laugh", "laugh"],
  ];
  const media: Array<[boolean, string, string]> = [
    [plan.gif, "a GIF", "GIF"],
    [plan.sticker, "a sticker", "sticker"],
  ];
  const banned = words.filter(([ok]) => !ok).map(([, , noun]) => `no ${noun}`);
  const bannedMedia = media.filter(([ok]) => !ok).map(([, , noun]) => noun);
  if (bannedMedia.length) banned.push(`no ${bannedMedia.join(" or ")}`);
  if (banned.length) {
    const text = banned.join(", ");
    parts.push(`${text[0]!.toUpperCase()}${text.slice(1)}.`);
  }
  const fine = [...words, ...media].filter(([ok]) => ok).map(([, item]) => item);
  if (fine.length) {
    const text = listOf(fine, "or");
    parts.push(`${text[0]!.toUpperCase()}${text.slice(1)} is fine in this one if it fits.`);
  }

  if (plan.insult) {
    const { reaction, samples, minChars, maxChars, swear } = plan.insult;
    const insultLength = lengthWords(minChars, maxChars, false);
    // Their real answers follow the line only when there are some to point at
    const how =
      reaction === "hitBack" && samples.length
        ? `${INSULT_HOW.hitBack}, as harsh as their real answers`
        : INSULT_HOW[reaction];
    const lead = plan.insulted
      ? "The message is an insult at you"
      : "If the message is an insult at you";
    parts.push(
      `${lead}: ${how}${swear ? WITH_SWEARING : ""}${insultLength ? `, ${insultLength}` : ""}, ${NO_GIVING_GROUND}${realOnes(samples)}`,
    );
  }
  if (plan.move) {
    const lead = plan.insult ? "If the message isn't an insult" : "This reply";
    parts.push(
      `${lead}: ${MOVE_HOW[plan.move.move]}${plan.move.swear ? WITH_SWEARING : ""}${realOnes(plan.move.samples)}`,
    );
  }
  if (plan.rePing) {
    parts.push(
      `You left their last message unanswered and they came back to you: ${RE_PING_HOW[plan.rePing]}.`,
    );
  }
  return parts.join(" ");
}

/** Spans emoji stripping leaves alone inside prose: links and bracketed tags such as [REACT: x]. */
const EMOJI_PROTECTED_RE = /https?:\/\/\S+|\[[^\]\n]*\]/g;

/**
 * A :shortcode: as the model writes one. It must start with a letter, so a time such as
 * "12:30:45" is never one, and must not touch a word character on either side, so the colons
 * in "ratio:lol: ok" are punctuation and not an emote.
 */
const SHORTCODE = String.raw`(?<!\w):[A-Za-z_][\w~-]*:(?!\w)`;

/**
 * An emoji as the model writes it: a pictograph with its skin tone, variation selector and
 * joined parts, a flag's pair of regional indicators, a live emote tag, or a :shortcode:. The
 * copyright, registered and trademark signs and the "\u203C" and "\u2049" marks count as pictographs in
 * Unicode but are typed as punctuation, so they stay.
 */
const EMOJI_RE = new RegExp(
  String.raw`(?![\u00A9\u00AE\u2122\u203C\u2049])\p{Extended_Pictographic}(?:\p{Emoji_Modifier}|\uFE0F|\u200D\p{Extended_Pictographic})*|\p{Regional_Indicator}{2}|<a?:\w+:\d+>|${SHORTCODE}`,
  "gu",
);

/**
 * Apply a transform to the prose of a reply outside the given spans, leaving each span as is.
 * @param text - Prose, with code already set aside.
 * @param spans - The spans to leave alone; a global pattern.
 * @param transform - Rewrites one stretch between spans.
 * @returns The text with every stretch between spans transformed.
 */
function mapOutside(text: string, spans: RegExp, transform: (part: string) => string): string {
  let out = "";
  let last = 0;
  for (const m of text.matchAll(spans)) {
    out += transform(text.slice(last, m.index)) + m[0];
    last = m.index + m[0].length;
  }
  return out + transform(text.slice(last));
}

/**
 * Tidy the gaps a removal left in a stretch of prose: doubled spaces and spaces before a line
 * break go, and so do runs of blank lines. A space at either end stays, as it may sit against
 * code or a link.
 * @param part - The prose after the removal.
 * @returns The tidied prose.
 */
function tidyGaps(part: string): string {
  return part
    .replace(/[ \t]{2,}/g, " ")
    .replace(/[ \t]+(?=\n)/g, "")
    .replace(/\n{3,}/g, "\n\n");
}

/**
 * Strip every emoji from a reply outside code, links and tags, tidying the gaps left in the
 * prose it touched. Code is never touched, so its indentation and blank lines survive.
 * @param text - Reply text from the model.
 * @returns The text without emoji.
 */
function stripEmoji(text: string): string {
  const strip = (part: string): string => {
    const stripped = part.replace(EMOJI_RE, "").replace(/\uFE0F|\u200D/g, "");
    return stripped === part ? part : tidyGaps(stripped);
  };
  const out = mapOutsideCode(text, (prose) => mapOutside(prose, EMOJI_PROTECTED_RE, strip));
  return out === text ? text : out.trim();
}

/**
 * Remove GIF placeholders and page links from the prose of a reply, leaving code alone.
 * Each stretch keeps the whitespace at its ends, so text against a fence stays where it was.
 * @param text - Reply text from the model.
 * @returns The text without GIF references.
 */
function stripGifsOutsideCode(text: string): string {
  const out = mapOutsideCode(text, (prose) => {
    if (!hasUnresolvedGif(prose)) return prose;
    const lead = /^\s*/.exec(prose)![0];
    const trail = /\s*$/.exec(prose)![0];
    const stripped = stripGifReferences(prose);
    return stripped ? `${lead}${stripped}${trail}` : `${lead}${trail}`;
  });
  return out === text ? text : out.trim();
}

/**
 * Spans a shout leaves in their own case: links, bracketed tags such as [GIF: ...], Discord
 * tokens such as <@id> and <:name:id>, and :shortcode: emotes.
 */
const CAPS_PROTECTED_RE = new RegExp(
  String.raw`https?:\/\/\S+|\[[^\]\n]*\]|<[^<>\s]+>|${SHORTCODE}`,
  "g",
);

/**
 * A reply in capitals outside code, links, tags, mentions and emotes, which only work as typed.
 * @param text - Reply text.
 * @returns The shouted text.
 */
function shout(text: string): string {
  return mapOutsideCode(text, (prose) =>
    mapOutside(prose, CAPS_PROTECTED_RE, (part) => part.toUpperCase()),
  );
}

/**
 * Take "anyway" off the start of each line. The model opens with it to skip past an insult or a
 * point even when told not to, where one person's 77 real answers that let an insult slide never
 * did. Text holding code is left alone, and so is a line that says nothing else.
 * @param text - The reply.
 * @returns The reply without it, the next word taking its capital.
 */
function dropAnyway(text: string): string {
  if (text.includes("`")) return text;
  return text.replace(/^(a)ny ?ways?\b[,.…]*[ \t]+(\S)/gim, (_, a: string, next: string) =>
    a === "A" ? next.toUpperCase() : next,
  );
}

/**
 * Hold a model reply to what its plan allows, where code can check it: an emoji goes when
 * not allowed (unless nothing else would be left), and so does a GIF, sticker or reaction tag;
 * a reaction-only plan keeps just the reaction tag, and with none is held like any reply. A
 * shout is put in capitals; a plan without one leaves the case alone. Runs on the raw reply,
 * before tags are acted on; the one-line rule is applied once GIFs resolve.
 * @param text - Reply text from the model.
 * @param plan - The reply's plan.
 * @returns The reply as allowed.
 */
export function enforcePlan(text: string, plan: ReplyPlan): string {
  const tag = plan.reaction === "only" ? reactTagIn(text) : undefined;
  if (tag) return tag;
  let out = text;
  if (plan.reaction === "none") out = resolveReactTag(out, null).text;
  if (!plan.sticker) out = resolveStickerTag(out, null).text;
  if (!plan.gif) out = stripGifsOutsideCode(out);
  if (!plan.emoji) {
    const stripped = stripEmoji(out);
    if (stripped) out = stripped;
  }
  if (plan.insulted || plan.move?.move === "dodge") out = dropAnyway(out);
  return plan.caps ? shout(out) : out;
}

/**
 * Whether a real reply fits a plan, for preferring examples that show the model this reply's
 * shape: no "?" when no question, within the length band, one line when one line.
 * @param plan - The reply's plan.
 * @returns A test on the example's reply text.
 */
export function exampleFits(plan: ReplyPlan): (reply: string) => boolean {
  return (reply) =>
    (plan.question || !reply.includes("?")) &&
    (plan.minChars === undefined || reply.length >= plan.minChars) &&
    (plan.maxChars === undefined || reply.length <= plan.maxChars) &&
    (plan.lines !== 1 || !reply.includes("\n"));
}

/**
 * Whether one answer goes out as a plain channel message instead of a Discord reply, at the
 * person's measured share of answers sent as replies.
 * @param replyShare - Their share of answers sent as a Discord reply; none always replies.
 * @param rng - Random source in [0, 1), swappable for tests.
 * @returns True for a plain message, with chance one minus the share.
 */
export function rollPlainMessage(
  replyShare: CountedShare | undefined,
  rng: () => number = Math.random,
): boolean {
  return !!replyShare && rng() >= replyShare.share;
}

/** Words in a row a reply may share with one of the bot's recent messages before it is a repeat. */
export const REPEAT_RUN_WORDS = 4;

/**
 * The same for a hit back, where a reused insult stands out sooner: 6 of one person's 109 real
 * ones shared three words in a row with their last ten messages.
 */
export const REPEAT_RUN_WORDS_HIT_BACK = 3;

/** The bot's own sent messages kept per channel for {@link repeatedRun}, live and in the audit. */
export const RECENT_OWN_KEEP = 10;

/**
 * A message as words for spotting a repeat: links and tags out, lower case, punctuation gone.
 * @param text - Message text.
 * @returns The words.
 */
function repeatWords(text: string): string[] {
  return text
    .replace(/https?:\/\/\S+|<[^<>\s]+>|\[[^\]\n]*\]/g, " ")
    .toLowerCase()
    .replace(/['’]/g, "")
    .replace(/[^\p{L}\p{N}]+/gu, " ")
    .trim()
    .split(" ")
    .filter(Boolean);
}

/**
 * The longest run of words in a row a reply shares with any of the bot's recent messages, when
 * it is {@link REPEAT_RUN_WORDS} or more, or is the whole of both however short: the bot
 * repeating its own bit. The two people checked gave the same answer twice within ten minutes
 * under 0.5% of the time. Words are compared lower case with punctuation stripped.
 * @param reply - The new reply.
 * @param recent - The bot's recent sent messages in this channel.
 * @param fewest - Words in a row that count as a repeat.
 * @returns The repeated run, or null when there is none.
 */
export function repeatedRun(
  reply: string,
  recent: readonly string[],
  fewest = REPEAT_RUN_WORDS,
): string | null {
  const words = repeatWords(reply);
  const whole = words.join(" ");
  let best: string[] = [];
  for (const earlier of recent) {
    const old = repeatWords(earlier);
    if (whole && old.join(" ") === whole) return whole;
    // Longest common run of words: run[j] is the run ending at words[i] and old[j]
    let prev = new Array<number>(old.length + 1).fill(0);
    for (let i = 1; i <= words.length; i++) {
      const row = new Array<number>(old.length + 1).fill(0);
      for (let j = 1; j <= old.length; j++) {
        if (words[i - 1] !== old[j - 1]) continue;
        row[j] = prev[j - 1]! + 1;
        if (row[j]! > best.length) best = words.slice(i - row[j]!, i);
      }
      prev = row;
    }
  }
  return best.length >= fewest ? best.join(" ") : null;
}

/**
 * The recent chat line a whole reply only says again, compared as {@link repeatedRun} does. The
 * two people checked sent a line someone else had just said in about 0.4% of messages, where the
 * model picks up a stray "right" from the chat and keeps answering with it.
 * @param reply - The new reply.
 * @param heard - What others just said, the message being answered included.
 * @returns The line, or null when the reply says anything else.
 */
export function echoedLine(reply: string, heard: readonly string[]): string | null {
  const whole = repeatWords(reply).join(" ");
  return (whole && heard.find((line) => repeatWords(line).join(" ") === whole)) || null;
}

/** Shortest shown real line whose word-for-word appearance inside a longer reply is a copy. */
export const COPY_MIN_CHARS = 20;

/**
 * The real line a reply reproduces: the whole reply equals one, or it holds one of
 * {@link COPY_MIN_CHARS} or more word for word. Both sides are trimmed and compared lower case.
 * @param reply - The reply.
 * @param samples - The person's real lines shown beside the insult or move line.
 * @returns The line copied, or null.
 */
export function copiedSample(reply: string, samples: readonly string[]): string | null {
  const r = reply.trim().toLowerCase();
  if (!r) return null;
  for (const sample of samples) {
    const s = sample.trim().toLowerCase();
    if (s && (r === s || (s.length >= COPY_MIN_CHARS && r.includes(s)))) return sample;
  }
  return null;
}

/** Why a reply gets its one re-ask, from {@link reAskFor}. */
export type ReAsk =
  | { repeated: string; echoed?: never; copied?: never }
  | { echoed: string; repeated?: never; copied?: never }
  | { copied: string; repeated?: never; echoed?: never };

/**
 * Whether a persona reply is asked for once more, and why. A run of words shared with one of the
 * bot's recent messages ({@link repeatedRun}) is checked first, then a line from the chat said
 * back ({@link echoedLine}), then one of the real answers its plan showed, reused
 * ({@link copiedSample}). One reason at most, so a reply is asked again once.
 * @param reply - The reply as it would be sent.
 * @param plan - The reply's plan.
 * @param recentOwn - The bot's recent sent messages in this channel.
 * @param heard - What others just said in the chat.
 * @returns The reason, or null for none.
 */
export function reAskFor(
  reply: string,
  plan: ReplyPlan,
  recentOwn: readonly string[],
  heard: readonly string[] = [],
): ReAsk | null {
  const fewest =
    plan.insulted && plan.insult?.reaction === "hitBack"
      ? REPEAT_RUN_WORDS_HIT_BACK
      : REPEAT_RUN_WORDS;
  const repeated = recentOwn.length ? repeatedRun(reply, recentOwn, fewest) : null;
  if (repeated) return { repeated };
  const echoed = echoedLine(reply, heard);
  if (echoed) return { echoed };
  const shown = [...(plan.insult?.samples ?? []), ...(plan.move?.samples ?? [])];
  const copied = shown.length ? copiedSample(reply, shown) : null;
  return copied ? { copied } : null;
}
