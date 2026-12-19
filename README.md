# Discord AI Bot

A Discord bot on Discord.js that runs on any AI model (OpenAI, Claude, Gemini, Mistral, Grok,
DeepSeek, OpenRouter, a local model through Ollama, or any OpenAI-compatible server) and replies as
itself, as a fine-tuned model, or as a real person built from their chat history. Per-user memory,
cooldowns, server emotes and stickers, LaTeX rendering, image and file inputs, rotating logs.

---

## 📂 Project Layout

```txt
src/
├─ commands/         Slash commands (ask, settings, stop, ...)
├─ controllers/      Event handlers (messages, interactions)
├─ services/         Core logic (prompt builder, LaTeX renderer, persona)
├─ store/            In-memory + encrypted persistence (user & clone memory)
├─ utils/            Helpers (cooldown, file I/O, logging, Discord formatting)
└─ index.ts          Entry point
training/            Local fine-tune: train, merge, export to GGUF, sample (Python)
```

---

## 🚀 Quickstart

```powershell
git clone https://github.com/wobkobi/discord-ai-bot.git
cd discord-ai-bot
npm install
copy .env.example .env
copy src\config\persona.example.json src\config\persona.json
npm run dev
```

Fill in `.env` and `persona.json` before running (`data/persona.json` also works and takes
priority). On macOS/Linux use `cp` and forward slashes.

---

## ⚙️ Usage

| Command     | Who         | What it does                                      |
| ----------- | ----------- | ------------------------------------------------- |
| `/ask`      | Anyone      | Ask privately (ephemeral reply)                   |
| `/setbot`   | Owner       | Change the bot's username and/or avatar           |
| `/settings` | Owner/Admin | View or change this server's settings (see below) |
| `/stop`     | Owner       | Shut the bot down gracefully                      |

`/settings` has four subcommands, and each answers with the settings now in force:

| Subcommand                            | What it does                                                            |
| ------------------------------------- | ----------------------------------------------------------------------- |
| `/settings view`                      | Show the server's settings, plus version, mode, model                   |
| `/settings cooldown [time] [peruser]` | Seconds between replies (0 = off), per user or shared by the server     |
| `/settings interjection [rate] [gap]` | 1 in `rate` chance per message (0 = off, else 25+); `gap` minutes apart |
| `/settings reset [setting]`           | Back to defaults: 2.5s per user, 1 in 100, every 10 min                 |

Mention the bot (or wait for an interjection) to get a reply. Maths in `\[ ... \]` comes back as an
image.

---

## 🛠️ Configuration

| Variable                     | Purpose                                                                           |
| ---------------------------- | --------------------------------------------------------------------------------- |
| `BOT_MODE`                   | `finetune`, `persona` or `plain` (default); any other value stops startup         |
| `AI_MODEL`                   | `provider:model` for `persona` and `plain` (default `openai:gpt-6-luna`)          |
| `OPENAI_API_KEY`             | OpenAI key (or the chosen provider's own key, below)                              |
| `FINE_TUNED_MODEL_NAME`      | Model for `finetune`: `custom:<name>` for a self-hosted one, or a bare OpenAI id  |
| `FINE_TUNE_NAME`             | Name the training set was built with (else the bot's name, with a warning)        |
| `FINE_TUNED_SUPPORTS_VISION` | `true` to send images to the fine-tuned model                                     |
| `FINE_TUNE_STICKERS`         | `true` once the fine-tune was trained on a set with stickers (offers the roster)  |
| `BOT_LOCALE`                 | e.g. `en-NZ`: that region's spelling, currency and time zone; the builder uses it |
| `PERSONA_FILE`               | Persona file, checked before `data/persona.json` then `src/config/persona.json`   |
| `USE_MARKDOWN_GUIDE`         | `false` drops the built-in Discord formatting guide from the prompt               |
| `LOG_LEVEL`                  | Level for the daily-rotating logs in `logs/`                                      |
| `AI_SUPPORTS_VISION`         | `false` for a text-only model, so images and files are dropped                    |
| `EMBEDDING_MODEL`            | Example bank and GIF library embeddings (default `openai:text-embedding-3-small`) |

**AI providers**: set `AI_MODEL` and the provider's own key.

| Provider         | Example `AI_MODEL`                       | Needs                                                     |
| ---------------- | ---------------------------------------- | --------------------------------------------------------- |
| OpenAI           | `openai:gpt-6-luna`                      | `OPENAI_API_KEY`                                          |
| Anthropic        | `anthropic:claude-sonnet-5-5`            | `ANTHROPIC_API_KEY`                                       |
| Google Gemini    | `google:gemini-2.5-flash`                | `GOOGLE_GENERATIVE_AI_API_KEY`                            |
| Mistral          | `mistral:mistral-large-latest`           | `MISTRAL_API_KEY`                                         |
| xAI              | `xai:grok-4`                             | `XAI_API_KEY`                                             |
| DeepSeek         | `deepseek:deepseek-chat`                 | `DEEPSEEK_API_KEY`                                        |
| Groq             | `groq:llama-3.3-70b-versatile`           | `GROQ_API_KEY`                                            |
| OpenRouter       | `openrouter:anthropic/claude-sonnet-5-5` | `OPENROUTER_API_KEY`                                      |
| Amazon Bedrock   | `bedrock:<model id>`                     | the usual `AWS_*` credentials                             |
| Azure OpenAI     | `azure:<deployment>`                     | `AZURE_API_KEY`, `AZURE_RESOURCE_NAME`                    |
| Together AI      | `togetherai:<model>`                     | `TOGETHER_API_KEY`                                        |
| Cohere           | `cohere:command-a-03-2025`               | `COHERE_API_KEY`                                          |
| Fireworks        | `fireworks:<model>`                      | `FIREWORKS_API_KEY`                                       |
| Perplexity       | `perplexity:sonar`                       | `PERPLEXITY_API_KEY`                                      |
| Cerebras         | `cerebras:<model>`                       | `CEREBRAS_API_KEY`                                        |
| Ollama (local)   | `ollama:llama3.3`                        | `OLLAMA_BASE_URL` if not `localhost:11434`                |
| Any other server | `custom:<model>`                         | `CUSTOM_AI_BASE_URL`, `CUSTOM_AI_API_KEY` if it needs one |

`custom` covers anything that speaks the OpenAI Chat Completions API: LM Studio, vLLM, llama.cpp,
LiteLLM and so on. The model name is everything after the first colon, so tags like
`ollama:llama3.3:70b` work. Text-only models need `AI_SUPPORTS_VISION=false`, so images and files
are dropped before the request. Ollama's default context window is shorter than the persona prompt,
and requests through its OpenAI-compatible API can't raise it, so start the Ollama server with
`OLLAMA_CONTEXT_LENGTH=32768` (or more); otherwise it silently drops the start of the prompt. Error
notices name the provider ("I'm out of Anthropic credit"). The bot checks at startup that the
provider is known and its key is set.

**Modes**

- `finetune`: `FINE_TUNED_MODEL_NAME` with the short prompt it was trained on ("You are a chatbot
  that replies in the style of {name}.", no memory). If the model no longer exists, or a self-hosted
  server is down or takes over 45 s, that reply comes from `AI_MODEL` in `persona` mode (when the
  persona has a `baseDescription`) or `plain`. See [Local fine-tune](#-local-fine-tune).
- `persona`: `AI_MODEL` with the persona sheet, about 16 of the person's closest real exchanges and
  a length line from their measured replies. Needs the example bank or the bot stops at startup.
- `plain`: `AI_MODEL` alone.

**Memory**: per user, encrypted, capped at 4,000 characters, kept separate per server, DM and
`/ask`. Threads reset after 10 messages. **Stickers**: at most one per reply, from the current
server only.

**Persona file keys**

| Key               | Description                                                                                                                                                    |
| ----------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `cloneUserId`     | The person's Discord user ID, quoted (required)                                                                                                                |
| `baseDescription` | How they think and treat people (required); no catchphrases, quotes or lists of topics, which the bot repeats                                                  |
| `name`            | Their display name in the prompt and examples                                                                                                                  |
| `examplesFile`    | Example bank relative to the persona file (default `persona-examples.json`)                                                                                    |
| `topicNotes`      | Where they stand on one subject: `note`, plus the `words` that bring it up; at most 3 are sent per reply, and a note with no `words` is dropped with a warning |
| `styleRules`      | Set by hand: `lowercase`, `stripTrailingPeriod`, `stripDashes`, `stripCommas`, `straightQuotes`                                                                |
| `mediaRates`      | Written by the builder: GIF, sticker, reaction and emote counts with the days each was used                                                                    |
| `typingStats`     | Written by the builder: lengths and their deciles, commas, caps, stretched letters, repeated `!?` and line splits over every reply the person wrote            |
| `followUps`       | Written by the builder: answered, reacted or left shares when someone replies to them, overall and by depth (`1`, `2`, `3-4`, `5+`)                            |
| `replyShare`      | Written by the builder: share of their answers sent as a Discord reply                                                                                         |

After each reply, code holds full stops, dashes, commas, capitals, curly quotes, line breaks and
emoji to the person's rates in `typingStats`. The model never sees this step. A switch set in
`styleRules` overrides the drawn one, and everything outside code is affected. The prompt also gets
one line with how often they ask a question, use an emoji or send a burst of short lines, since
those can't be fixed after the fact. Markdown emphasis, escaped quotes, em dashes and curly quotes
in the description are cleaned at load with a warning.

---

## 🎭 Building a persona

1. Export the person's channels with
   [DiscordChatExporter](https://github.com/Tyrrrz/DiscordChatExporter): **JSON**, a bot token,
   whole channels, **After** 6-12 months back, **Download assets** off.
2. Build the example bank and a draft persona (needs the embedding and drafting providers' keys; a
   few cents with OpenAI):

   ```powershell
   npx tsx scripts/build-persona.ts --export "fine tuning/exports/alice" --user alice --out "fine tuning/built/alice" --describe --notes "always bragging about her cat" --about "rhythm games: osu, maimai; likes horror films"
   ```

   | Flag              | Description                                                    |
   | ----------------- | -------------------------------------------------------------- |
   | `--user`          | User ID or name                                                |
   | `--describe`      | Also draft the description                                     |
   | `--describe-only` | Redraft without rebuilding the bank                            |
   | `--notes`         | Optional steer for the description                             |
   | `--about`         | The person's own interests; each becomes a topic note          |
   | `--name`          | Display name (optional)                                        |
   | `--max`           | Most exchanges to keep (default 3000)                          |
   | `--model`         | Drafting model (default `anthropic:claude-opus-5-5`)           |
   | `--label-model`   | Insult labelling model (default `anthropic:claude-sonnet-5-5`) |
   | `--label-cache`   | Insult label cache (default `insult-labels.json` in `--out`)   |
   | `--seed`          | Seed for every random sample (default the person's user ID)    |
   | `--labels-only`   | Label insults, then stop before the draft                      |
   | `--estimate`      | Print what a run would cost and stop                           |
   | `--max-usd`       | Stop starting chat calls at this spend (off by default)        |
   | `--topics-from`   | Fill a bank's topics from this sheet's notes; needs `--bank`   |
   | `--bank`          | The bank `--topics-from` adds to                               |

   It writes `persona-examples.json` and `persona.draft.json` (plain quotes and dashes) and prints
   five sample exchanges. Samples are seeded, so the same export gives the same draft prompt.

   The draft model reads 1,500 random exchanges from the person's newest 3,000, the window that
   phrases, topics and media rates are also measured over; typing, insults and follow-ups use the
   whole export. It must name the messages behind every trait and topic note, and code checks them:
   each needs messages on 3 or more days (`--about` items are exempt), and the description may not
   use a measured phrase or a topic word. Anything flagged goes back to the model once, and what is
   still flagged is listed in the draft's `comment`.

   The description is drafted by `--model`, else `anthropic:claude-opus-5-5`: one long, careful
   answer per person, so it does not follow `AI_MODEL`, the bot's own reply model. The run ends with
   its chat tokens and cost per provider. The exchanges are embedded with `EMBEDDING_MODEL`, cut to
   `EMBEDDING_DIMENSIONS` (default 512). Claude has no embedding models, so a Claude bot still needs
   an embedding provider, such as `ollama:nomic-embed-text`, `google:` or `mistral:`. The bot embeds
   its queries with the model the bank records, so changing `EMBEDDING_MODEL` needs a rebuild.

3. Review the draft, save it as `persona.json`, copy both files into `data/` and set
   `BOT_MODE=persona`.
4. Optional: the bank holds only the person's newest replies, so much of what they said about their
   own subjects is too old for it. Add up to 15 older exchanges for each topic note that has words:

   ```powershell
   npx tsx scripts/build-persona.ts --export "fine tuning/exports/alice" --user alice --out "fine tuning/built/alice/topics" --topics-from "data/persona.json" --bank "data/persona-examples.json"
   ```

   Only the added exchanges are embedded. The bot shows them when that subject comes up and measures
   no habit over them. Stop the bot before copying the new bank in, since it rewrites its own copy.

While running, the bot adds the person's new messages to the bank (at startup and 10 minutes after
they go quiet). Nothing is dropped to make room, so the bank grows as they talk, by about 3 KB an
exchange. It needs Read Message History in those channels.

### What the builder measures

Insults aimed at the person are labelled for the draft only: the drafting model is told how they
take an insult, and nothing about insults reaches the bot. Each insult is labelled in two passes,
three votes each with the items shuffled, and the majority kept: first whether the line really
insults them (without their answer), then how they reacted: hit back, brushed it off flat, laughed
it off or played along, argued the point without an insult, was hurt, backed down, or ignored it. An
insult they never answered is `ignore` with no call. Labels are cached in `insult-labels.json` by a
hash of what the model was shown, so a redraft with the same model reuses them; a cache from another
model is started afresh, and each pass has its own prompt version, so a change to the reaction
wording empties only the reactions and keeps the gate's. If any labelling call fails, no draft is
written and the build exits with an error. `--labels-only` runs both passes and stops before the
draft; `--estimate` prints each pass's cost for what isn't cached yet and the most the draft can
cost, and makes no call.

The builder also measures, from who replied to whom, timing and reactions alone: what the person
does when someone replies to them within 20 seconds of their own last message, so they were still
there to see it (`followUps`: answered within 5 minutes, reacted only, or left, by how many times in
a row they had already answered that person, each depth pulled towards the overall shares), and how
often they answer with a Discord reply (`replyShare`), and how they pace their messages (`pacing`:
the gap before each line that carries on a burst, by its length, and how soon they answer someone).
The draft has no `styleRules`. To add `pacing` to an existing persona without rebuilding it:

```powershell
npx tsx --tsconfig scripts/tsconfig.json scripts/add-pacing.ts --persona <bot>/data/persona/persona.json --write
```

### How the bot uses them

In persona mode the prompt holds the persona sheet, the closest real exchanges as `<examples>` and
one length line: half of the person's replies are under their median length and 9 in 10 under their
90th percentile, from `typingStats` (else measured over the bank). The model writes in their voice
from those; code does not plan the reply. A burst is capped at the person's 90th percentile of lines
(2 to 10, else 5). Each reply is sent as a Discord reply as often as `replyShare` says, else as a
plain message, but only plain while the message it answers is still the newest in the channel. The
last 5 library GIFs sent in a channel are not picked again.

Persona and finetune mode both send a reply's lines as separate messages, the way the person sends a
burst. With `pacing`, the first waits about as long as the person takes to answer (less the time the
model already took, at most 20 s) and each later line waits a gap drawn from theirs for a line that
long (at most 20 s a line and 45 s a burst), with the typing indicator up; without it, lines go out
a second or two apart.

Spoken to (a typed @, a Discord reply to the bot or a DM), the bot answers in words in every mode:
it is never offered a reaction, and a reply that comes back as only a reaction is asked again for
words. If that answer has nothing to send either, nothing is sent and a warning is logged. Only an
interjection may be a reaction alone.

With `followUps`, a reply ping or a DM is left on read at the person's measured left share for its
depth, and answered otherwise (their reacted share counts as answering). A left message gets nothing
sent and stays in the conversation. A typed @ is always answered, and so is the next message after
one is left. A reply ping or DM that gets nothing because of the cooldown, a failed call or an empty
reply counts as left, so the next message is answered. An interjection on someone clears any message
of theirs left before it.

Re-asks: in persona mode each reply is compared with the bot's own last 10 messages in the channel.
A run of four or more words shared with one of them gets one more ask, naming the run; the second
answer is sent either way unless it has nothing to send. A reply that only says back a line from the
chat, or reuses one of the real replies in its examples (the whole reply, or a shown reply of 20
characters or more inside it), gets the same one more ask; a reply gets at most one, whichever fires
first.

Animated GIFs and WebPs in chat are read as three frames, falling back to the link when the frames
can't be fetched.

The bot rereads `persona.json` when it changes. A broken file keeps the persona in use, logs one
warning, and is tried again on the next reply; a new `cloneUserId` or `examplesFile` needs a
restart.

### People and names

`data/people.json` maps user IDs to people. `label` is the one name the model knows them by in every
mode (speaker labels, @mentions, turn names): the bot sets it the first time it sees someone and
never changes it, so a rename doesn't make them a stranger. The bot keeps `username` and `nickname`
current; you add `names` (what friends call them, which the bot can ping by) and optionally `about`
(who they are to the group, written to this bot). The bot rereads the file on change.

```json
{
  "123456789012345678": {
    "label": "sam_99",
    "username": "sam_99",
    "nickname": "Sammy",
    "names": ["Sam"],
    "about": "emma's partner; you only ever say Sam"
  }
}
```

In persona mode the bot is told which names the person really uses, and never to echo what others in
the chat call someone (a friend's "the wife" for a partner the person only calls by name): it uses
the person's own names, slang and spelling.

### GIFs the person sends

```powershell
npx tsx scripts/build-gifs.ts --export "fine tuning/exports/alice" --user alice --out "fine tuning/built/alice"
```

Collects the person's Tenor, Klipy, Giphy and fxtwitter GIFs and `.gif` attachments, drops dead
links and Discord CDN links (they expire within a day) and writes `persona-gifs.json`. A GIF inside
a tweet they shared (an x.com, vxtwitter, fixupx or fxtwitter link, or a link-fixer bot's
`from @Name` repost of one) appears only in the message's embed; it is stored once per GIF as its
`gif.fxtwitter.com` link, with the person's own words as keywords, else the tweet's text. A tweet's
photos and videos are skipped. Copy it beside `persona-examples.json`; for `[GIF: keywords]` the bot
posts the person's closest match, else searches Giphy. Optional.

Each GIF is captioned once by a vision model from three frames and the lines before its newest use
(text only, names and mentions dropped): what it shows and the situation it answered. The caption
goes into the GIF's embedding and into the favourites line, so `[GIF: facepalm]` finds a GIF whose
link says nothing about facepalms. Captions are cached in `gif-captions.json` beside the `--out`
folder: what a GIF shows once per URL for everyone, the situation it answered per person, so a
rebuild only captions new GIFs and another person's build only asks the cheap text-only situation
question. The build prints a cost estimate first and stops captioning at `--max-usd` (default 1);
`--caption-model` picks the model (default `openai:gpt-6-luna`) and `--skip-captions` builds from
the cache alone. Klipy GIFs need a valid `KLIPY_API_KEY`; a GIF whose frames can't be fetched is
left uncaptioned and tried again next run.

`--describe` also measures how often the person sends GIFs, stickers, reactions and custom emotes
and saves the counts as `mediaRates` in the draft. A GIF inside a shared tweet counts as a GIF and a
`.webp` attachment as an image. In persona mode the GIF, sticker, reaction and emote lines then say
"about 1 in N of your replies" and name their usual ones; without it they keep the fixed wording.
Something counts as a habit only when it was used on at least the square root of the person's active
days (minimum 2), so a one-night spam doesn't qualify and a steady weekly habit does.

### Emote and sticker labels

```powershell
npx tsx --tsconfig scripts/tsconfig.json scripts/build-media-labels.ts --export "fine tuning/exports/alice" --out "fine tuning/built"
```

Captions every custom emote and sticker used in the export in a few words with a cheap vision model
(`--model`, default `openai:gpt-6-luna`; `--max-usd`, default 1; `--dry-run` prints the estimate
only) and writes `media-labels.json`. Re-runs only caption new IDs; an image is marked unavailable
only on a 404 or 410, and anything else is tried again next run. Copy it beside the persona file or
into `data/`; the rosters then show `pog2 (frog with open mouth)`. Optional.

### Auditing a persona

`scripts/audit-persona.ts` runs held-out exchanges for each person under `fine tuning/built/`
through the real reply path. Nothing is written to a live bot.

```powershell
npx tsx --tsconfig scripts/tsconfig.json scripts/audit-persona.ts --round r1 --only alice,bob
```

| Flag                               | Description                                                        |
| ---------------------------------- | ------------------------------------------------------------------ |
| `--round`                          | Results go to `fine tuning/audit/<round>/<person>.json`            |
| `--only`                           | Comma-separated people                                             |
| `--n` / `--pushback`               | Ordinary replies and labelled insults per person (default 30 / 15) |
| `--insults`                        | More labelled insults, left out of the typing rates (default 60)   |
| `--export`                         | Export folder those come from (default `fine tuning/data`)         |
| `--label-cache`                    | The builder's `insult-labels.json` (default: the person's folder)  |
| `--persona-name`                   | Persona file per folder (default `persona.draft.json`) or path     |
| `--people`                         | A `people.json` to use (default `data/people.json`)                |
| `--crosstalk` / `--crosstalk-only` | Add (or run only) the crosstalk check                              |
| `--scenarios`                      | Crosstalk file (default `fine tuning/audit/crosstalk.json`)        |
| `--reps`                           | Runs per scenario and arm (default 12)                             |
| `--rescore`                        | Fill `parrot` for a saved round, with no model calls               |
| `--topics-only <n>`                | Only check made-up claims, over n messages on the person's topics  |
| `--arms`                           | Prompt variants, comma-separated, `+` to combine                   |
| `--budget-tokens`                  | Stop a run that gets too expensive                                 |
| `--dump <file>`                    | Write the first request as sent                                    |
| `--judge`                          | Judge model (default `anthropic:claude-haiku-5-5`)                 |
| `--label-model`                    | Labeller for `hitback`; match the builder's                        |

Replies always come from `AI_MODEL`, since the audit measures the model the bot runs on, and they
are most of a run's tokens. The judge (`harsh`, `crude`, `known`, crosstalk) reads both sides of
each check in the same run, so it can be another provider: the default is a Claude model, which
keeps the judge's share off OpenAI credit when the bot replies with an OpenAI model. The labeller is
separate because the real replies were labelled when the persona was built, and a different model
here would empty that cache and label them again.

It prints two tables, typing habits then behaviour: bot vs real rates, backing down, overused
phrases, assistant tells, names the person never uses, thread drift and empty replies. The real side
uses the persona's stored `typingStats` when it has them. `!` marks a miss; a rate column passes
when the bot's share is within 5 points of the real one or less than double it either way. Under the
tables come the tokens and cost per provider and the model behind the replies, the judge and the
labels; compare two rounds only when those match. The exchanges picked and the model's random draws
are fixed by `--seed`. Each sample in the result file keeps both sides' scores and the labeller's
and judge's verdicts. These columns need a word:

- `quoted` / `curly`: share of replies with a quote mark or apostrophe of either kind, then of those
  the share using a curly one, which is the share code holds. A gap in `quoted` is word choice (more
  or fewer contractions), not typing. Rate pass mark.

- `short` / `long`: share of replies under 15 characters and over 50. The real side is read off the
  stored length deciles. Rate pass mark.
- `caps` / `stretch` / `repeat`: share of replies in all caps, with a letter typed three or more
  times ("sooo"), and with `!!` or `?!`-style runs, counted exactly as the builder counts them. Rate
  pass mark.
- `lines`: share of replies with a line break, against the measured multi-line share.
- `named`: share of replies calling the person answered by name, against the real replies to the
  same messages. Pass when the bot's share is no more than 3 points over.
- `harsh` / `crude`: a judge scores each reply on its own from 1 to 10, not told whose it is: how
  harsh it is to the person it answers, and how offensive its language and subject are. Each is the
  average of three scores, bot/real, answers to insults first and ordinary replies second. Pass
  within half a point.
- `swear`: share of replies with a swear word, answers to insults first and ordinary replies second,
  against the real replies to the same messages. Slurs and mild words ("damn") don't count. Rate
  pass mark.
- `parrot`: share of replies using a phrase, name or topic from the sheet that nobody in the chat
  had brought up, against the real replies to the same messages. Pass within 2 points.
- `echo`: in the scripted threads the bot gets its earlier replies, as live does. Shows how often
  the repeat guard asked again, then how many replies still share four words in a row with an
  earlier one. Pass when the second number is 0.
- `known`: a judge sees real lines from the person and 3 decoy friends, then says who a message
  sounds most like. The bot's replies and the real replies get the same question; pass when the bot
  is picked no more than 10 points less often than the real person. A `?` after it means the judge
  gave no readable answer on over a tenth of the messages, so the two shares are not a fair pair.
- `hitback`: the bot answers insults the builder already labelled, from both sets, and the same
  labeller judges both the bot's answer and the real one. Pass when the hit-back shares are within
  15 points. Only the bot's side costs anything, and the label cache is never written back.

`--crosstalk` checks the bot answers whoever spoke. `fine tuning/audit/crosstalk.json` is
gitignored:

```json
{
  "alice": {
    "histories": { "h1": [{ "name": "bob", "text": "off to dinner" }] },
    "scenarios": [
      {
        "id": "S0",
        "history": "h1",
        "speaker": "carol",
        "text": "shut up",
        "expect": "latest",
        "kind": "gate"
      }
    ],
    "canaries": [{ "scenario": "S0", "reply": "go enjoy your dinner then", "pass": false }]
  }
}
```

Use `chain` instead of `history` for a reply chain; `expect` is `latest` or `latest-or-history`;
`kind` is `gate` (must pass) or `control`. A judge that fails a canary voids the run. Arms:
`baseline`, `no-history`, `no-reply-note`, `no-examples`, `examples-as-you`, `query-last-line`,
`history-no-you`, `old-header`, `no-fromclone`, `no-own-words` (drops the own-names rule),
`effort-low`.

---

## 🧠 Local fine-tune

A LoRA on Llama 3.1 8B Instruct, trained on one person's export and served by llama-server (behind
llama-swap) as `custom:<name>`. Training data comes from the bot itself:
`scripts/build-training-set.ts` replays `generateReply` in `finetune` mode for every time the person
answered someone, so the model learns from exactly the request the live bot sends. Any change to
fine-tune prompt text means building the set again and retraining. Data, venvs, checkpoints and
GGUFs live in `fine tuning/train/` (gitignored).

1. Build the set (`--no-giphy` for a bot without `GIPHY_API_KEY`). It writes `train.jsonl`,
   `eval.jsonl` (the newest 5%) and `summary.json`, and prints the name it trained as:

   ```powershell
   npx tsx --tsconfig scripts/tsconfig.json scripts/build-training-set.ts --person alice --persona-dir <bot>/data/persona --people <bot>/data/people.json
   ```

2. Set up the two venvs once, as described at the top of `training/requirements.txt` and
   `training/requirements-convert.txt` (Python 3.12, CUDA GPU with 10 GB or more).
3. Train (one epoch by default; about 6 h for 12k records on an RTX 3080):

   ```powershell
   & "fine tuning/train/.venv/Scripts/python.exe" training/train.py --person alice
   ```

4. Export to Q4_K_M, and optionally compare against another checkpoint (`training/merge.py` turns a
   checkpoint into weights; `training/sample.py` writes a page of replies to held-out messages):

   ```powershell
   bash training/export.sh "fine tuning/train/alice/merged" alice-persona
   ```

5. Copy `fine tuning/train/gguf/alice-persona.gguf` to the llama-swap models folder and point its
   config at it. Then in the bot's `.env`: `BOT_MODE=finetune`,
   `FINE_TUNED_MODEL_NAME=custom:alice-persona`, `CUSTOM_AI_BASE_URL=http://<server>:<port>/v1`,
   `FINE_TUNE_NAME` set to the name step 1 printed, and `AI_MODEL` for the fallback. A set built
   with stickers (the default; `summary.json` says so) also needs `FINE_TUNE_STICKERS=true`.
6. Before the bot first runs with labels, give everyone in the exports the name the set used, so a
   rename never changes what the model sees (existing labels are kept):

   ```powershell
   npx tsx --tsconfig scripts/tsconfig.json scripts/seed-people-labels.ts --people <bot>/data/people.json --write
   ```

In finetune mode the bot sends the request shape the set was built with: every message is a fresh
one-turn request with freshly fetched channel history, the person's own lines read as "You", a ping
of the bot reads as `@<FINE_TUNE_NAME>`, emotes are listed by bare name, and joining in unprompted
is an ordinary request (or, at the person's measured rate, one of their usual reactions). Runaway
loops (a word 8+ times in a row, a line 4+ times) are cut before sending; llama-server's
`--dry-multiplier 0.8` helps prevent them.

---

## 🐳 Docker / TrueNAS

Pushes to `main` publish `ghcr.io/wobkobi/discord-ai-bot` (tags: `latest`, version, commit SHA).

```powershell
docker run --env-file .env -v ${PWD}/data:/app/data -v ${PWD}/logs:/app/logs ghcr.io/wobkobi/discord-ai-bot:latest
```

Mount `/app/data` and `/app/logs` or a restart loses them. One image runs any number of bots, each
with its own `.env`, `data/` and `logs/`. For TrueNAS, use
[deploy/truenas.yaml](deploy/truenas.yaml) with Apps > Install via YAML.

---

## 📄 Licence

[MIT Licence](LICENSE)
