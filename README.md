# Discord AI Bot

A Discord bot on Discord.js that runs on any AI model (OpenAI, Claude, Gemini, Mistral, Grok,
DeepSeek, OpenRouter, a local model through Ollama, or any OpenAI-compatible server) and replies as
itself, as a fine-tuned model, or as a caricature of a real person built from their chat history.
Per-user memory, cooldowns, server emotes and stickers, LaTeX rendering, image and file inputs,
rotating logs.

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
| `/settings view`                      | Show the cooldown and interjection settings, plus version, mode, model  |
| `/settings cooldown [time] [peruser]` | Seconds between replies (0 = off), per user or shared by the server     |
| `/settings interjection [rate] [gap]` | 1 in `rate` chance per message (0 = off, else 25+); `gap` minutes apart |
| `/settings reset [setting]`           | Back to defaults: 2.5s per user, 1 in 100, at most one every 10 min     |

Mention the bot (or wait for an interjection) to get a reply. Maths in `\[ ... \]` comes back as an
image.

---

## 🛠️ Configuration

| Variable                     | Purpose                                                                           |
| ---------------------------- | --------------------------------------------------------------------------------- |
| `BOT_MODE`                   | `finetune`, `persona` or `plain` (default); any other value stops startup         |
| `AI_MODEL`                   | `provider:model` for `persona` and `plain` (default `openai:gpt-6-luna`)          |
| `OPENAI_API_KEY`             | OpenAI key (or the chosen provider's own key, below)                              |
| `FINE_TUNED_MODEL_NAME`      | Model for `finetune`                                                              |
| `FINE_TUNE_NAME`             | Display name used in fine-tune training (else the bot's name, with a warning)     |
| `FINE_TUNED_SUPPORTS_VISION` | `true` to send images to the fine-tuned model                                     |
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

- `finetune`: `FINE_TUNED_MODEL_NAME` with its training prompt ("You are a chatbot that replies in
  the style of {name}."). If the model no longer exists it falls back to `persona` (when the persona
  has a `baseDescription`) or `plain`.
- `persona`: `AI_MODEL` with the persona, about 16 of the person's closest real exchanges, their
  recent messages and their measured rates. Needs the example bank or the bot stops at startup.
- `plain`: `AI_MODEL` alone.

**Memory**: per user, encrypted, capped at 4,000 characters, kept separate per server, DM and
`/ask`. Threads reset after 10 messages. **Stickers**: at most one per reply, from the current
server only.

**Persona file keys**

| Key               | Description                                                                                                  |
| ----------------- | ------------------------------------------------------------------------------------------------------------ |
| `cloneUserId`     | The person's Discord user ID, quoted (required)                                                              |
| `baseDescription` | Who they are and how they write (required)                                                                   |
| `name`            | Their display name in examples and style samples                                                             |
| `examplesFile`    | Example bank relative to the persona file (default `persona-examples.json`)                                  |
| `caricature`      | What to turn up (see [The caricature](#the-caricature)); omit for a faithful clone                           |
| `styleRules`      | `lowercase`, `stripTrailingPeriod`, `stripDashes`, `stripCommas`, `straightQuotes`                           |
| `insultReactions` | Written by the builder: `hitBack`, `brushOff`, `hurt`, `concede`, `ignore` shares, plus `kys` and `slurBack` |
| `mediaRates`      | Written by the builder: GIF, sticker, reaction and emote counts with the days each was used                  |
| `nameAddress`     | Written by the builder: share of replies that call someone by name                                           |
| `typingStats`     | Written by the builder: lengths, commas, caps and line splits over every reply the person wrote              |

`styleRules` apply outside code. In persona mode `stripCommas` defaults on when under 3% of the
person's replies have a comma (set it to `false` to turn it off), and curly quotes, line starts and
sentences split across lines are matched to the person's measured rates; `straightQuotes` set either
way overrides the quotes. Markdown emphasis, escaped quotes, em dashes and curly quotes in the
description and caricature are cleaned at load with a warning.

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

   | Flag              | Description                                                              |
   | ----------------- | ------------------------------------------------------------------------ |
   | `--user`          | User ID or name                                                          |
   | `--describe`      | Also draft the description and caricature                                |
   | `--describe-only` | Redraft without rebuilding the bank                                      |
   | `--notes`         | Optional steer for the caricature                                        |
   | `--about`         | The person's own interests; each is used at the rate their messages name |
   | `--name`          | Display name (optional)                                                  |
   | `--max`           | Most exchanges to keep (default 3000)                                    |
   | `--model`         | Drafting model (default `AI_MODEL`)                                      |
   | `--label-model`   | Insult labelling model (default `openai:gpt-6-luna`)                     |
   | `--label-cache`   | Insult label cache (default `insult-labels.json` in `--out`)             |
   | `--seed`          | Seed for every random sample (default the person's user ID)              |

   It writes `persona-examples.json` and `persona.draft.json` (plain quotes and dashes) and prints
   five sample exchanges. Samples are seeded, so the same export gives the same draft prompt. Quotes
   the person said fewer than 3 times are listed in the draft's `comment`.

   The description is drafted by `--model`, else `AI_MODEL`, else `openai:gpt-6.1-terra`. The
   exchanges are embedded with `EMBEDDING_MODEL`, cut to `EMBEDDING_DIMENSIONS` (default 512).
   Claude has no embedding models, so a Claude bot still needs an embedding provider, such as
   `ollama:nomic-embed-text`, `google:` or `mistral:`. The bot embeds its queries with the model the
   bank records, so changing `EMBEDDING_MODEL` needs a rebuild.

3. Review the draft, save it as `persona.json`, copy both files into `data/` and set
   `BOT_MODE=persona`.

While running, the bot adds the person's new messages to the bank (at startup and 10 minutes after
they go quiet). It needs Read Message History in those channels.

### The caricature

Personas are the person turned up to 11. The `caricature` makes their edges go further than in life,
never more often: hitting back at insults, crudeness, bluntness, hot takes, bits, roasting, and
slurs they already use. Typing (spelling, length, caps), catchphrases, pet topics and emotes stay at
their measured rates. Measured `insultReactions` set the insult rule: the bot hits back a little
more often than they did (1.5 times their share, at most 15 points more), and when it hits back at a
slur it throws one back as often as they did, never more. It never adds slurs they don't use. The
`kys` shares come from few replies, so the builder pulls them towards the person's shares for other
insults by a weight measured from how much their reactions differ between insulters, and stores the
raw count.

Each insult is labelled in two passes, three votes each with the items shuffled, and the majority
kept: first whether the line really insults them (without their answer), then how they reacted. An
insult they never answered is `ignore` with no call. Labels are cached in `insult-labels.json` by a
hash of what the model was shown, so a redraft with the same model reuses them; a cache from another
model or prompt version is started afresh. If any labelling call fails, no draft is written and the
build exits with an error.

### People and names

`data/people.json` maps user IDs to people. The bot fills in `username` and `nickname`; you add
`names` (what friends call them, which the bot can ping by) and optionally `about` (who they are to
the group, written to this bot). The bot rereads the file on change.

```json
{
  "123456789012345678": {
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
days (minimum 2), so a one-night spam doesn't qualify and a steady weekly habit does. It also
measures how often their replies call someone by name (a name at the start or end of a reply, or set
off by a comma, counted over replies to someone else) and saves it as `nameAddress`; the bot then
drops a leading or trailing name of the person it answers once it is over that share.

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

| Flag                               | Description                                                       |
| ---------------------------------- | ----------------------------------------------------------------- |
| `--round`                          | Results go to `fine tuning/audit/<round>/<person>.json`           |
| `--only`                           | Comma-separated people                                            |
| `--n` / `--pushback`               | Ordinary and pushback exchanges per person (default 30 / 15)      |
| `--insults`                        | Insults drawn from the export for `hitback` (default 60, 0 skips) |
| `--export`                         | Export folder those come from (default `fine tuning/data`)        |
| `--label-cache`                    | The builder's `insult-labels.json` (default: the person's folder) |
| `--persona-name`                   | Persona file per folder (default `persona.draft.json`) or path    |
| `--people`                         | A `people.json` to use                                            |
| `--crosstalk` / `--crosstalk-only` | Add (or run only) the crosstalk check                             |
| `--scenarios`                      | Crosstalk file (default `fine tuning/audit/crosstalk.json`)       |
| `--reps`                           | Runs per scenario and arm (default 12)                            |
| `--arms`                           | Prompt variants, comma-separated, `+` to combine                  |
| `--budget-tokens`                  | Stop a run that gets too expensive                                |
| `--dump <file>`                    | Write the first request as sent                                   |
| `--judge`                          | Judge model (default `openai:gpt-6-luna`); replies use `AI_MODEL` |

It prints bot vs real rates, backing down, overused phrases, assistant tells, names the person never
uses, thread drift and empty replies. The real side uses the persona's stored `typingStats` when it
has them. `!` marks a miss. Four columns need a word:

- `lines`: share of replies with a line break, against the measured multi-line share.
- `named`: share of replies naming the person answered, against the measured name share.
- `known`: a judge sees real lines from the person and 3 decoy friends, then says who a message
  sounds most like. The bot's replies and the real replies get the same question; pass when the bot
  is picked no more than 10 points less often than the real person.
- `hitback`: the bot answers insults the builder already labelled, and the same labeller judges both
  the bot's answer and the real one. Pass when the hit-back shares are within 15 points. Only the
  bot's side costs anything, and the label cache is never written back.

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
