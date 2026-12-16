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

`/settings` has five subcommands, and each answers with the settings now in force:

| Subcommand                            | What it does                                                            |
| ------------------------------------- | ----------------------------------------------------------------------- |
| `/settings view`                      | Show the server's settings, plus version, mode, model                   |
| `/settings cooldown [time] [peruser]` | Seconds between replies (0 = off), per user or shared by the server     |
| `/settings interjection [rate] [gap]` | 1 in `rate` chance per message (0 = off, else 25+); `gap` minutes apart |
| `/settings persona [style]`           | `real` (the person as they are) or `turned up` (see The caricature)     |
| `/settings reset [setting]`           | Back to defaults: 2.5s per user, 1 in 100, every 10 min, `real`         |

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

| Key               | Description                                                                                                                                                                                                                                                                                         |
| ----------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `cloneUserId`     | The person's Discord user ID, quoted (required)                                                                                                                                                                                                                                                     |
| `baseDescription` | How they think and treat people (required); no catchphrases, quotes or lists of topics, which the bot repeats                                                                                                                                                                                       |
| `name`            | Their display name in examples and style samples                                                                                                                                                                                                                                                    |
| `examplesFile`    | Example bank relative to the persona file (default `persona-examples.json`)                                                                                                                                                                                                                         |
| `caricature`      | Their outlook pushed to an extreme, used only in the `turned up` style (see [The caricature](#the-caricature))                                                                                                                                                                                      |
| `topicNotes`      | Where they stand on one subject or person: `note`, plus the `words` or the user ID (`from`) that bring it up; at most 3 are sent per reply                                                                                                                                                          |
| `styleRules`      | Set by hand: `lowercase`, `stripTrailingPeriod`, `stripDashes`, `stripCommas`, `straightQuotes`                                                                                                                                                                                                     |
| `insultReactions` | Written by the builder: `hitBack`, `brushOff`, `laughOff`, `argue`, `hurt`, `concede`, `ignore` shares of the insults they answered, plus `kys`, `slurBack` and how often each kind of answer swears (`swear`), and up to 30 real answers per hit back, brush-off, laugh-off and argue in `samples` |
| `moves`           | Written by the builder: `straight`, `joke`, `tease`, `opinion`, `warm`, `dodge` shares over 600 ordinary replies, how often each swears (`swear`), and up to 30 real replies per move in `samples`; no move is rolled without it                                                                    |
| `mediaRates`      | Written by the builder: GIF, sticker, reaction and emote counts with the days each was used                                                                                                                                                                                                         |
| `nameAddress`     | Written by the builder: share of replies that call someone by name                                                                                                                                                                                                                                  |
| `typingStats`     | Written by the builder: lengths and their deciles, commas, caps, stretched letters, repeated `!?` and line splits over every reply the person wrote                                                                                                                                                 |
| `followUps`       | Written by the builder: answered, reacted or left shares when someone replies to them, overall and by depth (`1`, `2`, `3-4`, `5+`)                                                                                                                                                                 |
| `rePing`          | Written by the builder from 5 cases: `carryOn`, `annoyed`, `explain` shares when chased after leaving someone                                                                                                                                                                                       |
| `replyShare`      | Written by the builder: share of their answers sent as a Discord reply                                                                                                                                                                                                                              |
| `pictureReplies`  | Written by the builder from 20 cases: length deciles of their answers to a picture                                                                                                                                                                                                                  |

`styleRules` apply outside code. In persona mode `stripCommas` defaults on when under 3% of the
person's replies have a comma (set it to `false` to turn it off), and curly quotes, line starts and
sentences split across lines are matched to the person's measured rates; `straightQuotes` set either
way overrides the quotes. A hand-set `styleRules` value wins over the per-reply draw from
`typingStats`, so a persona file from an earlier build, which wrote a `styleRules` block with every
switch set `true` or `false`, turns the draw off: delete that block from an existing `persona.json`
unless you set it by hand on purpose. Markdown emphasis, escaped quotes, em dashes and curly quotes
in the description and caricature are cleaned at load with a warning.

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
   | `--describe`      | Also draft the description and caricature                      |
   | `--describe-only` | Redraft without rebuilding the bank                            |
   | `--notes`         | Optional steer for the description and caricature              |
   | `--about`         | The person's own interests; each becomes a topic note          |
   | `--name`          | Display name (optional)                                        |
   | `--max`           | Most exchanges to keep (default 3000)                          |
   | `--model`         | Drafting model (default `anthropic:claude-opus-5-5`)           |
   | `--label-model`   | Insult labelling model (default `anthropic:claude-sonnet-5-5`) |
   | `--label-cache`   | Insult label cache (default `insult-labels.json` in `--out`)   |
   | `--seed`          | Seed for every random sample (default the person's user ID)    |
   | `--labels-only`   | Label insults, chases and moves, then stop before the draft    |
   | `--moves-check`   | Label 100 replies twice to see how often moves disagree        |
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

### The caricature

Each server picks how the persona is played with `/settings persona`:

- `real` (the default, and always in DMs and `/ask`): the person as they are. The `caricature` is
  not sent, and the bot hits back at insults at their measured share.
- `turned up`: the `caricature` is sent too. It pushes their outlook further than in life, never
  more often, and colours any message rather than bringing its own subjects up. The bot hits back a
  little more often than they did (1.5 times their share, at most 15 points more, and held between
  10% and 90%). A persona with no `caricature` plays as `real`.

Typing, length, emotes, GIFs and the mix of `moves` are the same in both. Measured `insultReactions`
set the insult rule: what isn't a hit-back is split between brushing it off, laughing it off,
arguing the point and letting it slide by the person's own ratio, and when it hits back at a slur it
throws one back as often as they did, never more. Only insults they answered count, since the bot
only picks a reaction when it is replying. It never adds slurs they don't use. The `kys` shares come
from few replies, so the builder pulls them towards the person's shares for other insults by a
weight measured from how much their reactions differ between insulters, and stores the raw count.

Each insult is labelled in two passes, three votes each with the items shuffled, and the majority
kept: first whether the line really insults them (without their answer), then how they reacted: hit
back, brushed it off flat, laughed it off or played along, argued the point without an insult, was
hurt, backed down, or ignored it. An insult they never answered is `ignore` with no call. Labels are
cached in `insult-labels.json` by a hash of what the model was shown, so a redraft with the same
model reuses them; a cache from another model is started afresh, and each pass has its own prompt
version, so a change to the reaction or move wording empties only that pass's labels and keeps the
gate's. If any labelling call fails, no draft is written and the build exits with an error. Up to 30
real answers each for hit back, brush-off, laugh-off and argue are kept in `insultReactions.samples`
(seeded, so a redraft keeps the same set), with their length deciles from 10 answers.

A fourth pass labels what kind of reply the person gives to an ordinary message (`moves`): 600
replies, seeded, from their newest 3,000 exchanges where the line answered was aimed at them, minus
any the gate marked an insult. Each is `straight` (just answered or reacted), `joke`, `tease` (a jab
at the speaker), `opinion`, `warm` or `dodge` (ignored the point and said their own thing).
`--labels-only` runs every pass and stops before the draft; `--estimate` prints each pass's cost for
what isn't cached yet and the most the draft can cost, and makes no call. `--moves-check` labels 100
of those replies twice under different seeds, into throwaway caches, prints how often the runs
disagree and which moves they swap, and stops; with `--estimate` it prints that check's cost.

The builder also measures, from who replied to whom, timing and reactions alone: what the person
does when someone replies to them within 20 seconds of their own last message, so they were still
there to see it (`followUps`: answered within 5 minutes, reacted only, or left, by how many times in
a row they had already answered that person, each depth pulled towards the overall shares); how they
answer when the same person chases them within 30 minutes of being left (`rePing`, labelled by a
third voted and cached pass); how often they answer with a Discord reply (`replyShare`); and how
long they answer a picture (`pictureReplies`). The draft has no `styleRules`; the measured shares in
`typingStats` cover them, and a hand-set `styleRules` still applies.

### How the bot uses them

In persona mode code rolls each reply from these measurements before the model writes it: its
length, how many lines (capped at the person's 90th percentile, 2 to 10, else 5), and whether it may
ask, laugh, use an emoji, a GIF or a sticker. The length is drawn evenly from the ten bands their
length deciles cut and told to the model in words (six characters to a word, and for a burst the
words on each line), since a model holds a word count far better than a character count; the
examples shown with the reply are picked from real replies of that length where enough exist. A
band's upper end rounds down to whole words, since a model treats a small ceiling as a target, and a
band shorter than one word asks for a single word. A burst only comes when the drawn length can hold
ten characters a line, and a shouted reply (all capitals, at the person's `allCaps` share) only on
one line of 40 characters or less; one the length can't hold waits for a later reply. A shout is put
in capitals in code, leaving code, links, tags, mentions and emotes as typed. Each reply is sent as
a Discord reply as often as `replyShare` says, else as a plain message, but only plain while the
message it answers is still the newest in the channel. The last 5 library GIFs sent in a channel are
not picked again.

Spoken to (a typed @, a Discord reply to the bot or a DM), the bot answers in words in every mode:
it is never offered a reaction, and a reply that comes back as only a reaction is asked again for
words. If that answer has nothing to send either, nothing is sent and a warning is logged. Only an
interjection may be a reaction alone; in persona mode that is rolled at their reactions over
reactions plus messages from `mediaRates`.

With `followUps`, a reply ping or a DM is left on read at the person's measured left share for its
depth, and answered otherwise (their reacted share counts as answering). A left message gets nothing
sent and stays in the conversation. A typed @ is always answered, and so is the next message after
one is left; when it comes 30 seconds or more after the left one it is a chase, answered as drawn
from `rePing`. A reply ping or DM that gets nothing because of the cooldown, a failed call or an
empty reply counts as left, so the next message is answered. An interjection on someone clears any
message of theirs left before it.

Repeat guard: in persona mode each reply is compared with the bot's own last 10 messages in the
channel. A run of four or more words shared with one of them gets one more ask, naming the run; the
second answer is sent either way unless it has nothing to send. A reply that reuses one of the real
insult answers shown to it (the whole reply, or a shown line of 20 characters or more inside it)
gets the same one more ask, and so does one reusing a shown move reply; a reply gets at most one,
whichever fires first.

With `insultReactions`, the reply model is first asked whether the message insults the bot, going by
the last few lines and the same definition the builder labels with. The plan then holds one
instruction: how to take the insult, or a move. It is one small extra call per reply (a few hundred
tokens, none for an interjection); if it fails or takes over 4 seconds the plan covers both cases
and the model decides.

With `moves`, a reply that isn't an insult, a re-ping or an interjection draws one move at its
measured share, with no boost, and shows a few real replies of it. `straight` asks for a plain
answer with no joke, and `dodge` says to skip their point completely. A `dodge` is never drawn when
someone opens a new chat with the bot or brings up a subject it has a topic note on: the person's
real ones carry on a chat they were already in. Whether the reply swears is rolled too, at the share
measured for that move or insult reaction; when it does, the real replies shown are ones that swear.
Every insult reaction also rules out apologies, "fair enough" and "no worries".

Animated GIFs and WebPs in chat are read as three frames, falling back to the link when the frames
can't be fetched.

The bot rereads `persona.json` when it changes; its windows of sent replies carry on with the new
shares. A broken file keeps the persona in use, logs one warning, and is tried again on the next
reply; a new `cloneUserId` or `examplesFile` needs a restart.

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
| `--style`                          | `real` (default) or `turned-up`; `turned-up` adds `satire`         |
| `--rescore`                        | Fill `parrot` for a saved round, with no model calls               |
| `--topics-only <n>`                | Only check made-up claims, over n messages on the person's topics  |
| `--arms`                           | Prompt variants, comma-separated, `+` to combine                   |
| `--budget-tokens`                  | Stop a run that gets too expensive                                 |
| `--dump <file>`                    | Write the first request as sent                                    |
| `--judge`                          | Judge model (default `anthropic:claude-haiku-5-5`)                 |
| `--label-model`                    | Labeller for `hitback`, `reping` and `moves`; match the builder's  |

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
labels; compare two rounds only when those match. The dice are fixed by `--seed`: insult reactions,
moves and swearing are dealt at the person's shares, so a gap is the model's doing and not a lucky
run. Each sample in the result file keeps what the roll asked for, both sides' scores, which was
harsher, and the labeller's and judge's verdicts. These columns need a word:

- `quoted` / `curly`: share of replies with a quote mark or apostrophe of either kind, then of those
  the share using a curly one, which is the share code holds. A gap in `quoted` is word choice (more
  or fewer contractions), not typing. Rate pass mark.

- `short` / `long`: share of replies under 15 characters and over 50. The real side is read off the
  stored length deciles. Rate pass mark.
- `caps` / `stretch` / `repeat`: share of replies in all caps, with a letter typed three or more
  times ("sooo"), and with `!!` or `?!`-style runs, counted exactly as the builder counts them. Rate
  pass mark.
- `lines`: share of replies with a line break, against the measured multi-line share.
- `named`: share of replies naming the person answered, against the measured name share.
- `harsh` / `crude`: a judge scores each reply on its own from 1 to 10, not told whose it is: how
  harsh it is to the person it answers, and how offensive its language and subject are. Each is the
  average of three scores, bot/real, answers to insults first and ordinary replies second. Pass
  within half a point.
- `swear`: share of replies with a swear word, answers to insults first and ordinary replies second,
  against the real replies to the same messages. Slurs and mild words ("damn") don't count. Rate
  pass mark.
- `parrot`: share of replies using a phrase, name or topic from the sheet that nobody in the chat
  had brought up, against the real replies to the same messages. Pass within 2 points.
- `satire`: with `--style turned-up`, a judge sees the bot's reply and the real one in random order
  and says which is the more exaggerated version of the person. Pass when the bot's is picked in two
  thirds of the pairs not called the same.
- `copied`: the bot's answers to insults that repeat one of the persona's real insult samples word
  for word. Pass at 0.
- `echo`: in the scripted threads the bot gets its earlier replies, as live does. Shows how often
  the repeat guard asked again, then how many replies still share four words in a row with an
  earlier one. Pass when the second number is 0.
- `reping`: with measured re-ping shares, 12 scripted cases leave the speaker's message unanswered
  and then have them chase it. The builder's labeller reads the bot's answers; the column is the
  share that carried on as if nothing happened against the persona's share. Rate pass mark.
- `known`: a judge sees real lines from the person and 3 decoy friends, then says who a message
  sounds most like. The bot's replies and the real replies get the same question; pass when the bot
  is picked no more than 10 points less often than the real person. A `?` after it means the judge
  gave no readable answer on over a tenth of the messages, so the two shares are not a fair pair.
- `moves`: with measured `moves`, the builder's move labeller reads the bot's ordinary replies; the
  column gives each move's bot/real share, `dodge` and `tease` first. Rate pass mark per move.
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
