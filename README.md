# Discord ChatGPT Bot

A lightweight Discord bot using Discord.js that runs on any AI model: OpenAI, Claude, Gemini,
Mistral, Grok, DeepSeek, OpenRouter, a local model through Ollama, or any OpenAI-compatible server.
Features thread-aware memory, persona/fine-tuned modes, cooldowns, emoji replacement, LaTeX
rendering, image-and-file inputs, and rotating logs.

---

## 📂 Project Layout

```txt
src/
├─ commands/         Slash commands (ask, setCooldown, stop, …)
├─ controllers/      Event handlers (messages, interactions)
├─ services/         Core logic (prompt builder, LaTeX renderer, persona)
├─ store/            In-memory + encrypted persistence (user & clone memory)
├─ utils/            Helpers (cooldown, file I/O, logging, Discord formatting)
└─ index.ts          Entry point
```

---

## 🚀 Quickstart

1. **Clone & install**

   ```bash
   git clone https://github.com/wobkobi/discord-chatgpt-bot.git
   cd discord-chatgpt-bot
   npm install
   ```

2. **Configure**
   - Copy the environment example and fill in your values:
     - On macOS/Linux:

       ```bash
       cp .env.example .env
       ```

     - On Windows (PowerShell or CMD):

       ```powershell
       copy .env.example .env
       ```

   - Copy the persona template:
     - On macOS/Linux:

       ```bash
       cp src/config/persona.example.json src/config/persona.json
       ```

     - On Windows (PowerShell or CMD):

       ```powershell
       copy src\config\persona.example.json src\config\persona.json
       ```

   - Edit **`.env`** and **`src/config/persona.json`** in any text editor to set your credentials,
     keys, and persona text. `data/persona.json` also works and takes priority.

3. **Run**

   ```bash
   npm run dev
   ```

---

## ⚙️ Usage

- **/ask** – Ask the bot privately (ephemeral reply).
- **/setbot** – (Owner) Change the bot’s username and/or avatar image.
- **/setCooldown** – (Owner/Admin) Adjust rate limits per-guild.
- **/setinterjection** – (Owner/Admin) Configure random interjection frequency.
- **/stop** – (Owner) Gracefully shut down the bot.

Mention the bot (or wait for a random interjection) in any channel to see persona-driven replies,
math rendering (`\[ … \]` → attached images), image/file support, and more.

---

## 🛠️ Configuration

- **AI model**: `AI_MODEL` is `provider:model`, and defaults to `openai:gpt-6-luna`. Set the
  provider's own key in `.env`:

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
  are dropped before the request. Error notices name the provider ("I'm out of Anthropic credit").
  The bot checks at startup that the provider is known and its key is set.

- **Bot mode**: `BOT_MODE` picks exactly one of three modes (case-insensitive; unset means `plain`,
  any other value stops the bot at startup):
  - `finetune` - replies come from `FINE_TUNED_MODEL_NAME`. The system prompt opens with the line
    the model was trained on, "You are a chatbot that replies in the style of {name}.", filled from
    `FINE_TUNE_NAME` (set it to the display name used in training; the bot's own name is used with a
    warning otherwise), followed by short input and formatting notes only. Images are dropped unless
    `FINE_TUNED_SUPPORTS_VISION=true`. If the fine-tuned model no longer exists, the reply falls
    back to `AI_MODEL` in `persona` mode when the persona file has a `baseDescription`, otherwise in
    `plain` mode.
  - `persona` - `AI_MODEL` with the persona file's `baseDescription` (and `caricature`, if set). On
    every reply it also gets about 16 real exchanges by the cloned person from the example bank,
    mostly the ones closest to the current conversation, plus their recent messages as style
    samples. The example bank is required: without it the bot stops at startup. The prompt also gets
    rates measured over the bank's replies (typical length, and how often they use a comma, a
    question, an emoji or a laugh), since the model otherwise writes longer, wordier replies than
    the person does. See [Building a persona](#-building-a-persona).
  - `plain` - `AI_MODEL` with neither.

  Fine-tunes run on OpenAI only, so `FINE_TUNED_MODEL_NAME` is a bare `ft:...` id.

- **Locale**: `BOT_LOCALE` (a tag such as `en-NZ`) tells the model to write that region's spelling
  and to use its currency and time zone, in persona and plain modes. It names the region instead of
  listing local slang, since a word list makes the model drop those words into every reply; in
  persona mode slang still comes only from the examples. The persona builder spells its drafted
  description for the same locale. Unset leaves the model's default, usually American spelling.
- **Memory**: Each exchange is saved per user (encrypted, capped at 4,000 characters) and shown to
  the model as dated notes, kept separate per server, DM and `/ask`. Threads reset after 10
  messages.
- **Emotes and stickers**: In a server, the bot is told the names of that server's custom emotes and
  stickers and can use them. It sends at most one sticker per reply, only from the current server;
  stickers from other servers and Discord's default stickers are never used. Stickers people send
  reach the model as their name plus the image.
- **Logging**: Daily-rotating logs in `logs/`, level set by `LOG_LEVEL`.
- **Persona file**: Loaded from `PERSONA_FILE` if set, then `data/persona.json`, then
  `src/config/persona.json`. Keys:
  - `cloneUserId` (quoted) and `baseDescription`.
  - `name` (optional): the cloned person's display name, used in the examples and style samples.
  - `examplesFile` (optional): the example bank, relative to the persona file. Defaults to
    `persona-examples.json` beside it.
  - `caricature` (optional): free text saying what to exaggerate. The bot keeps the person's real
    voice from the examples and turns these traits up well past life-size. Leave it out for a
    faithful clone.
  - `styleRules` (optional): switches applied to every reply outside code: `lowercase`,
    `stripTrailingPeriod` (one full stop at the end of a line; `...` stays), `stripDashes` (em and
    en dashes become commas), `stripCommas` (digit groups like 1,000 stay) and `straightQuotes`
    (curly quotes become straight). In persona mode `stripCommas` is on by default when under 3% of
    the person's real replies have a comma, and `straightQuotes` when under 10% have a curly quote:
    the model adds both whatever rate the prompt gives. Set either to `false` to turn it off.
  - `insultReactions` (optional, written by the builder): how the person really reacted to insults,
    as shares of `hitBack`, `brushOff`, `hurt`, `concede` and `ignore`, with a separate `kys` set
    when there were at least 8 death wishes to measure. The prompt gives these rates, and the model
    decides what counts as an insult and how to take it. The bot always replies; where the person
    ignored an insult, it lets it slide and carries on.

  Markdown emphasis, escaped quotes and em dashes in the description and caricature are cleaned at
  load with a warning. The Discord formatting guide is built in; set `USE_MARKDOWN_GUIDE=false` to
  leave it out of the prompt.

---

## 🎭 Building a persona

A persona is built from a person's real Discord messages.

1. Export the channels they talk in with
   [DiscordChatExporter](https://github.com/Tyrrrz/DiscordChatExporter):
   - Use the format **JSON** and log in with a bot token, not your own account.
   - Export whole channels, not only their messages, so the builder can see what they replied to.
   - Set **After** to 6-12 months back, and turn **Download assets** off.
2. Build the example bank and a draft persona. `--user` takes a user ID or a name. The draft always
   has a `caricature`; `--notes` is optional and steers it.

   ```powershell
   npx tsx scripts/build-persona.ts --export "fine tuning/exports/alice" --user alice --out "fine tuning/built/alice" --describe --notes "always bragging about her cat"
   ```

   This writes `persona-examples.json` and `persona.draft.json`, and prints five sample exchanges so
   you can check the grouping. The description quotes only phrases the person used on at least 3
   different days and far more than the rest of the group; one-off jokes stay in the example bank.
   Any quote in the draft they said fewer than 3 times is printed and listed in its `comment`.

   The chat model's reflex is a polite assistant: it laughs along, apologises, concedes and tells
   people to get some rest. So the draft states the ones the person rarely shows as rules ("you
   never apologise in an argument"), and says how they take an insult, from every exchange where
   someone insulted or challenged them (a random sample holds only a handful). It says how often
   each catchphrase comes up, since the bot otherwise uses a named habit in nearly every reply. The
   caricature turns up how far their edges go, never how often a topic or phrase appears.

   Exchanges only hold messages the person answered, so the builder also walks every channel for
   insults aimed at them while they were in the chat (a reply to them, an @, or the next line after
   theirs), and notes what they did in the next 5 minutes, saying nothing included. `AI_MODEL` (or
   `openai:gpt-6-luna` when unset) labels each one (hit back, brushed off, hurt, backed down,
   ignored, or not really an insult), and the shares go into the draft as `insultReactions` and into
   the description. The drafting model also gets how often they use a slur (and which) and how often
   they tell people to sleep or take care, so the description states both.

   The description is drafted by `--model`, else `AI_MODEL`, else `openai:gpt-6.1-terra`. The
   exchanges are embedded with `EMBEDDING_MODEL` (default `openai:text-embedding-3-small`, cut to
   `EMBEDDING_DIMENSIONS`, default 512). Claude has no embedding models, so a Claude bot still needs
   an embedding provider, such as `ollama:nomic-embed-text` locally or `google:` or `mistral:`. The
   bank records which model built it and the bot embeds its queries with the same one, so changing
   `EMBEDDING_MODEL` needs a rebuild. Embedding a few thousand exchanges with OpenAI costs a few
   cents.

3. Review and edit `persona.draft.json`, then save it as `persona.json`. Copy both files into the
   bot's `data/` folder and set `BOT_MODE=persona`.

The bot keeps learning while it runs. Every server message the person sends where the bot can see it
becomes a candidate style sample for that server. The bank remembers the last message it read in
each channel; when the bot starts, and again 10 minutes after the person goes quiet (at most an hour
after they start), it reads everything posted since (up to 10,000 messages per channel per run),
adds their new replies to the bank, and saves its place, so the bank stays current without a fresh
export. A channel they talk in that the export didn't cover is followed from then on, if it is in a
server the bank already follows. That needs the bot to have Read Message History in those channels;
a channel it can't read is skipped. Embedding the new replies costs a fraction of a cent.

The bot labels people by Discord username and also tells the model their server nicknames. Discord
has no field for real names, so the bot keeps `data/people.json`, keyed by user ID (IDs survive
renames). It adds people as they post or get mentioned and keeps their `username` and `nickname`
current; fill in `names` with what friends call them, real names included. The bot never changes
`names`, rereads the file when it changes, and can ping someone by any of them:

```json
{ "123456789012345678": { "username": "sam_99", "nickname": "Sammy", "names": ["Sam"] } }
```

Without the privileged Server Members intent the bot can't list everyone at startup, so someone who
hasn't posted or been mentioned since the bot started isn't in the file yet.

In persona mode the bot is also told which of those names the person really writes, counted over
their example bank, with `@username` counting as a use. If the person @'s Sam or calls them Samuel
and never writes Sam, the line reads "you usually @ them, otherwise call them Samuel, never Sam",
and the prompt gives how often they name the person they answer at all. Every name still counts when
someone else says it.

### Auditing a persona

`scripts/audit-persona.ts` checks a persona against the real person before it goes live. For each
person under `fine tuning/built/`, it takes 30 of their real exchanges and 15 where someone insulted
them, removes those from a temporary copy of the bank, and runs each one through the bot's real
reply path. It also plays two scripted six-message threads (one hostile, one neutral). Nothing is
written to a live bot.

```powershell
npx tsx --tsconfig scripts/tsconfig.json scripts/audit-persona.ts --round r1 --only alice,bob
```

It prints a table of bot vs real rates (length, commas, questions, emoji, laughs, capitals, curly
quotes, full stops, slurs, telling people to sleep), how often the bot backs down when insulted,
persona phrases it overuses, assistant tells, names the person never uses, phrases repeated across a
thread, and how often a blind judge model takes the bot's reply for the real one. A `!` marks a
miss. Each person's replies and threads are saved to `fine tuning/audit/<round>/<person>.json`.
`--persona-name` picks the persona file in each folder (`persona.draft.json` by default), or an
absolute path to one file. The bot's replies use `AI_MODEL`; the judge is `--judge` (default
`openai:gpt-6-luna`). A full run on 14 people costs about 20 cents with gpt-6-luna.

---

## 🐳 Docker / TrueNAS

Every push to `main` builds an image and publishes it to `ghcr.io/wobkobi/discord-chatgpt-bot`,
tagged `latest`, the `package.json` version and the commit SHA. The `Build:` line in the boot log
names the commit the running image came from.

```powershell
docker run --env-file .env -v ${PWD}/data:/app/data -v ${PWD}/logs:/app/logs ghcr.io/wobkobi/discord-chatgpt-bot:latest
```

- `/app/data` holds memory, conversations, guild config and `persona.json`; `/app/logs` holds the
  rotated logs. Mount both, or a restart loses them.
- Secrets come from the env file only and are never baked into the image.
- One image runs any number of bots: give each its own `.env`, `data/` and `logs/`.

For TrueNAS, [deploy/truenas.yaml](deploy/truenas.yaml) is a compose file for Apps > Install via
YAML, with the folder setup steps in its header. Restarting the app pulls the newest `latest`.

---

## 📄 Licence

[MIT Licence](LICENSE)
