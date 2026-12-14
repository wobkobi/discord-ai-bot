// scripts/smoke-env.ts
// Environment for the smoke test. It must be the first import of smoke-test.ts and must
// itself import nothing: ESM evaluates a module's imports before its body, so an import
// here would run src code (and env.ts's dotenv.config()) before these assignments.
//
// dotenv is pointed at a file that does not exist, so a local .env never reaches the run
// and local results match CI. dotenv reads DOTENV_CONFIG_* from process.env and treats a
// missing file as a silent no-op. Secrets are still deleted because the shell or CI can
// set them directly, which also proves the modules import without them. ENCRYPTION_KEY is
// replaced so the round-trip check never uses a real key, and the log level is raised so
// the expected "not configured" warnings do not bury the results.

process.env.DOTENV_CONFIG_PATH = "smoke-test.no-such-env";
process.env.DOTENV_CONFIG_QUIET = "true";

for (const key of [
  "BOT_TOKEN",
  "OWNER_ID",
  "OPENAI_API_KEY",
  "ANTHROPIC_API_KEY",
  "GOOGLE_GENERATIVE_AI_API_KEY",
  "AI_MODEL",
  "AI_SUPPORTS_VISION",
  "EMBEDDING_MODEL",
  "GIPHY_API_KEY",
  "KLIPY_API_KEY",
  "BOT_MODE",
  "FINE_TUNE_NAME",
]) {
  delete process.env[key];
}
process.env.ENCRYPTION_KEY = "smoke-test-key";
// A fixed persona with no clone user. Without it the local data/persona.json is loaded, and a
// persona or fine-tune check then reads that user's clone memory with the fake key above,
// which cannot decrypt it, so loadData renames the real file to .corrupt-<ts>.
process.env.PERSONA_FILE = "scripts/fixtures/persona.json";
process.env.LOG_LEVEL = "error";

export {};
