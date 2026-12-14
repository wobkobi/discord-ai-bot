// src/services/ai/failure.ts
// Flattens an error from any AI provider into status, code, type and message, so one table
// of known failures (see KNOWN_FAILURES in replyService) can classify them all.

/** Fields worth reading off a failed request, flattened from the several error shapes. */
export interface ApiFailure {
  status: number;
  code: string;
  type: string;
  message: string;
}

/** The fields an error body can carry, in whichever provider's layout. */
interface BodyFields {
  code?: string;
  type?: string;
  message?: string;
}

/**
 * Read the error out of a provider's response body: OpenAI-style
 * `{ error: { message, type, code } }`, Anthropic `{ error: { type, message } }`, Gemini
 * `{ error: { code: 429, status: "RESOURCE_EXHAUSTED" } }` or Ollama `{ error: "..." }`.
 * @param body - Raw response body.
 * @returns Whatever fields were found; empty when the body is not JSON.
 */
function parseErrorBody(body: unknown): BodyFields {
  if (typeof body !== "string" || !body.trim()) return {};
  let parsed: unknown;
  try {
    parsed = JSON.parse(body);
  } catch {
    return { message: body.slice(0, 500) };
  }
  const error = (parsed as { error?: unknown } | null)?.error;
  if (typeof error === "string") return { message: error };
  if (typeof error !== "object" || error === null) return {};
  // Gemini's numeric code is only the HTTP status again; its `status` names the cause
  const { code, type, status, message } = error as Record<string, unknown>;
  const str = (v: unknown): string | undefined => (typeof v === "string" && v ? v : undefined);
  return {
    code: str(code) ?? str(status),
    type: str(type),
    message: str(message),
  };
}

/**
 * Socket code from anywhere in the cause chain. Undici puts ECONNREFUSED and friends on the
 * cause of a "fetch failed" TypeError, which the SDK wraps once more.
 * @param err - The error.
 * @returns The first string `code` found within three levels, or "".
 */
function causeCode(err: unknown): string {
  let current: unknown = (err as { cause?: unknown } | null)?.cause;
  for (let depth = 0; depth < 3 && typeof current === "object" && current !== null; depth++) {
    const code = (current as { code?: unknown }).code;
    if (typeof code === "string") return code;
    current = (current as { cause?: unknown }).cause;
  }
  return "";
}

/**
 * Flatten a thrown value into the fields used to classify it. A retry error is unwrapped to
 * its last attempt; shapes are read directly, since `instanceof` fails whenever a second copy
 * of a package is in the tree.
 * @param err - Value thrown by a model call.
 * @returns Status, code, type and message, zeroed or blank where absent.
 */
export function toApiFailure(err: unknown): ApiFailure {
  const last = (err as { lastError?: unknown } | null)?.lastError;
  if (last !== undefined && (err as { name?: unknown }).name === "AI_RetryError") err = last;
  if (typeof err !== "object" || err === null) {
    return { status: 0, code: "", type: "", message: String(err) };
  }
  const { status, statusCode, code, type, message, name, responseBody } = err as Record<
    string,
    unknown
  >;
  const body = parseErrorBody(responseBody);
  const ownCode = typeof code === "string" ? code : "";
  const ownType = typeof type === "string" ? type : "";
  // A failed image download carries the image host's status (a 404 or 403 from a CDN), which
  // must not read as the provider refusing the key or model
  const fromProvider = name !== "AI_DownloadError";
  return {
    status: !fromProvider
      ? 0
      : typeof statusCode === "number"
        ? statusCode
        : typeof status === "number"
          ? status
          : 0,
    // A body field wins over the error's own, since the body names the cause
    // ("insufficient_quota") where the error only restates the status. The SDK's error name
    // (AI_LoadAPIKeyError) stands in for the type when nothing else gives one.
    code: body.code || ownCode || causeCode(err),
    type: body.type || ownType || (typeof name === "string" && name.startsWith("AI_") ? name : ""),
    message: body.message || (typeof message === "string" ? message : ""),
  };
}
