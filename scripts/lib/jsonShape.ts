// scripts/lib/jsonShape.ts
// Schemas for the JSON answers the scripts ask for. Every object is closed and lists its keys:
// Claude's native JSON mode returns {} for an open one, and its newest models refuse the forced
// tool call that could carry one.

import type { JSONSchema7 } from "ai";

/**
 * An object holding exactly these fields.
 * @param properties - Schema of each field, in the order the model should write them.
 * @param optional - Names of the fields that may be left out.
 * @returns The schema.
 */
export function closedObject(
  properties: Record<string, JSONSchema7>,
  optional: readonly string[] = [],
): JSONSchema7 {
  return {
    type: "object",
    properties,
    required: Object.keys(properties).filter((key) => !optional.includes(key)),
    additionalProperties: false,
  };
}

/**
 * A list where every entry has the same shape.
 * @param items - Schema of one entry.
 * @returns The schema.
 */
export function listOf(items: JSONSchema7): JSONSchema7 {
  return { type: "array", items };
}

/**
 * A string that must be one of a fixed set.
 * @param values - The values allowed.
 * @returns The schema.
 */
export function oneOf(values: readonly string[]): JSONSchema7 {
  return { type: "string", enum: [...values] };
}
