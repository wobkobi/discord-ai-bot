// src/types/chat.ts
/** Role of a chat message */
export type ChatRole = "user" | "assistant";

export interface ChatMessage {
  id: string;
  role: ChatRole;
  /** API-safe username (letters, digits, _ and -), kept valid for the API `name` field. */
  name: string;
  /** Human-readable speaker label for the prompt; absent on threads saved before it existed. */
  displayName?: string;
  userId?: string;
  content: string;
  attachmentUrls?: string[];
  replyToId?: string;
}

export interface ConversationContext {
  messages: Map<string, ChatMessage>;
}
