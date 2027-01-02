// The recent turns sent with a question, so the server can tell who "him" is.

import type { Source } from './citations';
import type { GraphLinks } from './graph';

export interface Message {
  role: 'user' | 'assistant';
  content: string;
  /** Who gave this answer. Kept here because the sidebar choice can change later. */
  persona?: string;
  /** Links looked up in the graph for this answer, when it was used. */
  links?: GraphLinks;
  /** The passages the model was given, numbered as its [n] markers use them. */
  sources?: Source[];
  /** A follow-up with its "him" filled in, when that was needed. */
  understood?: string;
  /** The answer is an error, or was cut short. */
  failed?: boolean;
}

// The server's limits (src/retrieval/conversation.py). It refuses more.
const MAX_MESSAGES = 12;
const MAX_CHARS = 2000;

/** Answered questions, newest last. A failed exchange is left out, both halves. */
export function recentHistory(messages: Message[]) {
  const turns: Pick<Message, 'role' | 'content' | 'persona'>[] = [];
  messages.forEach((answer, i) => {
    const question = messages[i - 1];
    if (answer.role !== 'assistant' || question?.role !== 'user') return;
    if (answer.failed || !answer.content) return;
    turns.push(
      { role: 'user', content: question.content.slice(0, MAX_CHARS) },
      { role: 'assistant', content: answer.content.slice(0, MAX_CHARS), persona: answer.persona },
    );
  });
  return turns.slice(-MAX_MESSAGES);
}
