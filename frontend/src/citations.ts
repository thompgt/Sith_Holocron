// The passages an answer was written from, and the [n] markers that point at them.

export interface Source {
  id: number;
  /** A note in the vault, so it also names an entry on the lore map. */
  title: string;
  passage: string;
  url: string | null;
}

export type Part = { text: string } | { source: Source };

/**
 * An answer cut at its [n] markers. The server already removes numbers it did
 * not send, and one that slips through is dropped here too.
 */
export function splitAnswer(content: string, sources: Source[] = []): Part[] {
  if (!sources.length) return [{ text: content }];
  const parts: Part[] = [];
  let end = 0;
  for (const marker of content.matchAll(/\[(\d+)\]/g)) {
    const text = content.slice(end, marker.index);
    if (text) parts.push({ text });
    const source = sources.find(s => s.id === Number(marker[1]));
    if (source) parts.push({ source });
    end = marker.index + marker[0].length;
  }
  if (end < content.length) parts.push({ text: content.slice(end) });
  return parts;
}

/** The sources an answer points at, as ids. */
export function citedIds(content: string, sources: Source[] = []): Set<number> {
  return new Set(splitAnswer(content, sources).flatMap(p => ('source' in p ? [p.source.id] : [])));
}
