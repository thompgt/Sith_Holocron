// The graph as the API sends it, and the words used for its links.

export interface GraphEdge {
  source: string;
  target: string;
  kind: string;
  properties: { order?: string; period?: string; note?: string; role?: string };
}

export interface GraphNode {
  id: string;
  type: string;
  summary: string;
  source: string | null;
  license: string | null;
  mentions: string[];
}

export interface GraphLinks {
  reading: string;
  edges: GraphEdge[];
}

const VERBS: Record<string, string> = {
  TRAINED: 'trained',
  AFFILIATED_WITH: 'is affiliated with',
  RELATED_TO: 'is related to',
  TOOK_PART_IN: 'took part in',
  FROM: 'is from',
  OF_SPECIES: 'is of the species',
};

export const verb = (edge: GraphEdge) => VERBS[edge.kind] ?? 'is linked to';

/** What the archive says about a link, e.g. "Sith training, 32–19 BBY". */
export function detail(edge: GraphEdge): string {
  const { order, period, note, role } = edge.properties;
  return [order && `${order} training`, period, role, note].filter(Boolean).join(', ');
}
