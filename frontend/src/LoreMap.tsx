import { useEffect, useMemo, useState } from 'react';
import {
  forceCenter, forceCollide, forceLink, forceManyBody, forceSimulation, forceX, forceY,
  type SimulationLinkDatum, type SimulationNodeDatum,
} from 'd3-force';
import { detail, verb, type GraphEdge, type GraphNode } from './graph';

const WIDTH = 1000;
const HEIGHT = 720;
const MARGIN = 90;

const FILTERS = [
  { kind: 'TRAINED', label: 'Training' },
  { kind: 'TOOK_PART_IN', label: 'Events' },
  { kind: 'FROM', label: 'Homeworld' },
  { kind: 'OF_SPECIES', label: 'Species' },
  { kind: 'AFFILIATED_WITH', label: 'Affiliation' },
];

const TYPES = ['character', 'event', 'organization', 'place', 'species', 'concept', 'object'];

// Only training is coloured. Every other link is told apart by the shape it
// leads to, and every node carries its name.
function edgeColor(edge: GraphEdge) {
  if (edge.properties.order === 'Sith') return 'var(--sith-red)';
  if (edge.properties.order === 'Jedi') return 'var(--jedi-blue)';
  return 'var(--steel)';
}

/** One shape per type, centred on 0,0. */
function Shape({ type }: { type: string }) {
  switch (type) {
    case 'character': return <circle r={8} />;
    case 'event': return <path d="M0,-9 L9,0 L0,9 L-9,0 Z" />;
    case 'organization': return <rect x={-7} y={-7} width={14} height={14} />;
    case 'place': return <path d="M0,-8 L8,7 L-8,7 Z" />;
    case 'object': return <path d="M-7,0 L-3.5,-6 L3.5,-6 L7,0 L3.5,6 L-3.5,6 Z" fillOpacity={0} strokeWidth={2} />;
    case 'species': return <circle r={5} fillOpacity={0} strokeWidth={2} />;
    default: return <rect x={-5} y={-5} width={10} height={10} fillOpacity={0} strokeWidth={2} />;
  }
}

type Point = SimulationNodeDatum & { id: string };

/** Fixed positions for the visible nodes. Run to rest at once, not animated. */
function layout(nodes: GraphNode[], edges: GraphEdge[]): Map<string, { x: number; y: number }> {
  const points: Point[] = nodes.map(n => ({ id: n.id }));
  const links: SimulationLinkDatum<Point>[] = edges.map(e => ({ source: e.source, target: e.target }));
  forceSimulation(points)
    .force('link', forceLink<Point, SimulationLinkDatum<Point>>(links).id(p => p.id).distance(95))
    .force('charge', forceManyBody().strength(-520))
    .force('collide', forceCollide(38))
    .force('center', forceCenter(0, 0))
    .force('x', forceX(0).strength(0.05))
    .force('y', forceY(0).strength(0.09))
    .stop()
    .tick(300);
  const xs = points.map(p => p.x ?? 0);
  const ys = points.map(p => p.y ?? 0);
  const [left, right] = [Math.min(...xs), Math.max(...xs)];
  const [top, bottom] = [Math.min(...ys), Math.max(...ys)];
  return new Map(points.map(p => [p.id, {
    x: MARGIN + ((p.x ?? 0) - left) / (right - left || 1) * (WIDTH - 2 * MARGIN),
    y: MARGIN / 4 + ((p.y ?? 0) - top) / (bottom - top || 1) * (HEIGHT - MARGIN),
  }]));
}

interface Props {
  apiBase: string;
  selected: string | null;
  onSelect: (id: string | null) => void;
}

export default function LoreMap({ apiBase, selected, onSelect }: Props) {
  const [graph, setGraph] = useState<{ nodes: GraphNode[]; edges: GraphEdge[] } | null>(null);
  const [failed, setFailed] = useState(false);
  const [kinds, setKinds] = useState<string[]>(['TRAINED', 'TOOK_PART_IN']);
  const [hovered, setHovered] = useState<string | null>(null);

  useEffect(() => {
    fetch(`${apiBase}/api/graph`)
      .then(res => (res.ok ? res.json() : Promise.reject(new Error(String(res.status)))))
      .then(setGraph)
      .catch(() => setFailed(true));
  }, [apiBase]);

  const view = useMemo(() => {
    if (!graph) return null;
    const edges = graph.edges.filter(e => kinds.includes(e.kind));
    const linked = new Set(edges.flatMap(e => [e.source, e.target]));
    const nodes = graph.nodes.filter(n => linked.has(n.id));
    return { nodes, edges, at: layout(nodes, edges) };
  }, [graph, kinds]);

  if (failed) return <p className="p-8 text-sm">The map could not be loaded. Is the API running?</p>;
  if (!graph || !view) return <p className="p-8 text-sm">Opening the archive...</p>;

  const active = hovered ?? selected;
  const touching = view.edges.filter(e => e.source === active || e.target === active);
  const near = new Set(touching.flatMap(e => [e.source, e.target]));
  const focused = active !== null && view.at.has(active);
  const node = graph.nodes.find(n => n.id === selected);
  const nodeEdges = graph.edges.filter(e => e.source === selected || e.target === selected);
  const link = (id: string) => (
    <button onClick={() => onSelect(id)} className="underline decoration-sith-red/60 hover:text-white">
      {id}
    </button>
  );

  return (
    <div className="flex-1 flex min-w-0 min-h-0 h-full z-10">
      <div className="flex-1 flex flex-col min-w-0 min-h-0 p-4">
        <div className="flex flex-wrap items-center gap-x-5 gap-y-2 text-xs">
          {FILTERS.map(f => (
            <label key={f.kind} className="flex items-center gap-2 cursor-pointer">
              <input
                type="checkbox"
                className="accent-sith-red"
                checked={kinds.includes(f.kind)}
                onChange={() => setKinds(k => k.includes(f.kind) ? k.filter(x => x !== f.kind) : [...k, f.kind])}
              />
              {f.label}
            </label>
          ))}
          <select
            aria-label="Go to an entry"
            value={selected ?? ''}
            onChange={e => onSelect(e.target.value || null)}
            className="ml-auto bg-sith-obsidian border border-sith-steel/30 p-1"
          >
            <option value="">Go to an entry...</option>
            {[...graph.nodes].sort((a, b) => a.id.localeCompare(b.id)).map(n => (
              <option key={n.id} value={n.id}>{n.id}</option>
            ))}
          </select>
        </div>

        {view.nodes.length === 0 && <p className="p-8 text-sm">Choose at least one kind of link.</p>}
        <svg
          viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
          className="flex-1 h-0 min-h-0 w-full"
          role="group"
          aria-label="Map of the lore archive"
          onClick={() => onSelect(null)}
        >
          <defs>
            {[['Sith', 'var(--sith-red)'], ['Jedi', 'var(--jedi-blue)']].map(([order, color]) => (
              <marker key={order} id={`arrow-${order}`} viewBox="0 0 8 8" refX={18} refY={4}
                markerWidth={7} markerHeight={7} orient="auto">
                <path d="M0,0 L8,4 L0,8 Z" fill={color} />
              </marker>
            ))}
          </defs>
          {view.edges.map(e => {
            const a = view.at.get(e.source)!;
            const b = view.at.get(e.target)!;
            const lit = touching.includes(e);
            const order = e.properties.order;
            return (
              <line
                key={`${e.source}|${e.kind}|${e.target}`}
                x1={a.x} y1={a.y} x2={b.x} y2={b.y}
                stroke={edgeColor(e)}
                strokeWidth={order ? 2 : 1}
                opacity={focused ? (lit ? 1 : 0.08) : order ? 0.85 : 0.25}
                markerEnd={order && `url(#arrow-${order})`}
              />
            );
          })}
          {view.nodes.map(n => {
            const p = view.at.get(n.id)!;
            const dim = focused && !near.has(n.id) && n.id !== active;
            return (
              <g
                key={n.id}
                transform={`translate(${p.x},${p.y})`}
                opacity={dim ? 0.2 : 1}
                tabIndex={0}
                role="button"
                aria-label={`${n.id}, ${n.type}`}
                className="cursor-pointer lore-node"
                onClick={ev => { ev.stopPropagation(); onSelect(n.id); }}
                onKeyDown={ev => { if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); onSelect(n.id); } }}
                onMouseEnter={() => setHovered(n.id)}
                onMouseLeave={() => setHovered(null)}
              >
                <circle r={20} fill="transparent" stroke="none" />
                <g fill="var(--steel)" stroke={n.id === selected ? '#fff' : 'var(--steel)'}
                  strokeWidth={n.id === selected ? 3 : 0}>
                  <Shape type={n.type} />
                </g>
                <text y={22} textAnchor="middle" fontSize={12} fill="var(--steel)"
                  stroke="var(--obsidian)" strokeWidth={4} paintOrder="stroke">
                  {n.id}
                </text>
              </g>
            );
          })}
        </svg>

        <div className="flex flex-wrap gap-x-5 gap-y-1 text-[11px]">
          {kinds.includes('TRAINED') && ([['Jedi', 'var(--jedi-blue)'], ['Sith', 'var(--sith-red)']] as const).map(([order, color]) => (
            <span key={order} className="flex items-center gap-2">
              <span className="w-5 h-0.5" style={{ background: color }} />
              {order} training, master to apprentice
            </span>
          ))}
          {TYPES.filter(t => view.nodes.some(n => n.type === t)).map(t => (
            <span key={t} className="flex items-center gap-1">
              <svg width={18} height={18} viewBox="-11 -11 22 22" fill="var(--steel)" stroke="var(--steel)" strokeWidth={0}>
                <Shape type={t} />
              </svg>
              {t}
            </span>
          ))}
        </div>
      </div>

      <aside className="w-72 shrink-0 border-l border-sith-red/40 p-5 overflow-y-auto text-sm space-y-4">
        {!node ? (
          <p>Choose a character, event or place to see what the archive holds on it.</p>
        ) : (
          <>
            <div>
              <h2 className="text-lg font-bold text-white">{node.id}</h2>
              <p className="text-xs capitalize">{node.type}</p>
            </div>
            {node.summary && <p className="leading-relaxed">{node.summary}</p>}
            {node.source && (
              <p className="text-xs">
                Text from <a className="underline" href={node.source} target="_blank" rel="noreferrer">Wookieepedia</a>
                {node.license && `, ${node.license}`}
              </p>
            )}
            {nodeEdges.length > 0 && (
              <ul className="space-y-2">
                {nodeEdges.map(e => (
                  <li key={`${e.source}|${e.kind}|${e.target}`}>
                    {e.source === selected ? e.source : link(e.source)} {verb(e)}{' '}
                    {e.target === selected ? e.target : link(e.target)}
                    {detail(e) && <span className="block text-xs opacity-80">{detail(e)}</span>}
                  </li>
                ))}
              </ul>
            )}
            {node.mentions.length > 0 && (
              <div>
                <h3 className="text-xs font-bold mb-1">Also mentions</h3>
                <p className="flex flex-wrap gap-x-3 gap-y-1 text-xs">
                  {node.mentions.map(m => <span key={m}>{link(m)}</span>)}
                </p>
              </div>
            )}
          </>
        )}
      </aside>
    </div>
  );
}
