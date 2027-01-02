import { useCallback, useState, useEffect, useRef } from 'react';
import { Map as MapIcon, MessageSquare, RotateCcw, Send, Zap } from 'lucide-react';
import { motion, AnimatePresence } from 'framer-motion';
import { clsx, type ClassValue } from 'clsx';
import { twMerge } from 'tailwind-merge';
import LoreMap from './LoreMap';
import { citedIds, splitAnswer, type Source } from './citations';
import { detail, verb, type GraphLinks } from './graph';
import { recentHistory, type Message } from './history';

// --- Config ---
// Set VITE_API_URL at build time to point the UI at a non-local backend; see
// .env.example. Vite inlines it, so it must be a public value -- never a secret.
// The trailing slash is stripped so `${API_BASE}/api/...` cannot produce a
// double slash.
const API_BASE = (import.meta.env.VITE_API_URL ?? 'http://localhost:8000').replace(/\/+$/, '');

// --- Utils ---
function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

// --- Types ---
interface Persona {
  id: string;
  name: string;
  description: string;
}

// --- Sources ---
const sourceId = (message: number, source: number) => `source-${message}-${source}`;

/** Open the list a source is in, and bring it into view. */
function showSource(id: string) {
  const item = document.getElementById(id);
  const list = item?.closest('details');
  if (list) list.open = true;
  item?.scrollIntoView({ block: 'nearest' });
  item?.focus();
}

function Sources({ message, index, onOpen }: { message: Message; index: number; onOpen: (title: string) => void }) {
  const sources = message.sources ?? [];
  const cited = citedIds(message.content, sources);
  return (
    <details className="mt-2 text-xs max-w-full">
      <summary className="cursor-pointer">
        Sources ({cited.size} cited of {sources.length} retrieved)
      </summary>
      <ol className="mt-2 space-y-2">
        {sources.map(s => (
          <li key={s.id} id={sourceId(index, s.id)} tabIndex={-1} className={cited.has(s.id) ? '' : 'opacity-60'}>
            [{s.id}]{' '}
            <button className="underline" onClick={() => onOpen(s.title)}>{s.title}</button>
            {!cited.has(s.id) && ' (not cited)'}
            {s.url && (
              <>
                {' · '}
                <a className="underline" href={s.url} target="_blank" rel="noreferrer">Wookieepedia, CC BY-SA</a>
              </>
            )}
            <p className="mt-1 opacity-80">{s.passage}</p>
          </li>
        ))}
      </ol>
    </details>
  );
}

// --- Main Component ---
export default function App() {
  const [personas, setPersonas] = useState<Persona[]>([]);
  const [selectedPersona, setSelectedPersona] = useState<string>('VADER');
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState('');
  const [isTyping, setIsTyping] = useState(false);
  const [offline, setOffline] = useState(false);
  const [view, setView] = useState<'chat' | 'map'>('chat');
  const [entry, setEntry] = useState<string | null>(null);

  const openEntry = (id: string) => {
    setEntry(id);
    setView('map');
  };
  const scrollRef = useRef<HTMLDivElement>(null);

  const loadPersonas = useCallback(() => {
    fetch(`${API_BASE}/api/personas`)
      .then(res => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json();
      })
      .then(data => {
        setPersonas(data);
        setOffline(false);
      })
      .catch(err => {
        console.error("Error fetching personas:", err);
        setOffline(true);
      });
  }, []);

  useEffect(loadPersonas, [loadPersonas]);

  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [messages]);

  const handleSend = async () => {
    if (!input.trim() || isTyping) return;

    const question = input;
    const persona = selectedPersona;
    let answering = false;
    const userMsg: Message = { role: 'user', content: question };
    setMessages(prev => [...prev, userMsg]);
    setInput('');
    setIsTyping(true);

    try {
      const response = await fetch(`${API_BASE}/api/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message: question, persona, history: recentHistory(messages), citations: true })
      });

      if (!response.ok) {
        // 429s and validation errors come back as JSON, not an SSE stream.
        let detail = `The Holocron refused (${response.status}).`;
        try {
          const body = await response.json();
          if (typeof body.detail === 'string') detail = body.detail;
          else if (response.status === 422) detail = 'That question is too long for the Holocron.';
        } catch { /* keep the generic message */ }
        setMessages(prev => [...prev, { role: 'assistant', persona, content: `⚠ ${detail}`, failed: true }]);
        return;
      }

      if (!response.body) throw new Error('No body');
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let assistantMsg = '';
      let links: GraphLinks | undefined;
      let sources: Source[] | undefined;
      let understood: string | undefined;
      let failed = false;
      let pending = '';
      let finished = false;

      setMessages(prev => [...prev, { role: 'assistant', persona, content: '' }]);
      answering = true;

      while (!finished) {
        const { value, done } = await reader.read();
        if (done) throw new Error('The stream ended before the answer did');

        // A network chunk can end mid-line or mid-character, so keep the
        // unfinished last line for the next one.
        pending += decoder.decode(value, { stream: true });
        const lines = pending.split('\n');
        pending = lines.pop() ?? '';
        
        for (const line of lines) {
          if (line.startsWith('data: ')) {
            const dataStr = line.slice(6);
            if (dataStr === '[DONE]') {
              finished = true;
              break;
            }
            try {
              const data = JSON.parse(dataStr);
              if (data.graph) links = data.graph;
              if (data.sources) sources = data.sources;
              // The server sends no [DONE] after an error.
              if (data.error) finished = failed = true;
              if (data.understood) understood = data.understood;
              if (data.content || data.error) {
                assistantMsg += data.content ?? `⚠ ${data.error}`;
              }
              if (data.understood || data.graph || data.sources || data.content || data.error) {
                const message: Message = { role: 'assistant', persona, content: assistantMsg, links, sources, understood, failed };
                setMessages(prev => [...prev.slice(0, -1), message]);
              }
            } catch { /* ignore parse errors */ }
          }
        }
      }
    } catch (error) {
      console.error("Chat error:", error);
      if (answering) {
        // Keep what arrived, and say that the rest is missing.
        setMessages(prev => {
          const last = prev[prev.length - 1];
          const content = `${last.content}\n\n⚠ The connection was lost before the answer finished.`.trim();
          return [...prev.slice(0, -1), { ...last, content, failed: true }];
        });
      } else {
        setMessages(prev => [...prev, {
          role: 'assistant',
          persona,
          content: '⚠ Cannot reach the Holocron server. Check that it is running, then send your question again.',
          failed: true,
        }]);
      }
      // Put the question back, unless something new was typed meanwhile.
      setInput(current => current || question);
    } finally {
      setIsTyping(false);
    }
  };

  return (
    <div className="flex h-screen bg-sith-obsidian text-sith-steel relative overflow-hidden font-mono">
      {/* CRT Scanline Overlay */}
      <div className="crt-overlay" />

      {/* Sidebar: Persona Selector */}
      <div className="w-64 border-r border-sith-red bg-sith-obsidian/80 z-10 flex flex-col p-4">
        <div className="flex items-center gap-2 mb-8 text-sith-red glow-text">
          <Zap size={24} />
          <h1 className="text-xl font-bold tracking-widest uppercase">Holocron</h1>
        </div>

        <div className="space-y-4">
          <p className="text-xs uppercase text-sith-red/60 font-bold mb-2">Commune with:</p>
          {offline && (
            <div role="alert" className="text-xs space-y-2">
              <p>⚠ Cannot reach the Holocron server.</p>
              <button onClick={loadPersonas} className="underline hover:text-white">Try again</button>
            </div>
          )}
          {personas.map(p => (
            <button
              key={p.id}
              onClick={() => setSelectedPersona(p.id)}
              className={cn(
                "w-full text-left p-3 angular-box transition-all duration-300 border",
                selectedPersona === p.id 
                  ? "bg-sith-red/20 border-sith-red text-sith-red glow-text" 
                  : "border-transparent text-sith-steel/40 hover:text-sith-steel/80"
              )}
            >
              <div className="text-sm font-bold uppercase">{p.name}</div>
              <div className="text-[10px] leading-tight opacity-60 mt-1 line-clamp-2">{p.description}</div>
            </button>
          ))}
        </div>

        <div className="mt-8 space-y-2">
          {([['chat', 'Chat', MessageSquare], ['map', 'Lore map', MapIcon]] as const).map(([id, label, Icon]) => (
            <button
              key={id}
              onClick={() => setView(id)}
              aria-pressed={view === id}
              className={cn(
                "w-full flex items-center gap-2 p-2 text-sm border",
                view === id ? "border-sith-red text-sith-red" : "border-transparent hover:text-white"
              )}
            >
              <Icon size={16} /> {label}
            </button>
          ))}
          {/* Off while an answer streams in, because it is still being added to. */}
          <button
            onClick={() => { setMessages([]); setView('chat'); }}
            disabled={isTyping || messages.length === 0}
            title="Forget this conversation and start over"
            className="w-full flex items-center gap-2 p-2 text-sm border border-transparent enabled:hover:text-white disabled:opacity-40"
          >
            <RotateCcw size={16} /> New conversation
          </button>
        </div>

        <div className="mt-auto pt-8 border-t border-sith-red/20 text-[10px] text-sith-red/40 italic">
          Power resides in the Dark Side.
        </div>
      </div>

      {view === 'map' && <LoreMap apiBase={API_BASE} selected={entry} onSelect={setEntry} />}

      {/* Main Chat Area. Hidden, not removed, so an answer keeps arriving. */}
      <div className={cn("flex-1 flex flex-col relative", view === 'map' && "hidden")}>
        {/* Background Atmosphere */}
        <div className="absolute inset-0 flex items-center justify-center opacity-5 pointer-events-none">
          <div className="w-[500px] h-[500px] rounded-full bg-sith-red blur-[120px]" />
        </div>

        {/* Chat Messages */}
        <div 
          ref={scrollRef}
          className="flex-1 overflow-y-auto p-8 space-y-6 scrollbar-hide z-10"
        >
          {messages.length === 0 && (
            <div className="h-full flex flex-col items-center justify-center text-center space-y-4">
              <div className="w-24 h-24 holocron-core border-2 border-sith-red rotate-45 flex items-center justify-center">
                <div className="w-16 h-16 border border-sith-red/50 animate-spin-slow" />
              </div>
              <div className="text-sith-red glow-text uppercase tracking-widest text-lg animate-pulse">
                Awaiting your command...
              </div>
            </div>
          )}

          <AnimatePresence initial={false}>
            {messages.map((msg, i) => (
              <motion.div
                key={i}
                initial={{ opacity: 0, x: msg.role === 'user' ? 20 : -20 }}
                animate={{ opacity: 1, x: 0 }}
                className={cn(
                  "flex flex-col max-w-[80%]",
                  msg.role === 'user' ? "ml-auto items-end" : "items-start"
                )}
              >
                <div className={cn(
                  "text-[10px] uppercase mb-1 font-bold",
                  msg.role === 'user' ? "text-sith-steel/60" : "text-sith-red/60"
                )}>
                  {msg.role === 'user' ? 'Acolyte' : msg.persona}
                </div>
                {msg.understood && (
                  <p className="text-xs mb-1 opacity-80">Understood as: {msg.understood}</p>
                )}
                <div className={cn(
                  "p-4 angular-box border text-sm relative whitespace-pre-wrap",
                  msg.role === 'user' 
                    ? "bg-sith-charcoal/50 border-sith-steel/20" 
                    : "bg-sith-red/5 border-sith-red text-sith-red/90 glow-text"
                )}>
                  {splitAnswer(msg.content, msg.sources).map((part, j) =>
                    'text' in part ? part.text : (
                      <button
                        key={j}
                        className="underline"
                        aria-label={`Source ${part.source.id}: ${part.source.title}`}
                        title={part.source.title}
                        onClick={() => showSource(sourceId(i, part.source.id))}
                      >
                        [{part.source.id}]
                      </button>
                    )
                  )}
                </div>
                {!!msg.sources?.length && msg.content && !msg.failed && (
                  <Sources message={msg} index={i} onOpen={openEntry} />
                )}
                {msg.links && (
                  <details className="mt-2 text-xs max-w-full">
                    <summary className="cursor-pointer">
                      From the archive's links ({msg.links.edges.length})
                    </summary>
                    <p className="mt-2 opacity-80">{msg.links.reading}</p>
                    <ul className="mt-2 space-y-1">
                      {msg.links.edges.map(e => (
                        <li key={`${e.source}|${e.kind}|${e.target}`}>
                          <button className="underline" onClick={() => openEntry(e.source)}>{e.source}</button>
                          {' '}{verb(e)}{' '}
                          <button className="underline" onClick={() => openEntry(e.target)}>{e.target}</button>
                          {detail(e) && <span className="opacity-80"> ({detail(e)})</span>}
                        </li>
                      ))}
                    </ul>
                  </details>
                )}
              </motion.div>
            ))}
          </AnimatePresence>
          {isTyping && (
             <div className="text-sith-red/40 animate-pulse text-xs uppercase italic ml-2">
               Channeling the Dark Side...
             </div>
          )}
        </div>

        {/* Input Field */}
        <div className="p-8 z-10">
          <div className="relative group">
            <input
              type="text"
              maxLength={500}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => e.key === 'Enter' && handleSend()}
              placeholder="Submit to the Force..."
              className="w-full bg-sith-obsidian border-b-2 border-sith-red/30 p-4 focus:outline-none focus:border-sith-red text-sith-steel placeholder-sith-steel/20 transition-all duration-500 pr-16"
            />
            <button
              onClick={handleSend}
              disabled={isTyping}
              className="absolute right-4 top-1/2 -translate-y-1/2 text-sith-red/50 hover:text-sith-red transition-colors duration-300"
            >
              <Send size={20} className={isTyping ? "animate-pulse" : ""} />
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
