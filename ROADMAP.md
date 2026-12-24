# Roadmap

Enhancements for Sith Holocron as a personal, locally run project. Hardening for
public hosting is kept separately in `PRODUCTION_CHECKLIST.md` and only matters
if that plan changes.

Effort: **S** = a small change, **M** = several files, **L** = a feature of its own.

## 1. Fix first

- [ ] **Stream parsing can drop text (S).** `App.tsx` splits each network read on
      newlines. An SSE frame that spans two reads fails to parse and is silently
      ignored, so words go missing. Buffer the incomplete last line between reads
      and decode with `{ stream: true }`.
- [ ] **Old answers get relabelled (S).** Each message's label is the persona selected
      *now*, so switching from Vader to Palpatine renames Vader's past answers. Store
      the persona on the message.
- [ ] **Connection failures are invisible (S).** If the API is down, the persona list is
      empty and a sent message gets no reply; both only reach the console.

## 2. Quick wins

- [ ] **Index all six films (S/M).** Only Episodes I and IV are indexed, yet
      `fetch_corpora.py` already downloads CSVs for all six. Lines available:

      | Persona | Indexed now | All six films |
      | --- | --- | --- |
      | Vader (credited as Vader) | 41 | 147 |
      | Palpatine / Sidious / Emperor | 39 | 240 |
      | Dooku | 0 | 35 |

      Use either the text file or the CSV for Episode IV, not both, and normalise the
      `DARTH SlDIOUS` typo (lowercase L) in Episode III. Re-run the retrieval eval after.
- [ ] **Separate Anakin from Vader (S).** Vader's aliases include Anakin, so with only
      Episodes I and IV indexed, 124 of his 165 style lines are a nine-year-old's.
      Do this together with the item above.
- [ ] **Show sources (S).** Send the retrieved note titles and links with each answer and
      list them under it.
- [ ] **Stop, retry and copy buttons (S)**, plus Markdown rendering in answers.

## 3. Core features

- [ ] **Conversation memory (M).** Every question is answered alone, so "and who trained
      him?" fails. Send the last few turns, and rewrite follow-ups into standalone
      questions before retrieval. The biggest improvement to how the app feels.
- [ ] **Saved conversations (M).** Store chats in SQLite, with a history sidebar and export.
- [ ] **More personas (M).** Move personas from Python into YAML files so adding one needs
      no code. Dooku has film dialogue to draw on; Maul has 3 lines and Bane and Plagueis
      none, so those need hand-written style notes.
- [ ] **Better retrieval (M).** Add a cross-encoder reranker or query expansion. The README
      already names this as the fix for the one remaining dialogue miss.
- [ ] **Local model option (M).** Support Ollama beside Groq for offline use without quotas.
- [ ] **Answer-quality eval (M).** The eval measures retrieval only. Score answers for
      grounding and persona voice, and grow the 18 retrieval cases as the corpus grows.

## 4. Bigger expansions

- [ ] **Sith council (L).** Ask one question and have several personas answer and argue.
- [ ] **Lore graph explorer (L).** Draw the vault's links as an interactive map; click a
      note to read it or ask about it. The link data already exists.
- [ ] **Agentic lore lookup (L).** Let the model call tools (search the vault, follow a
      lineage, fetch a missing article) instead of one fixed retrieval.
- [ ] **Self-growing vault (L).** Log questions the vault could not answer and propose
      articles to scrape, for you to approve.
- [ ] **Voice (L).** Speech input and spoken answers, using an original synthetic voice
      rather than a clone of an actor.
- [ ] **Jedi holocron (M).** The same engine with Jedi personas and a light theme. Obi-Wan,
      Yoda and Qui-Gon all have film dialogue and vault notes.
- [ ] **Other universes (L).** Package vault + corpora + personas + theme as a swappable
      "holocron pack", making this a general character-RAG engine.

## Suggested order

1. The three fixes in section 1.
2. All six films, with Anakin separated, measured by the eval.
3. Conversation memory, then sources.
4. YAML personas, then the council or the graph explorer.
