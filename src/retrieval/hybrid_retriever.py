import threading
import time
from collections import Counter
from typing import TYPE_CHECKING, Optional

from langchain_core.documents import Document

from src.observability import metrics
from src.retrieval.vector_store import VectorStoreManager

if TYPE_CHECKING:
    from src.graph import Neo4jGraph
    from src.llm.persona_manager import PersonaManager
    from src.retrieval.keyword_index import KeywordIndex
    from src.vault import Vault

#: Reciprocal rank fusion constant. 60 is the value from the original RRF paper
#: and the usual default: large enough that the top few ranks are close together
#: (so a rank-1 hit in one retriever cannot outvote agreement across both), small
#: enough that rank 1 still clearly beats rank 20.
RRF_K = 60


def document_identity(document: Document):
    """What counts as "the same document" across two retrievers.

    Content plus the metadata that distinguishes otherwise-identical text, not
    object identity: the same chunk arrives as two distinct Document instances
    from the dense and lexical sides, and comparing objects would rank it twice
    instead of rewarding the agreement.
    """
    return (
        document.page_content,
        document.metadata.get("character"),
        document.metadata.get("title"),
    )


#: The typed vault edges graph expansion follows. Lineage only: affiliation
#: edges point at hubs (Sith, Galactic Empire) that link to half the vault, so
#: following them widens the search without aiming it.
GRAPH_RELATIONS = ("masters", "apprentices")


def reciprocal_rank_fusion(
    ranked_lists: list[list[Document]], key, weights: list[float] | None = None
) -> list[Document]:
    """Merge ranked lists by summing 1/(RRF_K + rank) across them.

    Rank-based rather than score-based on purpose: a cosine similarity and a
    BM25 score are not on the same scale, have no shared upper bound, and shift
    with corpus size, so any fixed weighting of the two raw numbers is
    arbitrary. Ranks are comparable by construction.

    The practical effect is that a document both retrievers rank modestly can
    outrank one that only a single retriever loves -- which is the entire reason
    to run two retrievers.

    ``weights`` scales each list's contribution, one weight per list; omitted,
    every list counts the same.
    """
    if weights is None:
        weights = [1.0] * len(ranked_lists)
    scores: dict = {}
    documents: dict = {}
    for ranked, weight in zip(ranked_lists, weights, strict=True):
        for rank, document in enumerate(ranked, start=1):
            identity = key(document)
            documents.setdefault(identity, document)
            scores[identity] = scores.get(identity, 0.0) + weight / (RRF_K + rank)

    # Insertion order breaks ties, so the dense retriever's ordering wins when
    # fusion is genuinely indifferent -- deterministic, and the safer default
    # given the lexical side has no notion of semantic similarity at all.
    return [
        documents[identity]
        for identity in sorted(scores, key=lambda i: -scores[i])
    ]


class HybridRetriever:
    def __init__(
        self,
        vector_store_manager: VectorStoreManager,
        persona_manager: Optional["PersonaManager"] = None,
        keyword_index: "KeywordIndex | None" = None,
        use_keyword: bool = True,
        vault: "Vault | None" = None,
        graph_depth: int = 2,
        graph_weight: float = 1.0,
        graph: "Vault | Neo4jGraph | None" = None,
    ):
        self.vs_manager = vector_store_manager
        # Graph expansion runs only when a vault is supplied: the index alone
        # has no edges. graph_depth=0 turns it off with the vault still loaded,
        # which is how the eval measures the difference.
        self.vault = vault
        # Where links are followed: the vault itself, or its copy in Neo4j. The
        # vault still matches the names in a question either way.
        self.graph = graph if graph is not None else vault
        self.graph_depth = graph_depth
        self.graph_weight = graph_weight
        # Lexical retrieval is opt-out rather than opt-in so the eval, the API
        # and the CLI all get the same retriever without each remembering to
        # enable it. use_keyword=False exists to measure the difference.
        self.use_keyword = use_keyword
        self._keyword_index = keyword_index
        self._keyword_lock = threading.Lock()
        # Used only to resolve a persona key to the speaker names it answers to
        # in the corpora. Constructed here when not supplied so a bare
        # HybridRetriever(vs) still filters correctly.
        if persona_manager is None:
            from src.llm.persona_manager import PersonaManager

            persona_manager = PersonaManager()
        self.pm = persona_manager

    @property
    def keyword_index(self):
        """The lexical index, built from the loaded FAISS index on first use.

        Lazy because constructing it walks every document in the index, and the
        API builds its retriever during startup where that cost is paid before
        the first request rather than during it. Returns None when there is
        nothing loaded to build from -- the dense path still works, so a missing
        lexical index degrades retrieval rather than breaking it.
        """
        # Locked so that two first requests in different threads build it once.
        with self._keyword_lock:
            if self._keyword_index is None and self.use_keyword:
                from src.retrieval.keyword_index import KeywordIndex

                documents = self.vs_manager.all_documents()
                if not documents:
                    return None
                self._keyword_index = KeywordIndex(documents)
            return self._keyword_index

    def expansion_titles(self, query: str, ranked: list[Document]) -> list[str]:
        """Notes graph expansion searches, for a query and its fused ranking.

        Seeds are the notes the query names (by title or alias) plus the note
        of the top lore hit, which covers a question that describes an entity
        without naming it. From those, lineage edges are followed out to
        graph_depth. Empty when expansion is off or there is nothing to expand.
        """
        if self.vault is None or self.graph_depth < 1:
            return []
        seeds = self.vault.mentioned_in(query)
        top_lore = next(
            (
                doc.metadata.get("title")
                for doc in ranked
                if doc.metadata.get("type", "lore") != "dialogue"
                and doc.metadata.get("title")
            ),
            None,
        )
        if top_lore and top_lore not in seeds:
            seeds.append(top_lore)
        return self.graph.related(seeds, GRAPH_RELATIONS, depth=self.graph_depth)

    def _graph_search(
        self, query: str, ranked: list[Document], k: int, keyword_index
    ) -> list[Document]:
        """Dense + lexical search over only the lore notes expansion reaches."""
        titles = set(self.expansion_titles(query, ranked))
        if not titles:
            return []

        def in_expansion(metadata) -> bool:
            return (
                metadata.get("type", "lore") != "dialogue"
                and metadata.get("title") in titles
            )

        dense = self.vs_manager.search(query, k=k * 3, filter=in_expansion)
        if keyword_index is None:
            return dense
        lexical = keyword_index.search(query, k=k * 3, predicate=in_expansion)
        return reciprocal_rank_fusion([dense, lexical], key=document_identity)

    def retrieve(
        self,
        query: str,
        character: str | None = None,
        k: int = 4,
        lore_weight: float = 0.5
    ) -> list[Document]:
        """
        Retrieves documents and attempts to balance Lore vs. Dialogue.
        If a character is provided, it filters dialogue for that character.
        """
        persona_label = metrics.normalize_persona(character)
        started = time.perf_counter()
        allowed_speakers = self.pm.aliases(character)

        keyword_index = self.keyword_index
        origins: dict = {}

        def fuse(dense: list[Document], lexical: list[Document]) -> list[Document]:
            """Fuse one dense ranking with its lexical counterpart.

            Records where each document came from as a side effect, so the
            attribution metric can be computed from the returned set later.
            """
            for label, ranked in (("dense", dense), ("lexical", lexical)):
                for document in ranked:
                    origins.setdefault(document_identity(document), set()).add(label)
            return reciprocal_rank_fusion([dense, lexical], key=document_identity)

        try:
            # 1. Fetch more than k to allow for filtering and re-ranking.
            raw_results = self.vs_manager.search(query, k=k*3)
            if keyword_index is not None:
                # The dense side is weak on the exact proper nouns a lore corpus
                # is made of -- the eval measured a paraphrase of an indexed
                # passage missing entirely while a "Darth Bane" query hit at
                # rank 1. Both lists are over-fetched to k*3 so fusion has room
                # to reorder before the balance step trims.
                raw_results = fuse(raw_results, keyword_index.search(query, k=k * 3))

            lore_docs = []
            dialogue_docs = []

            # 1b. When a persona filter is active, retrieve that persona's lines
            # in a search of their own rather than filtering them out of a
            # general top-k.
            #
            # Filter-after-fetch cannot work here and the eval proved it: Vader
            # speaks 41 of 1,908 chunks, so a k*3=12 candidate pool for "Vader
            # threatening an officer who doubts the Force" came back as TARKIN,
            # LEIA, BEN and one Vader line, and "I find your lack of faith
            # disturbing" -- the most quoted line in the corpus -- was
            # unreachable. Scored against Vader's own lines it ranks 2nd.
            #
            # Membership, not equality: the corpora credit Palpatine as DARTH
            # SIDIOUS / EMPEROR, never as the persona key.
            if allowed_speakers is not None:
                def speaks_for_persona(metadata) -> bool:
                    return (metadata.get("character") or "").upper().strip() in allowed_speakers

                scoped = self.vs_manager.search(query, k=k * 3, filter=speaks_for_persona)
                if keyword_index is not None:
                    scoped = fuse(
                        scoped,
                        keyword_index.search(query, k=k * 3, predicate=speaks_for_persona),
                    )
                dialogue_docs.extend(scoped)

            metrics.RETRIEVAL_CANDIDATES.labels(persona=persona_label).inc(
                len(raw_results) + len(dialogue_docs)
            )

            for doc in raw_results:
                doc_type = doc.metadata.get("type", "lore")

                if doc_type == "dialogue":
                    # Dialogue from the general pool is only used when no
                    # persona filter is active; otherwise the scoped search
                    # above already supplied it, better ranked.
                    if allowed_speakers is None:
                        dialogue_docs.append(doc)
                else:
                    lore_docs.append(doc)

            # 1c. Graph expansion. "Who trained Maul's master?" names Maul, so
            # every retriever ranks Maul's note first, while the answer sits in
            # a note one or two lineage edges away that shares few words with
            # the question. Search the notes along those edges in a scoped
            # search of their own and fuse that ranking into the lore ranking,
            # so a neighbour's chunk comes in only where it fits the question.
            #
            # Fused with the lore list alone, after the split. Fusing it into
            # raw_results instead compared ranks in a lore-only list with ranks
            # in a list that is half dialogue, and the eval's control cases
            # ("Tell me about Darth Maul") lost the named note to its neighbours.
            #
            # The top direct lore hit is pinned first and only the places after
            # it are re-ranked. A neighbour chunk the main search also found is
            # in both rankings and gets both scores; that agreement is real
            # signal on a multi-hop question ("trained by Darth Plagueis" is on
            # the lineage path *and* close to the question), but unpinned it
            # let Sidious's chunks outrank Maul's own note on "Tell me about
            # Darth Maul". The eval's control cases measure exactly that.
            graph_ranked = self._graph_search(query, lore_docs, k, keyword_index)
            if graph_ranked and lore_docs:
                for document in graph_ranked:
                    origins.setdefault(document_identity(document), set()).add("graph")
                pinned = document_identity(lore_docs[0])
                lore_docs = [lore_docs[0]] + reciprocal_rank_fusion(
                    [
                        lore_docs[1:],
                        [d for d in graph_ranked if document_identity(d) != pinned],
                    ],
                    key=document_identity,
                    weights=[1.0, self.graph_weight],
                )
            elif graph_ranked:
                for document in graph_ranked:
                    origins.setdefault(document_identity(document), set()).add("graph")
                lore_docs = graph_ranked

            # 2. Balance the results
            # We want a mix. Let's try to get k/2 from each if possible.
            target_lore = int(k * lore_weight)
            target_dialogue = k - target_lore

            final_docs = lore_docs[:target_lore] + dialogue_docs[:target_dialogue]

            # If we don't have enough of one, fill from whatever is left over.
            # Written as two sequential ifs rather than if/elif. Today the elif
            # was equivalent -- the two targets sum to exactly k, so a shortfall
            # implies the pool that fell short has no surplus, and at most one
            # branch can ever contribute. That equivalence is a property of the
            # target arithmetic, not of the backfill, and it silently stops
            # holding the moment the targets are computed any other way.
            if len(final_docs) < k:
                remaining = k - len(final_docs)
                if remaining > 0 and len(lore_docs) > target_lore:
                    extra = lore_docs[target_lore:target_lore + remaining]
                    final_docs.extend(extra)
                    remaining -= len(extra)
                if remaining > 0 and len(dialogue_docs) > target_dialogue:
                    final_docs.extend(dialogue_docs[target_dialogue:target_dialogue + remaining])

            result = final_docs[:k]
        except Exception as e:
            metrics.RETRIEVAL_ERRORS.labels(
                persona=persona_label, error_type=type(e).__name__
            ).inc()
            metrics.RETRIEVAL_DURATION.labels(persona=persona_label).observe(
                time.perf_counter() - started
            )
            raise

        metrics.RETRIEVAL_DURATION.labels(persona=persona_label).observe(
            time.perf_counter() - started
        )
        metrics.RETRIEVAL_RETURNED_DOCUMENTS.labels(persona=persona_label).observe(
            len(result)
        )

        # Attribute each *returned* document to the retriever(s) that surfaced
        # it. Counted from the returned set rather than the candidate pools for
        # the same reason as the type split below: this is what the LLM saw.
        # Empty when fusion did not run, so the series simply stops rather than
        # reporting everything as dense-only and looking like a working system.
        if origins:
            def attribute(doc: Document) -> str:
                found = origins.get(document_identity(doc), set())
                # "graph" only when the graph search alone reached it: a chunk
                # the main search also returned would have been there anyway.
                main = found - {"graph"}
                if not main:
                    return "graph" if found else "dense"
                return "both" if len(main) > 1 else next(iter(main))

            attribution = Counter(attribute(doc) for doc in result)
            for retriever, count in attribution.items():
                metrics.RETRIEVAL_SOURCE.labels(
                    persona=persona_label, retriever=retriever
                ).inc(count)

        # Counted from the *returned* set rather than the pre-rebalance pools, so
        # the lore:dialogue ratio on this counter is what the LLM actually saw --
        # that is the observable proof that the lore_weight rebalance (and the
        # backfill when one pool is short) is doing what it claims.
        lore_returned = sum(
            1 for doc in result if doc.metadata.get("type", "lore") != "dialogue"
        )
        if lore_returned:
            metrics.RETRIEVAL_DOCUMENTS_BY_TYPE.labels(
                persona=persona_label, source_type="lore"
            ).inc(lore_returned)
        dialogue_returned = len(result) - lore_returned
        if dialogue_returned:
            metrics.RETRIEVAL_DOCUMENTS_BY_TYPE.labels(
                persona=persona_label, source_type="dialogue"
            ).inc(dialogue_returned)

        return result
