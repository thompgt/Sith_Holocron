"""Answers questions about how characters relate, with fixed Cypher queries.

"Which of Yoda's apprentices fought in the Clone Wars?" is a condition on links,
not a passage that search can find. This reads such a question into conditions
and runs the matching query.

It is deliberately strict. A question is answered only when every word in it is
understood; one unknown word ("Which Sith apprentices *betrayed* their master?")
and it returns None, leaving the question to ordinary search. A wrong fact stated
with confidence is worse than no fact. The model never writes Cypher.
"""

import re
from dataclasses import dataclass, field

from src.graph.neo4j_graph import Neo4jGraph
from src.vault import Vault

#: Most characters listed as an answer, and most separate paths shown.
MAX_ANSWERS = 16
MAX_PATHS = 3

#: Notes that mean "a Jedi" or "a Sith" when a character is affiliated with them.
ORDERS = {
    "Jedi": ("Jedi", "Jedi Order"),
    "Sith": ("Sith", "Order of the Sith Lords"),
}

# ----------------------------------------------------------------- answers


@dataclass(frozen=True)
class Edge:
    source: str
    target: str
    kind: str
    properties: dict = field(default_factory=dict, hash=False)

    def sentence(self) -> str:
        p = self.properties
        if self.kind == "TRAINED":
            detail = ", ".join(x for x in (f"{p.get('order')} training", p.get("period")) if x)
            text = f"{self.source} trained {self.target} ({detail})"
            return f"{text}; {p['note']}" if p.get("note") else text
        if self.kind == "TOOK_PART_IN":
            return f"{self.source} took part in {self.target}: {p.get('role')}"
        verb = {
            "AFFILIATED_WITH": "is affiliated with",
            "FROM": "is from",
            "OF_SPECIES": "is of the species",
        }[self.kind]
        return f"{self.source} {verb} {self.target}"


@dataclass(frozen=True)
class GraphAnswer:
    #: "characters", "most" or "connection".
    kind: str
    #: The question as it was understood, so a misreading is visible.
    reading: str
    #: The characters that answer it. For a connection, those along the way.
    answers: list[str]
    edges: list[Edge]

    def facts(self) -> str:
        """The answer as text for the prompt."""
        if self.kind == "connection":
            head = f"{self.reading}."
        else:
            head = f"{self.reading}: {len(self.answers)} found: {', '.join(self.answers)}."
        return "\n".join([head, *(f"- {edge.sentence()}." for edge in self.edges)])


# ----------------------------------------------------------------- reading


@dataclass(frozen=True)
class Condition:
    """One thing that must hold for a character. ``steps`` lead from the note
    ``title`` to that character along TRAINED links."""

    kind: str  # walk | affiliated | event | from | species | not_species | taught_in
    title: str = ""
    steps: tuple[tuple[str, str | None], ...] = ()  # ("master" | "student", order)
    order: str | None = None

    def words(self) -> str:
        if self.kind == "walk":
            text = self.title
            for role, order in self.steps:
                noun = "a master" if role == "master" else "an apprentice"
                text = f"{noun} of {text}" + (f" in {order} training" if order else "")
            return text
        return {
            "affiliated": f"affiliated with the {self.title or self.order}",
            "event": f"took part in {self.title}",
            "from": f"from {self.title}",
            "species": f"of the species {self.title}",
            "not_species": f"not {self.title}",
            "taught_in": f"had {self.order} training",
        }[self.kind]


#: Everyday names the vault has no alias for, or that mean the event here.
_NICKNAMES = [
    (r"\bmace\b(?! windu)", "mace windu"),
    (r"\b(?:the )?emperor\b(?! palpatine)", "darth sidious"),
    (r"\bemperor palpatine\b", "darth sidious"),
    (r"\brebels\b", "rebel alliance"),
    (r"(?<!battle of )\b(yavin|endor)\b", r"battle of \1"),
]

_WORDS = [
    (r"\b(?:apprentice|padawan|student|pupil|trainee|learner|disciple|protege)s?\b", "student"),
    (r"\b(?:master|teacher|mentor|trainer|instructor)s?\b", "master"),
    (r"\b(?:trains?|teach(?:es)?|taught|mentored|instructed|tutored)\b", "trained"),
    (r"\bpadawan learner\b|\bstudent student\b", "student"),
    (r"\b(?:largest|biggest|highest|greatest) number of\b", "most"),
    (r"\b(?:characters?|people|persons?|folks?|figures?|individuals?|guys?)\b", "people"),
]

#: Words that carry no condition of their own.
_FILLER = {
    "a", "all", "also", "an", "and", "any", "are", "at", "been", "both", "by", "can",
    "characters", "did", "do", "does", "during", "ever", "fight", "fighting", "first",
    "fought", "had", "has", "have", "how", "i", "in", "initially", "involved", "is", "join",
    "joined", "just", "knight", "knights", "list", "lord", "lords", "many", "me", "name",
    "named", "of", "on", "once", "originally", "out", "part", "participate", "participated",
    "people", "played", "please", "present", "previously", "role", "s", "same", "some",
    "take", "takes", "taking", "tell", "that", "the", "their", "them", "there", "these",
    "they", "those", "time", "to", "took", "total", "was", "were", "what", "which", "who",
    "whom", "whose", "with", "you",
}
_CONNECTING = {
    "between", "chain", "connect", "connected", "connection", "connections", "connects",
    "from", "get", "go", "lineage", "link", "linked", "links", "path", "related",
    "relation", "relationship", "through", "tie", "tied", "ties", "training", "via",
}
_ORDER = r"(JEDI|SITH)"
_TERM = r"T(\d+)"


class _Reader:
    """Reads one question. Each recognised phrase is removed; what is left must
    be filler."""

    def __init__(self, question: str, vault: Vault):
        text = " ".join(re.findall(r"[\w'’-]+", question.casefold())).replace("’", "'")
        for pattern, replacement in _NICKNAMES:
            text = re.sub(pattern, replacement, text)
        tagged, self.titles = vault.tag_mentions(text)
        self.vault = vault
        #: Characters reached from a named one: (title, steps).
        self.terms: list[tuple[str, tuple]] = []
        for pattern, replacement in _WORDS:
            tagged = re.sub(pattern, replacement, tagged)
        self.text = re.sub(r"@(\d+)", self._token, tagged)
        self.conditions: list[Condition] = []

    def _token(self, match: re.Match) -> str:
        title = self.titles[int(match[1])]
        for order, names in ORDERS.items():
            if title in names:
                return order.upper()
        kind = self.vault.notes[title].meta.type
        if kind == "character":
            return self._term(title, ())
        letter = {"event": "E", "place": "P", "organization": "O"}.get(kind, "X")
        return f"{letter}{match[1]}"

    def _term(self, title: str, steps: tuple) -> str:
        self.terms.append((title, steps))
        return f"T{len(self.terms) - 1}"

    def _step(self, term: str, role: str, order: str | None) -> tuple[str, tuple]:
        title, steps = self.terms[int(term)]
        return title, (*steps, (role, order.capitalize() if order else None))

    def _take(self, pattern: str, handle) -> None:
        """Remove every match of ``pattern``, passing each to ``handle``."""

        def replace(match):
            handle(*match.groups())
            return " "

        self.text = " ".join(re.sub(rf"\b{pattern}\b", replace, self.text).split())

    def _walk(self, term: str, role: str, order: str | None = None) -> None:
        self.conditions.append(Condition("walk", *self._step(term, role, order)))

    def _taught_in(self, order: str) -> None:
        self.conditions.append(Condition("taught_in", order=order.capitalize()))

    def _reduce_terms(self) -> None:
        """"the master of Maul" and "Maul's master" become one term each."""
        rules = [
            # Maul's (Sith) master
            (rf"{_TERM} s (?:(?:own|first|former|old|other) )*(?:{_ORDER} )?(master|student)",
             lambda m: (m[1], m[3], m[2])),
            # the (Sith) master of Maul
            (rf"(?:the |a )?(?:{_ORDER} )?(master|student) of {_TERM}(?! and)",
             lambda m: (m[3], m[2], m[1])),
            # the Sith Lord who trained Maul
            (rf"(?:the|a) (?:{_ORDER} )?(?:people|one|lord|knight|master|man)? ?(?:who|that) "
             rf"trained {_TERM}", lambda m: (m[2], "master", m[1])),
        ]
        for _ in range(4):
            for pattern, parts in rules:
                match = re.search(rf"\b{pattern}\b", self.text)
                if match:
                    term = self._term(*self._step(*parts(match)))
                    self.text = self.text[: match.start()] + term + self.text[match.end() :]
                    break
            else:
                return

    def connection(self) -> tuple[str, str] | None:
        """The two characters, when the question asks what connects them."""
        words = set(self.text.split())
        terms = [w for w in self.text.split() if re.fullmatch(_TERM, w)]
        if len(terms) != 2 or not words & (_CONNECTING - {"from", "through", "training", "get", "go"}):
            return None
        if words - _FILLER - _CONNECTING - set(terms):
            return None
        first, second = (self.terms[int(t[1:])][0] for t in terms)
        return (first, second) if first != second else None

    def most(self) -> tuple[str, str | None] | None:
        """("student" | "master", order) when the question asks who had the most."""
        found = []
        asks = r"(?:the )?(?:most|more)"
        end = r"(?: than (?:anyone|anybody|any other)(?: else)?)?"
        self._take(rf"trained {asks} (?:{_ORDER} )?(?:student|people){end}",
                   lambda order: found.append(("student", order)))
        self._take(rf"trained {asks} {_ORDER}{end}", lambda order: found.append(("student", order)))
        self._take(rf"{asks} (?:{_ORDER} )?(master|student){end}",
                   lambda order, role: found.append((role, order)))
        if len(found) != 1:
            return None
        role, order = found[0]
        return role, order.capitalize() if order else None

    def read_conditions(self) -> list[Condition] | None:
        """Every condition in the question, or None if any of it isn't understood."""
        asks_for_people = re.search(
            r"\b(?:who|whom|whose|people|student|master)\b|\b(?:which|many|list|name) (?:the )?"
            r"(?:\w+ )?(?:JEDI|SITH)\b", self.text
        ) or re.search(r"\b(?:which|many)\b", self.text)
        if not asks_for_people:
            return None

        def both(first, second):
            self._taught_in(first)
            self._taught_in(second)

        def pair(role):
            return lambda a, b: (self._walk(a, role), self._walk(b, role))

        article = r"(?:a |an |the )?"
        rank = r"(?: (?:master|lord|student|knight))?"
        self._take(rf"trained by (?:both )?{article}{_ORDER}{rank} and (?:then |later )?"
                   rf"(?:by )?{article}{_ORDER}{rank}", both)
        self._take(rf"trained (?:by|as) {article}{_ORDER}{rank}", self._taught_in)
        self._take(rf"trained by (?:both )?{_TERM} and (?:by )?{_TERM}", pair("student"))
        self._take(rf"trained by {_TERM}", lambda t: self._walk(t, "student"))
        self._take(rf"(student|master) of (?:both )?{_TERM} and {_TERM}",
                   lambda role, a, b: pair(role)(a, b))
        self._take(rf"(?:{_ORDER} )?(student|master) (?:did|does|do|has|had|have) {_TERM}"
                   r"(?: (?:ever|have|had|trained|get|take|took|on|in total|total))*",
                   lambda order, role, t: self._walk(t, role, order))
        self._take(rf"(?:did |that |has |have )?{_TERM} (?:ever |personally )?trained",
                   lambda t: self._walk(t, "student"))
        self._take(rf"(?:master )?trained (?:both )?{_TERM} and {_TERM}", pair("master"))
        self._take(rf"trained {_TERM}", lambda t: self._walk(t, "master"))
        # "who was Maul's master", already one term. A plain name is no condition.
        for index, (title, steps) in enumerate(self.terms):
            if steps:
                self._take(rf"T{index}",
                           lambda t=title, s=steps: self.conditions.append(Condition("walk", t, s)))
        self._take(rf"{_ORDER} student", self._taught_in)

        place = r"(?:(?:come|comes|came|hail|hails|originally|are|is|was|were) )*from|born on|born in"
        self._take(rf"(?:{place}) (?:planet )?P(\d+)", self._titled("from"))
        self._take(r"E(\d+)", self._titled("event"))
        self._take(r"(?:(?:members?|part) of|affiliated with|belong(?:s|ed)? to|belonging to|served|"
                   r"serving|worked for|loyal to|in|with|joined|for) (?:the )?O(\d+)",
                   self._titled("affiliated"))
        self._read_species()
        self._take(rf"(?:(?:members? of|affiliated with|belong(?:s|ed)? to|belonging to) (?:the )?)?"
                   rf"{_ORDER}(?: (?:master|lord|knight|order|people))?",
                   lambda order: self.conditions.append(
                       Condition("affiliated", order=order.capitalize())))
        if set(self.text.split()) - _FILLER:
            return None
        return list(dict.fromkeys(self.conditions))

    def _titled(self, kind: str):
        return lambda index: self.conditions.append(Condition(kind, self.titles[int(index)]))

    def _read_species(self) -> None:
        self._take(r"(?:(?:non-?human|non human|not human|alien)s?|(?:aren|isn|weren|wasn) t human)",
                   lambda: self.conditions.append(Condition("not_species", "Human")))
        names = {n.species_name() for n in self.vault.notes.values() if n.meta.type == "character"}
        for name in sorted(n for n in names if n):
            words = re.escape(" ".join(re.findall(r"[\w-]+", name.casefold())))
            self._take(rf"{words}s?",
                       lambda name=name: self.conditions.append(Condition("species", name)))


# ----------------------------------------------------------------- queries


class _Values:
    """Query parameters, named as they are added. No value is written into Cypher."""

    def __init__(self):
        self.named: dict = {}

    def add(self, value) -> str:
        name = f"p{len(self.named)}"
        self.named[name] = value
        return f"${name}"


def _trained(order: str | None, values: _Values) -> str:
    return "[:TRAINED" + (f" {{order: {values.add(order)}}}" if order else "") + "]"


def _pattern(condition: Condition, values: _Values) -> tuple[str, str]:
    """(pattern, filter) that holds for the character ``c`` meeting ``condition``."""
    if condition.kind == "walk":
        pattern = f"(:Character {{title: {values.add(condition.title)}}})"
        for i, (role, order) in enumerate(condition.steps, start=1):
            link = _trained(order, values)
            pattern += f"<-{link}-" if role == "master" else f"-{link}->"
            pattern += "(c)" if i == len(condition.steps) else "()"
        return pattern, "true"
    if condition.kind == "taught_in":
        return f"(c)<-{_trained(condition.order, values)}-()", "true"
    if condition.kind == "affiliated":
        names = ORDERS[condition.order] if condition.order else (condition.title,)
        return "(c)-[:AFFILIATED_WITH]->(o:Note)", f"o.title IN {values.add(list(names))}"
    title = values.add(condition.title)
    return {
        "event": ("(c)-[:TOOK_PART_IN]->(o:Note)", f"o.title = {title}"),
        "from": ("(c)-[:FROM]->(o:Note)", f"o.title = {title}"),
        "species": ("(c)-[:OF_SPECIES]->(o:Species)", f"o.name = {title}"),
        "not_species": ("(c)-[:OF_SPECIES]->(o:Species)", f"o.name <> {title}"),
    }[condition.kind]


def _where(patterns: list[tuple[str, str]]) -> str:
    return " AND ".join(
        f"EXISTS {{ MATCH {pattern} WHERE {rule} }}" for pattern, rule in patterns
    ) or "true"


def _supporting_edges(
    graph: Neo4jGraph, answers: list[str], patterns: list[tuple[str, str]], values: _Values
) -> list[Edge]:
    """The links that make each character an answer, for the prompt and the screen."""
    parts = [
        f"MATCH path = {pattern} WHERE {rule} AND c.title IN $answers "
        "UNWIND relationships(path) AS r RETURN "
        "startNode(r).title AS source, coalesce(endNode(r).title, endNode(r).name) AS target, "
        "type(r) AS kind, properties(r) AS properties"
        for pattern, rule in patterns
    ]
    rows = graph.read(" UNION ".join(parts), **values.named, answers=answers)
    return [
        Edge(**row)
        for row in sorted(rows, key=lambda r: (r["kind"] != "TRAINED", r["kind"], r["source"], r["target"]))
    ]


def _connect(graph: Neo4jGraph, first: str, second: str) -> GraphAnswer | None:
    """Shortest chains between two characters: by training, else by any shared tie."""
    for kinds, by in (
        ("TRAINED", "by training"),
        ("TRAINED|AFFILIATED_WITH|TOOK_PART_IN|FROM", "by training, affiliation, events or home"),
    ):
        paths = graph.read(
            "MATCH (a:Character {title: $first}), (b:Character {title: $second}) "
            f"MATCH path = allShortestPaths((a)-[:{kinds}*..6]-(b)) "
            "WITH path ORDER BY [n IN nodes(path) | n.title] LIMIT $limit "
            "RETURN [n IN nodes(path) | n.title] AS titles, "
            "[r IN relationships(path) | {source: startNode(r).title, target: endNode(r).title, "
            "kind: type(r), properties: properties(r)}] AS edges",
            first=first, second=second, limit=MAX_PATHS,
        )
        if paths:
            edges = {(e["source"], e["target"], e["kind"]): Edge(**e) for p in paths for e in p["edges"]}
            titles = dict.fromkeys(title for p in paths for title in p["titles"])
            chains = "; or ".join(" – ".join(p["titles"]) for p in paths)
            return GraphAnswer(
                "connection", f"Shortest connection {by}: {chains}", list(titles), list(edges.values())
            )
    return None


def answer_question(question: str, vault: Vault, graph: Neo4jGraph) -> GraphAnswer | None:
    """The graph's answer, or None when the question isn't one it understands.

    None too when nothing matches: the archive is small, so an empty result more
    likely means a missing link than a fact worth stating.
    """
    reader = _Reader(question, vault)
    if ends := reader.connection():
        return _connect(graph, *ends)
    reader._reduce_terms()
    most = reader.most()
    conditions = reader.read_conditions()
    if conditions is None or not (conditions or most):
        return None
    values = _Values()
    patterns = [_pattern(condition, values) for condition in conditions]
    described = " and ".join(c.words() for c in conditions)

    if most is None:
        rows = graph.read(
            f"MATCH (c:Character) WHERE {_where(patterns)} "
            "RETURN c.title AS title ORDER BY title LIMIT $limit",
            **values.named, limit=MAX_ANSWERS,
        )
        answers = [row["title"] for row in rows]
        kind, reading = "characters", f"Characters in the archive ({described})"
    else:
        role, order = most
        where = _where(patterns)
        link = _trained(order, values)
        counted = f"(c)-{link}->()" if role == "student" else f"(c)<-{link}-()"
        rows = graph.read(
            f"MATCH (c:Character) WHERE {where} "
            f"RETURN c.title AS title, COUNT {{ {counted} }} AS n ORDER BY n DESC, title",
            **values.named,
        )
        top = rows[0]["n"] if rows else 0
        answers = [row["title"] for row in rows if row["n"] == top and top]
        patterns.append((counted, "true"))
        noun = "apprentice" if role == "student" else "master"
        number = f"{top} {noun}{'s' * (top != 1)}{' each' * (len(answers) > 1)}"
        among = f", among characters {described}" if described else ""
        training = f" in {order} training" if order else ""
        kind, reading = "most", f"Most {noun}s in the archive{training}{among} ({number})"
    if not answers:
        return None
    return GraphAnswer(kind, reading, answers, _supporting_edges(graph, answers, patterns, values))
