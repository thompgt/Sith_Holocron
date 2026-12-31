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

from src.graph.neo4j_graph import GraphUnavailable, Neo4jGraph
from src.observability import metrics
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
        lines = [head, *(f"- {edge.sentence()}." for edge in self.edges)]
        if {"AFFILIATED_WITH", "TOOK_PART_IN"} <= {edge.kind for edge in self.edges}:
            lines.append(
                "- Affiliations are not dated: someone listed may have joined before or after "
                "the event."
            )
        return "\n".join(lines)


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


#: What can be counted for a character: (singular, plural).
_COUNTED = {
    "student": ("apprentice", "apprentices"),
    "master": ("master", "masters"),
    "events": ("event", "events"),
    "sides": ("affiliation", "affiliations"),
}


@dataclass(frozen=True)
class Measure:
    """"The most apprentices", "at least two masters", "a single apprentice"."""

    what: str  # a key of _COUNTED
    test: str  # most | at least | exactly
    number: int = 0
    order: str | None = None

    def words(self) -> str:
        noun = _COUNTED[self.what][self.number != 1]
        order = f"{self.order} " if self.order else ""
        number = f" {self.number}" if self.test != "most" else ""
        return f"{self.test}{number} {order}{noun}"


#: Everyday names the vault has no alias for, or that mean the event here.
_NICKNAMES = [
    (r"\bmace\b(?! windu)", "mace windu"),
    (r"\b(?:the )?emperor\b(?! palpatine)", "darth sidious"),
    (r"\bemperor palpatine\b", "darth sidious"),
    (r"\brebels\b", "rebel alliance"),
    (r"(?<!battle of )\b(yavin|endor)\b", r"battle of \1"),
    (r"\bnaboo (invasion|crisis|blockade)\b", "invasion of naboo"),
    (r"\bmustafar duel\b", "duel on mustafar"),
    (r"\b(?:on|to|joined|for) the dark side\b(?! of)", "in the sith"),
    (r"\b(?:who|what|how|where|that|there|everyone|everybody|anyone|anybody)'?(s|re|ve)\b",
     lambda m: m[0].replace("'", "").removesuffix(m[1])),
]

_WORDS = [
    (r"\b(?:apprentice|padawan|student|pupil|trainee|learner|disciple|protege)s?\b", "student"),
    (r"\b(?:master|teacher|mentor|trainer|instructor)s?\b", "master"),
    (r"\b(?:trains?|teach(?:es)?|taught|mentored|instructed|tutored)\b", "trained"),
    (r"\btrained up\b", "trained"),
    (r"\bpadawan learner\b|\bstudent student\b", "student"),
    (r"\bdifferent (?!sides|factions|groups)", ""),
    (r"\b(?:largest|biggest|highest|greatest) number of\b", "most"),
    (r"\b(?:big |major |main |huge |famous |different |separate )*(?:events|battles|wars|conflicts)"
     r"(?:(?: and| or)? events)?\b", "events"),
    (r"\b(?:big |major |main |different |separate )*"
     r"(?:sides|factions|organi[sz]ations|groups|affiliations|allegiances)\b", "sides"),
    (r"\b(?:anyone|anybody|everyone|everybody|someone|somebody|whoever|ones)\b", "people"),
    (r"\b(?:characters?|people|ppl|persons?|folks?|figures?|individuals?|guys?)\b", "people"),
]

#: Words that carry no condition of their own.
_FILLER = {
    "number", "members", "member",
    "a", "actually", "again", "all", "also", "am", "an", "and", "any", "archive",
    "archives", "are", "around", "as", "at", "became", "become", "been", "being", "both",
    "but", "by", "can", "characters", "could", "count", "did", "do", "does", "during",
    "else", "end", "ended", "ever", "exactly", "fight", "fighting", "fights", "find", "for",
    "fought", "get", "give", "gone", "got", "guys", "had", "has", "have", "here", "hey",
    "holocron", "how", "i", "identify", "if", "in", "initially", "involved", "is", "it",
    "join", "joined", "kinda", "knight", "knights", "know", "like", "list", "lol", "lord",
    "lords", "many", "match", "me", "name", "named", "now", "of", "ok", "okay", "old", "on",
    "once", "one", "ones", "originally", "out", "over", "part", "participate",
    "participated", "people", "played", "please", "present", "previously", "really", "role",
    "s", "same", "show", "shows", "so", "star", "started", "take", "takes", "taking",
    "tell", "that", "the", "their", "them", "there", "these", "they", "thing", "tho",
    "those", "though", "through", "time", "times", "to", "took", "total", "trilogy",
    "turned", "up", "us", "want", "was", "well", "went", "were", "what",
    "whats", "which", "who", "whole", "whom", "whos", "whose", "with", "wondering", "would",
    "years", "you", "your",
}
_CONNECTING = {
    "goes", "terms",
    "apart", "between", "bridge", "chain", "chains", "come", "common", "connect",
    "connected", "connecting", "connection", "connections", "connects", "down", "each",
    "from", "get", "go", "going", "in", "lead", "leading", "leads", "line", "lineage",
    "link", "linked", "linking", "links", "master", "other", "path", "related", "relation",
    "relationship", "separate", "separates", "step", "steps", "student", "teaching",
    "through", "tie", "tied", "ties", "trace", "trained", "training", "via", "what", "wise",
}
#: One of these must be there for a question to be about a connection.
_LINKING = {
    "between", "chain", "chains", "connect", "connected", "connecting", "connection",
    "connections", "connects", "get", "lineage", "line", "link", "linked", "linking", "links",
    "path", "related", "relation", "relationship", "tie", "tied", "ties", "trace",
}
_ORDER = r"(JEDI|SITH)"
_NUMBERS = {
    "one": 1, "single": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "multiple": 2, "several": 3,
}
_NUMBER = rf"([1-9]|{'|'.join(_NUMBERS)})"
#: (pattern, code, amount to add), most specific first.
_AMOUNTS = [
    (rf"\b(?:more than|over) {_NUMBER}\b", "QG", 1),
    (rf"\bat least {_NUMBER}\b", "QG", 0),
    (rf"\b{_NUMBER} or more\b", "QG", 0),
    (rf"\b(?:exactly|only|just) (?:ever )?(?:a )?{_NUMBER}\b", "QE", 0),
    (rf"\bonly (?:ever )?(?:had|trained|took on) (?:a )?{_NUMBER}\b", "trained QE", 0),
    # "Who had two masters?" is not asking who had no more than two.
    (rf"\b(?:like |about |a )?{_NUMBER} (?=(?:JEDI |SITH )?(?:student|master|events|sides)\b)",
     "QG", 0),
]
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

    def reduce_terms(self) -> None:
        """"the master of Maul" and "Maul's master" become one term each."""
        rules = [
            # Maul's (Sith) master
            (rf"{_TERM} s (?:(?:own|former|old|other) )*(?:{_ORDER} )?(master|student)",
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
        if len(terms) != 2 or not words & _LINKING:
            return None
        if words - _FILLER - _CONNECTING - set(terms):
            return None
        first, second = (self.terms[int(t[1:])][0] for t in terms)
        return (first, second) if first != second else None

    def read_measures(self) -> list[Measure]:
        """Every count the question asks about, such as "more than one master"."""
        found: list[Measure] = []
        # First turn each amount into one word: QM (most), QG2 (two or more), QE1
        # (exactly one). Simple steps rather than one clever pattern, which could
        # take exponential time on a long message.
        for pattern, code, extra in _AMOUNTS:
            def to_code(match, code=code, extra=extra):
                number = match[1]
                return f"{code}{int(_NUMBERS.get(number, number)) + extra}" + " " * match[0].endswith(" ")

            self.text = re.sub(pattern, to_code, self.text)
        self.text = re.sub(r"\b(?:the )?(?:most|more)\b", "QM", self.text)

        def add(what):
            def handle(code, number, order=None):
                test = {"M": "most", "G": "at least", "E": "exactly"}[code]
                order = order.capitalize() if order else None
                found.append(Measure(what, test, int(number or 0), order))

            return handle

        amount = r"Q([MGE])(\d*)"
        end = r"(?: (?:out of|than|of) (?:any other|all|people)(?: people)?(?: else)?)?"
        self._take(rf"(?:trained )?{amount} (?:{_ORDER} )?student{end}", add("student"))
        self._take(rf"trained {amount} (?:{_ORDER}|people){end}", add("student"))
        self._take(rf"(?:trained (?:by|under) )?{amount} (?:{_ORDER} )?master{end}", add("master"))
        self._take(rf"trained (?:by|under) {amount} (?:{_ORDER} )?people{end}", add("master"))
        self._take(rf"{amount} (?:of )?(?:the |these |those )?events{end}", add("events"))
        self._take(rf"{amount} (?:of )?(?:the |these |those )?sides{end}", add("sides"))
        return found

    def read_conditions(self) -> list[Condition] | None:
        """Every condition in the question, or None if any of it isn't understood."""
        asks_for_people = re.search(
            r"\b(?:who|whom|whose|people|student|master)\b|\b(?:which|what|many|list|name) (?:the )?"
            r"(?:\w+ )?(?:JEDI|SITH)\b", self.text
        ) or re.search(r"\b(?:which|many|any|number)\b", self.text)
        if not asks_for_people:
            return None

        def both(first, second):
            self._taught_in(first)
            self._taught_in(second)

        def pair(role):
            return lambda a, b: (self._walk(a, role), self._walk(b, role))

        self._take(rf"{_ORDER} training", self._taught_in)
        article = r"(?:a |an |the )?"
        rank = r"(?: (?:master|lord|student|knight))?"
        self._take(rf"trained by (?:both )?{article}{_ORDER}{rank} and (?:then |later )?"
                   rf"(?:by )?{article}{_ORDER}{rank}", both)
        self._take(rf"(?:first |originally |initially )?trained (?:by|as|in|under) {article}{_ORDER}{rank}(?: ways| arts)?",
                   self._taught_in)
        self._take(rf"trained (?:by|under) (?:both )?{_TERM} and (?:by |under )?{_TERM}", pair("student"))
        self._take(rf"trained (?:by|under) {_TERM}", lambda t: self._walk(t, "student"))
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
                   r"serving|worked for|work for|serve|loyal to|in|with|joined|joining|join|for) (?:the )?O(\d+)",
                   self._titled("affiliated"))
        self._read_species()
        self._take(rf"(?:(?:members? of|affiliated with|part of|joined|join|"
                   rf"belong(?:s|ed)? to|belonging to|in|with) (?:the )?)?"
                   rf"{_ORDER}(?: (?:master|lord|knight|order|people|members?))?",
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


def _counted(measure: Measure, values: _Values) -> str:
    """The links of ``c`` that ``measure`` counts."""
    if measure.what == "events":
        return "(c)-[:TOOK_PART_IN]->()"
    if measure.what == "sides":
        return "(c)-[:AFFILIATED_WITH]->()"
    link = _trained(measure.order, values)
    return f"(c)-{link}->()" if measure.what == "student" else f"(c)<-{link}-()"


def _where(patterns: list[tuple[str, str]]) -> str:
    return " AND ".join(
        f"EXISTS {{ MATCH {pattern} WHERE {rule} }}" for pattern, rule in patterns
    )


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
    reader.reduce_terms()
    measures = reader.read_measures()
    conditions = reader.read_conditions()
    if conditions is None or not (conditions or measures):
        return None
    tops = [measure for measure in measures if measure.test == "most"]
    if len(tops) > 1:
        return None

    values = _Values()
    patterns = [_pattern(condition, values) for condition in conditions]
    rules = [_where(patterns)] if patterns else []
    for measure in measures:
        counted = _counted(measure, values)
        patterns.append((counted, "true"))
        if measure.test != "most":
            sign = "=" if measure.test == "exactly" else ">="
            rules.append(f"COUNT {{ {counted} }} {sign} {values.add(measure.number)}")
    number = f"COUNT {{ {_counted(tops[0], values)} }}" if tops else "0"
    rows = graph.read(
        f"MATCH (c:Character) WHERE {' AND '.join(rules) or 'true'} "
        f"RETURN c.title AS title, {number} AS number ORDER BY number DESC, title LIMIT $limit",
        **values.named, limit=MAX_ANSWERS,
    )
    if tops:
        rows = [row for row in rows if row["number"] and row["number"] == rows[0]["number"]]
    if not rows:
        return None
    answers = [row["title"] for row in rows]
    described = " and ".join(part.words() for part in (*conditions, *measures))
    reading = f"Characters in the archive ({described})"
    if tops:
        noun = _COUNTED[tops[0].what][rows[0]["number"] != 1]
        reading += f", with {rows[0]['number']} {noun}{' each' * (len(answers) > 1)}"
    edges = _supporting_edges(graph, answers, patterns, values)
    return GraphAnswer("most" if tops else "characters", reading, answers, edges)


def try_answer(
    question: str, vault: Vault | None, graph: Vault | Neo4jGraph | None
) -> GraphAnswer | None:
    """``answer_question`` for the chat: None when Neo4j isn't in use or fails, so
    the question is answered from search alone, as it is without Neo4j."""
    if vault is None or not isinstance(graph, Neo4jGraph):
        return None
    try:
        return answer_question(question, vault, graph)
    except GraphUnavailable:
        metrics.GRAPH_FALLBACKS.inc()
        return None
