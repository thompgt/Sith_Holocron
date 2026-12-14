# Sith Holocron lore vault

The knowledge base behind the Holocron's answers: one Markdown note per
character, concept, organization, event, place or object, linked to each other
with `[[wikilinks]]`. It is the source of truth for lore. The search indexes in
`data/vector_store/` are built from it and can always be rebuilt.

## Open it in Obsidian

Open this `vault/` folder as a vault. The graph view shows the link structure,
and properties (frontmatter) show each note's type, aliases and typed relations
(`masters`, `apprentices`, `affiliation`). Obsidian's own settings folder,
`.obsidian/`, is ignored by git.

## Note format

```markdown
---
title: Darth Plagueis          # required, unique; links resolve to it
type: character                # character | concept | organization | event | place | object
aliases: [Plagueis]            # other names links may use
source: https://starwars.fandom.com/wiki/Darth_Plagueis
license: CC BY-SA 3.0
canon: true
apprentices: ['[[Darth Sidious]]']
affiliation: ['[[Sith]]']
known_by: []                   # persona ids that may know this; empty = all
---

Darth Plagueis was a Muun Dark Lord of the [[Sith]] who trained [[Darth Sidious]]...
```

`tests/test_vault_content.py` checks every note on every test run: valid
frontmatter, no title or alias claimed twice, and no link to a note that does
not exist. Edit freely in Obsidian; the tests tell you if something broke.

## Adding pages

Add a page name under its type in `scripts/vault_seeds.yml`, then run
`python scripts/scrape_wookieepedia.py`. Existing notes are kept unless you pass
`--refresh`, so hand edits survive a normal run.

## Licence

Note text comes from [Wookieepedia](https://starwars.fandom.com/) and is
licensed under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
Each note's `source` property links the page it came from. Notes are shortened
to the in-universe article text; real-world sections are left out.
