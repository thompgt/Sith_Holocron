"""The Markdown lore vault: notes, links, and the checks that keep them honest."""

from src.vault.note import (
    RELATION_FIELDS,
    Frontmatter,
    Note,
    NoteError,
    link_targets,
    parse_note,
    render_note,
    split_frontmatter,
    strip_wikilinks,
)
from src.vault.vault import VAULT_DIR, Vault, load_vault

__all__ = [
    "RELATION_FIELDS",
    "VAULT_DIR",
    "Frontmatter",
    "Note",
    "NoteError",
    "Vault",
    "link_targets",
    "load_vault",
    "parse_note",
    "render_note",
    "split_frontmatter",
    "strip_wikilinks",
]
