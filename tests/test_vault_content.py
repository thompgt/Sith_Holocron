"""Checks on the committed vault itself, so a bad hand edit fails the build."""

from pathlib import Path

import pytest

from src.vault import load_vault

VAULT = Path(__file__).resolve().parent.parent / "vault"

pytestmark = pytest.mark.skipif(not VAULT.is_dir(), reason="no vault/ in this checkout")


@pytest.fixture(scope="module")
def vault():
    return load_vault(VAULT)


def test_vault_has_no_problems(vault):
    assert vault.validate() == []


def test_vault_is_not_empty(vault):
    assert len(vault.notes) >= 40


def test_every_note_names_its_source_and_licence(vault):
    missing = [t for t, n in vault.notes.items() if not (n.meta.source and n.meta.license)]
    assert missing == []


def test_pages_the_retrieval_eval_depends_on_are_present(vault):
    for title in ("Rule of Two", "Code of the Sith", "C-3PO"):
        assert vault.resolve(title) is not None, title


def test_persona_characters_resolve(vault):
    assert vault.resolve("Darth Vader").title == "Anakin Skywalker"
    assert vault.resolve("Palpatine").title == "Darth Sidious"
