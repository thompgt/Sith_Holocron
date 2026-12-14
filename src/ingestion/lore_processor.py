import json
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.vault import load_vault


class LoreProcessor:
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )

    def process_file(self, file_path: str) -> list[Document]:
        """
        Loads a JSON lore file and returns a list of chunked Documents.
        """
        with open(file_path, encoding='utf-8') as f:
            data = json.load(f)

        all_docs = []
        for item in data:
            content = item.get("content", "")
            if not content:
                continue

            # Extract metadata.
            #
            # "type" was absent here while ScriptParser set type="dialogue", so
            # real lore chunks carried no type at all. HybridRetriever survived
            # that by defaulting the key to "lore", but PersonaAuditor's
            # grounding check compared == "lore" and therefore scored every
            # response against a real index as ungrounded. Every test that
            # touches lore builds its Documents by hand with type="lore", so
            # nothing caught the mismatch. Set it at the source instead of
            # teaching each consumer to default it.
            metadata = {
                "url": item.get("url", ""),
                "title": item.get("title", ""),
                "source": file_path,
                "type": "lore",
            }

            # Split content into chunks
            chunks = self.text_splitter.split_text(content)

            for chunk in chunks:
                all_docs.append(Document(page_content=chunk, metadata=metadata))

        return all_docs

    def process_vault(self, vault_dir: str | Path) -> list[Document]:
        """Chunk every note in the lore vault into typed lore Documents.

        Link syntax is reduced to the words a reader sees before embedding, so
        ``[[Darth Sidious|Palpatine]]`` is indexed as "Palpatine". The note's
        title, type and aliases travel in metadata: the title is what the prompt
        cites ("Source [Rule of Two]") and what the retrieval eval matches on.
        """
        vault = load_vault(vault_dir)
        all_docs = []
        for title, note in vault.notes.items():
            text = note.plain_text()
            if not text.strip():
                continue
            metadata = {
                "url": note.meta.source or "",
                "title": title,
                "note_type": note.meta.type,
                "aliases": ", ".join(note.meta.aliases),
                # Relative to the vault so a chunk's identity does not depend on
                # where the repo is checked out.
                "source": note.path.relative_to(vault.root).as_posix(),
                "type": "lore",
            }
            for chunk in self.text_splitter.split_text(text):
                all_docs.append(Document(page_content=chunk, metadata=dict(metadata)))
        return all_docs
