from local_rag.chunking import MAX_TOKENS, MIN_TOKENS, build_index, token_count
from local_rag.documents import Passage


def flat_embeddings(texts):
    return ([1.0, 0.0] for _ in texts)


def test_numbered_pdf_chapter_starts_a_chunk_without_a_blank_line():
    page = Passage(
        4,
        "Kapitel 1: Entwurf\nDer erste Entwurf wird geprüft.\n"
        "Kapitel 2: Auswertung\nDie Auswertung beginnt hier.",
        is_pdf=True,
    )

    sections, chunks = build_index([page], flat_embeddings)

    assert [section.heading for section in sections] == [
        "Kapitel 1: Entwurf",
        "Kapitel 2: Auswertung",
    ]
    assert [chunk.text for chunk in chunks] == [
        "Der erste Entwurf wird geprüft.",
        "Die Auswertung beginnt hier.",
    ]


def test_pdf_prose_mentioning_a_chapter_stays_in_the_paragraph():
    page = Passage(
        4,
        "Kapitel 1: Entwurf\nDer erste Entwurf wird geprüft.\n"
        "Kapitel 2 beschreibt die Messbedingungen\nund enthält die Auswertung.",
        is_pdf=True,
    )

    sections, chunks = build_index([page], flat_embeddings)

    assert [section.heading for section in sections] == ["Kapitel 1: Entwurf"]
    assert len(chunks) == 1
    assert "Kapitel 2 beschreibt die Messbedingungen und enthält die Auswertung." in chunks[0].text


def test_chunk_favors_a_whole_paragraph_within_the_token_budget():
    first = ("Die Übersicht fasst den bisherigen Entwurf zusammen. " * 62).strip()
    second = ("Die Besprechung endet nach dem letzten Tagesordnungspunkt. " * 74).strip()
    assert MIN_TOKENS <= token_count(first) < MAX_TOKENS
    assert 2 * MIN_TOKENS <= token_count(second) < MAX_TOKENS
    assert token_count(f"{first}\n\n{second}") > MAX_TOKENS

    _, chunks = build_index([Passage(1, f"# Entwurf\n\n{first}\n\n{second}")], flat_embeddings)

    assert [chunk.text for chunk in chunks] == [first, second]
    assert all(MIN_TOKENS <= token_count(chunk.embedding_text) <= MAX_TOKENS for chunk in chunks)


def test_cross_page_chunk_offsets_for_a_missing_pdf_page_and_a_new_chapter():
    first = "Der erste Entwurf steht auf Seite sieben."
    continuation = "Das nächste Ergebnis steht auf Seite neun."
    pages = [
        Passage(7, f"Kapitel 1: Entwurf\n{first}", is_pdf=True),
        Passage(9, f"{continuation}\n\nKapitel 2: Auswertung\nDie Auswertung beginnt hier.", is_pdf=True),
    ]

    sections, (previous, next_chapter) = build_index(pages, flat_embeddings)

    section = sections[0]
    assert previous.text == f"{first}\n\n{continuation}"
    assert section.pages(previous.start, previous.end) == (7, 9)
    offset = section.text.index(continuation)
    assert section.pages(0, len(first)) == (7, 7)
    assert section.pages(offset, offset + len(continuation)) == (9, 9)
    assert next_chapter.section.pages(next_chapter.start, next_chapter.end) == (9, 9)


def test_table_near_the_token_limit_remains_one_chunk():
    table = "| ID | Beschreibung |\n| --- | --- |\n| 1 | Prüfwert" + " Wert" * 1376 + " |"
    assert MAX_TOKENS - 15 <= token_count(table) < MAX_TOKENS

    _, chunks = build_index([Passage(3, table, kind="table", is_pdf=True)], flat_embeddings)

    assert len(chunks) == 1
    assert chunks[0].text == table
    assert chunks[0].section.pages(chunks[0].start, chunks[0].end) == (3, 3)
