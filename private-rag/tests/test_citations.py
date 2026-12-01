from local_rag.service import checked_citations


def test_grouped_mixed_case_references_become_clickable_labels():
    answer, warnings = checked_citations(
        "Sicherungen (S1, s2; S1). Wiederherstellung [ s2 ].",
        [{"label": "S1"}, {"label": "S2"}],
    )
    assert answer == "Sicherungen [S1] [S2]. Wiederherstellung [S2]."
    assert not warnings


def test_unknown_references_are_removed_without_losing_supported_labels():
    answer, warnings = checked_citations("Sicherungen [s1, S99].", [{"label": "S1"}])
    assert answer == "Sicherungen [S1]."
    assert len(warnings) == 1 and "unknown source" in warnings[0]


def test_answer_with_evidence_and_no_valid_references_keeps_both_warnings():
    answer, warnings = checked_citations("Sicherungen. (s99)", [{"label": "S1"}])
    assert answer == "Sicherungen."
    assert len(warnings) == 2
    assert "unknown source" in warnings[0]
    assert "no source references" in warnings[1]


def test_no_passages_warning_requires_a_document_search():
    greeting = "Hallo!"
    assert checked_citations(greeting, []) == (greeting, [])

    reply = "In den Dokumenten konnte ich das nicht finden."
    answer, warnings = checked_citations(reply, [], searched=True)
    assert answer == reply
    assert warnings == ["No source passages were available for this answer."]
