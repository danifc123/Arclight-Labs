from app.generation.citations import extract_citations


def test_should_return_labels_in_order_without_duplicates_when_citations_are_grouped() -> None:
    text, numbers = extract_citations("A [S2][S1]. B [S1, S3].", source_count=3)

    assert numbers == [2, 1, 3]
    assert text == "A [S2][S1]. B [S1, S3]."


def test_should_remove_labels_when_they_point_to_sources_that_do_not_exist() -> None:
    text, numbers = extract_citations("A [S1][S9]. B [S2, S7]. C [S0].", source_count=2)

    assert numbers == [1, 2]
    assert text == "A [S1]. B [S2]. C."


def test_should_ignore_numeric_references_when_they_are_copied_from_the_paper() -> None:
    _, numbers = extract_citations("Prior work [12] showed this.", source_count=20)

    assert numbers == []
