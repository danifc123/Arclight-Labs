from app.ingestion.chunking import strip_references


def test_should_remove_reference_list_when_text_has_references_heading():
    text = (
        "VI. CONCLUSION\n"
        "RAG reduces hallucinations.\n"
        "REFERENCES \n"
        "[1] M. Raiaan, A review on large language models, 2024.\n"
        "[2] A. Nasution, Chatgpt label, 2024."
    )

    result = strip_references(text)

    assert result == "VI. CONCLUSION\nRAG reduces hallucinations."


def test_should_remove_entries_placed_before_heading_when_columns_are_extracted_out_of_order():
    text = (
        "Future work can use more models to\n"
        "find better results. \n"
        "[6] da Silva EM. A roadmap toward the automatic \n"
        "composition of literature reviews. 2021.\n"
        "[7] Yuan W. Can we automate scientific reviewing?. 2022.\n"
        " \n"
        "REFERENCES \n"
        "[1] Felizardo KR. Automating systematic literature review. 2020."
    )

    result = strip_references(text)

    assert result == "Future work can use more models to\nfind better results. "


def test_should_keep_appendix_when_it_comes_after_references():
    text = (
        "Body.\n"
        "7. References\n"
        "[1] A. Author, A title, 2020.\n"
        "APPENDIX A\n"
        "Prompt templates."
    )

    result = strip_references(text)

    assert result == "Body.\nAPPENDIX A\nPrompt templates."


def test_should_keep_inline_citations_and_words_when_there_is_no_references_heading():
    text = (
        "[3] showed that retrieval helps.\n"
        "[4] Smaller models also benefit.\n"
        "responses include references to the original dataset"
    )

    result = strip_references(text)

    assert result == text


def test_should_keep_body_citation_line_when_numbering_does_not_continue_into_heading():
    text = (
        "[2] Smaller models also benefit from retrieval.\n"
        "Body continues here.\n"
        "References\n"
        "[1] A. Author, A title, 2020."
    )

    result = strip_references(text)

    assert result == "[2] Smaller models also benefit from retrieval.\nBody continues here."
