from src.ingestion.chunker import split_text, clean_text, create_chunks

def test_clean_text():
    assert clean_text("Hello    World\n\nNew   Line") == "Hello World New Line"
    assert clean_text("") == ""

def test_split_text():
    text = "This is a simple sentence to test the chunker splitter function. It should split things correctly based on length and overlap parameters."
    chunks = split_text(text, chunk_size=30, chunk_overlap=5)
    assert len(chunks) > 0
    for chunk in chunks:
        assert len(chunk) <= 30

def test_create_chunks():
    text = "This is some test content. We need to create chunks from it."
    chunks = create_chunks(text, "test.txt", chunk_size=20, chunk_overlap=2)
    assert len(chunks) > 0
    assert chunks[0]["source"] == "test.txt"
    assert chunks[0]["chunk_index"] == 0
