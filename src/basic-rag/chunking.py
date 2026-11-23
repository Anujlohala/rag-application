import re


def chunk_documents(documents):
    """Split documents at blank lines, keeping one paragraph per chunk."""
    chunks = []

    for document in documents:
        paragraphs = re.split(r"\n\s*\n", document["content"])
        paragraph_number = 0

        for paragraph in paragraphs:
            paragraph = paragraph.strip()
            if not paragraph:
                continue

            paragraph_number += 1
            chunks.append({
                "source": document["source"],
                "paragraph_number": paragraph_number,
                "content": paragraph,
            })

    return chunks
