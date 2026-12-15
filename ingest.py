import os
import re
import pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter


def is_table_of_contents(text: str) -> bool:
    """
    Detects Table of Contents / List of Figures pages (both '.....' and '. . . .' formats,
    or pages dominated by numbered section lines ending in page numbers).
    """
    if "table of contents" in text.lower() or "list of figures" in text.lower() or "list of tables" in text.lower():
        return True

    # Matches 4+ consecutive dots OR spaced dots like '. . . .'
    dot_leader_lines = len(re.findall(r"(?:\.\s*){5,}", text))
    if dot_leader_lines >= 3:
        return True

    # Matches lines like "1.6 Problem Statement 4" or "5.1 Introduction 22"
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    toc_style_lines = sum(1 for line in lines if re.match(r"^\d+(\.\d+)*\s+.+\s+\d{1,3}$", line))
    return len(lines) > 5 and (toc_style_lines / len(lines)) > 0.45

def extract_and_chunk_pdf(pdf_path: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> list[dict]:
    """
    Reads a PDF page-by-page, skips blank or TOC pages, attaches file/page metadata,
    and splits each page into overlapping chunks.
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found at: {pdf_path}")

    file_name = os.path.basename(pdf_path)
    doc = pymupdf.open(pdf_path)

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    all_chunks = []

    for page_index in range(len(doc)):
        page = doc[page_index]
        raw_text = page.get_text("text").strip()

        if not raw_text or is_table_of_contents(raw_text):
            continue

        page_number = page_index + 1
        page_chunks = text_splitter.split_text(raw_text)

        for chunk_idx, chunk_text in enumerate(page_chunks):
            all_chunks.append({
                "id": f"{file_name}_p{page_number}_c{chunk_idx}",
                "text": chunk_text,
                "metadata": {
                    "source": file_name,
                    "page": page_number,
                    "chunk_index": chunk_idx
                }
            })

    doc.close()
    return all_chunks


if __name__ == "__main__":
    sample_file = os.path.join("sample_docs", "Sample.pdf")
    if os.path.exists(sample_file):
        chunks = extract_and_chunk_pdf(sample_file)
        print(f"Successfully created {len(chunks)} chunks from '{sample_file}'.")