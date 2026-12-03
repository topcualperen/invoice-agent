"""
Document Ingestion (RAG Indexing)
=================================
Reads every PDF in pdfs/, attaches metadata, splits the text into chunks,
embeds the chunks and stores them in a persistent Chroma vector database.
Invoice amounts are also written to a SQLite table for exact aggregations
(sums, counts), which vector search cannot do reliably.

Pipeline:
    PDF → text → metadata → chunks (300 / 50 overlap) → embeddings → Chroma
                          → invoice fields (regex)                → SQLite

Run once, and again whenever PDFs are added or changed:
    python ingest.py             # build the vector database and invoice table
    python ingest.py --dry-run   # skip embedding / API call, build only the invoice table
"""

import argparse
import re
import sqlite3
from pathlib import Path

import pdfplumber
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

ROOT            = Path(__file__).resolve().parent
PDF_DIR         = ROOT / "pdfs"
CHROMA_DIR      = ROOT / "chroma_db"
DB_PATH         = ROOT / "invoices.db"
COLLECTION_NAME = "documents"
EMBEDDING_MODEL = "text-embedding-3-small"

CHUNK_SIZE    = 300
CHUNK_OVERLAP = 50

MONTHS_TR = {
    "ocak": 1, "şubat": 2, "mart": 3, "nisan": 4, "mayıs": 5, "haziran": 6,
    "temmuz": 7, "ağustos": 8, "eylül": 9, "ekim": 10, "kasım": 11, "aralık": 12,
}


def read_pdf_text(path: Path) -> str:
    """Extracts the text of all pages of a PDF."""
    with pdfplumber.open(path) as pdf:
        return "\n".join(page.extract_text() or "" for page in pdf.pages)


def extract_metadata(text: str, file_name: str) -> dict:
    """
    Detects document type, company and date from the document text.
    Chroma only accepts str / int / float / bool values.
    """
    metadata = {"source": file_name, "doc_type": "diger", "company": "", "year": 0, "month": 0}

    if re.search(r"fatura no", text, re.IGNORECASE):
        metadata["doc_type"] = "fatura"

        seller = re.search(r"Satıcı:\s*(.+)", text)
        if seller:
            metadata["company"] = seller.group(1).strip()

        invoice_date = re.search(r"Fatura Tarihi:\s*(\d{2})[./](\d{2})[./](\d{4})", text)
        if invoice_date:
            day, month, year = invoice_date.groups()
            metadata["date"]  = f"{year}-{month}-{day}"
            metadata["year"]  = int(year)
            metadata["month"] = int(month)

    elif re.search(r"performans raporu", text, re.IGNORECASE):
        metadata["doc_type"] = "rapor"

        # The first line of a report is the company name
        metadata["company"] = text.strip().splitlines()[0].strip()

        period = re.search(r"(\w+)\s+(\d{4})\s+Aylık Performans Raporu", text)
        if period:
            month_name, year = period.groups()
            metadata["year"]  = int(year)
            metadata["month"] = MONTHS_TR.get(month_name.lower(), 0)

    return metadata


def load_documents() -> list[Document]:
    """Reads every PDF in PDF_DIR into a Document with metadata."""
    documents = []
    for path in sorted(PDF_DIR.glob("*.pdf")):
        text = read_pdf_text(path)
        if not text.strip():
            print(f"  Skipped (no text, maybe a scanned PDF): {path.name}")
            continue
        documents.append(Document(page_content=text, metadata=extract_metadata(text, path.name)))
    return documents


def split_documents(documents: list[Document]) -> list[Document]:
    """Splits documents into chunks; every chunk keeps its document's metadata."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks   = splitter.split_documents(documents)

    # Number the chunks inside each document (used for stable ids)
    counters: dict[str, int] = {}
    for chunk in chunks:
        source = chunk.metadata["source"]
        chunk.metadata["chunk_index"] = counters.get(source, 0)
        counters[source] = chunk.metadata["chunk_index"] + 1
    return chunks


def build_vector_store(chunks: list[Document]) -> None:
    """Embeds the chunks and writes them to Chroma (rebuilds the collection)."""
    from langchain_chroma import Chroma
    from langchain_openai import OpenAIEmbeddings

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=OpenAIEmbeddings(model=EMBEDDING_MODEL),
        persist_directory=str(CHROMA_DIR),
    )
    vector_store.reset_collection()

    ids = [f"{c.metadata['source']}::{c.metadata['chunk_index']}" for c in chunks]
    vector_store.add_documents(chunks, ids=ids)


def parse_tr_number(value: str) -> float:
    """Converts a Turkish formatted number to float: '12.500,50' -> 12500.5"""
    return float(value.replace(".", "").replace(",", "."))


def extract_invoice_fields(text: str) -> dict:
    """
    Extracts invoice number, seller tax ID and amounts from invoice text.
    Missing fields are returned as None.
    """
    def find(pattern: str) -> str | None:
        match = re.search(pattern, text, re.IGNORECASE)
        return match.group(1) if match else None

    matrah      = find(r"Matrah:\s*([\d.,]+)")
    total_vat   = find(r"Toplam KDV:\s*([\d.,]+)")
    grand_total = find(r"Genel Toplam:\s*([\d.,]+)")

    # No "Toplam KDV" line → sum the per-rate lines, e.g. "KDV (%10): 154,00"
    if total_vat is None:
        rate_lines = re.findall(r"KDV\s*\(%\d+\):\s*([\d.,]+)", text, re.IGNORECASE)
        vat_value  = sum(parse_tr_number(v) for v in rate_lines) if rate_lines else None
    else:
        vat_value = parse_tr_number(total_vat)

    return {
        "invoice_no" : find(r"Fatura No:\s*([A-Z0-9\-]+)"),
        "vkn"        : find(r"(?<!Alıcı )VKN:\s*(\d{10,11})"),
        "matrah"     : parse_tr_number(matrah) if matrah else None,
        "total_vat"  : vat_value,
        "grand_total": parse_tr_number(grand_total) if grand_total else None,
    }


def build_invoice_db(documents: list[Document]) -> int:
    """Writes one row per invoice to SQLite (rebuilds the table). Returns the row count."""
    rows = []
    for doc in documents:
        if doc.metadata["doc_type"] != "fatura":
            continue
        fields = extract_invoice_fields(doc.page_content)
        rows.append((
            doc.metadata["source"],
            fields["invoice_no"],
            doc.metadata["company"],
            fields["vkn"],
            doc.metadata.get("date"),
            doc.metadata["year"],
            doc.metadata["month"],
            fields["matrah"],
            fields["total_vat"],
            fields["grand_total"],
        ))

    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("DROP TABLE IF EXISTS invoices")
        conn.execute("""
            CREATE TABLE invoices (
                source      TEXT PRIMARY KEY,   -- PDF file name
                invoice_no  TEXT,
                company     TEXT,               -- seller name
                vkn         TEXT,               -- seller tax ID
                date        TEXT,               -- YYYY-MM-DD
                year        INTEGER,
                month       INTEGER,
                matrah      REAL,               -- amount excluding VAT (TRY)
                total_vat   REAL,               -- VAT amount (TRY)
                grand_total REAL                -- amount including VAT (TRY)
            )
        """)
        conn.executemany("INSERT INTO invoices VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Index the PDFs in pdfs/ into Chroma and SQLite.")
    parser.add_argument("--dry-run", action="store_true", help="Skip embedding; build only the invoice table.")
    args = parser.parse_args()

    print(f"Reading PDFs from {PDF_DIR} ...")
    documents = load_documents()
    chunks    = split_documents(documents)

    by_type: dict[str, int] = {}
    for doc in documents:
        by_type[doc.metadata["doc_type"]] = by_type.get(doc.metadata["doc_type"], 0) + 1
    print(f"  {len(documents)} documents {by_type} → {len(chunks)} chunks")

    invoice_count = build_invoice_db(documents)
    print(f"  {invoice_count} invoices written to {DB_PATH}")

    if args.dry_run:
        sample = next(c for c in chunks if c.metadata["doc_type"] == "rapor")
        print("\nSample chunk:")
        print(f"  metadata: {sample.metadata}")
        print(f"  text    : {sample.page_content!r}")
        return

    print(f"Embedding with {EMBEDDING_MODEL} and writing to {CHROMA_DIR} ...")
    build_vector_store(chunks)
    print("Done.")


if __name__ == "__main__":
    main()
