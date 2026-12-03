"""
RAG Tools
=========
Agent tools that work on the data built by ingest.py:

    search_documents    → semantic search in Chroma (vector DB)
    read_full_document  → full text of one PDF (for summaries)
    query_invoices      → exact sums / counts from SQLite

Run `python ingest.py` before using these tools.
"""

import sqlite3
from functools import lru_cache
from pathlib import Path

from langchain.tools import tool

from ingest import CHROMA_DIR, COLLECTION_NAME, DB_PATH, EMBEDDING_MODEL, PDF_DIR, read_pdf_text

TOP_K = 5


def tr_lower(text: str) -> str:
    """Lowercase that handles Turkish I/İ correctly: 'ÇINAR' -> 'çınar'"""
    return text.replace("I", "ı").replace("İ", "i").lower()


@lru_cache(maxsize=1)
def get_vector_store():
    """Opens the Chroma database once (lazy, so importing this module needs no API key)."""
    from langchain_chroma import Chroma
    from langchain_openai import OpenAIEmbeddings

    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=OpenAIEmbeddings(model=EMBEDDING_MODEL),
        persist_directory=str(CHROMA_DIR),
    )


@lru_cache(maxsize=1)
def known_companies() -> tuple[str, ...]:
    """All company names stored in the vector database metadata."""
    metadatas = get_vector_store().get(include=["metadatas"])["metadatas"]
    return tuple(sorted({m["company"] for m in metadatas if m.get("company")}))


def resolve_company(name: str) -> str | None:
    """Matches a partial company name to a full one: 'çınar' -> 'Çınar Medya A.Ş.'"""
    query   = tr_lower(name.strip())
    matches = [c for c in known_companies() if query in tr_lower(c)]
    return matches[0] if len(matches) == 1 else None


def unknown_company_message(name: str) -> str:
    return f"Company '{name}' not found. Known companies: {', '.join(known_companies())}"


@tool
def search_documents(query: str, company: str | None = None, doc_type: str | None = None) -> str:
    """
    Searches all indexed documents (invoices and performance reports) by meaning
    and returns the most relevant text passages with their file names.
    Use this to find information inside documents, e.g. a metric in a report.
    Do NOT use this for sums or totals of invoices; use query_invoices instead.

    Parameters:
        query    : What to search for, in natural language
        company  : Optional company name filter, partial names work (e.g. 'Çınar')
        doc_type : Optional document type filter: 'fatura' or 'rapor'

    Returns: Up to 5 passages, each with its source file name
    """
    conditions = []
    if company:
        full_name = resolve_company(company)
        if full_name is None:
            return unknown_company_message(company)
        conditions.append({"company": full_name})
    if doc_type:
        conditions.append({"doc_type": doc_type})

    if len(conditions) > 1:
        chroma_filter = {"$and": conditions}
    else:
        chroma_filter = conditions[0] if conditions else None

    results = get_vector_store().similarity_search(query, k=TOP_K, filter=chroma_filter)
    if not results:
        return "No matching documents found."

    passages = []
    for i, doc in enumerate(results, 1):
        m = doc.metadata
        passages.append(
            f"[{i}] Source: {m['source']} | {m['company']} | {m['doc_type']} | {m['month']:02d}/{m['year']}\n"
            f"{doc.page_content}"
        )
    return "\n\n".join(passages)


@tool
def read_full_document(file_name: str) -> str:
    """
    Returns the full text of one document in the pdfs/ folder.
    Use this when the whole document is needed, e.g. to summarize a report.
    Find the file name first with search_documents.

    Parameters:
        file_name: File name, e.g. 'rapor_C_2026-08_performans.pdf'

    Returns: Full document text
    """
    # Only the file name is used, so paths outside pdfs/ cannot be read
    path = PDF_DIR / Path(file_name).name
    if not path.exists():
        return f"Error: '{file_name}' not found in the pdfs folder."

    text = read_pdf_text(path)
    return text if text.strip() else "The document contains no readable text."


@tool
def query_invoices(
    company: str | None = None,
    year: int | None = None,
    month: int | None = None,
    date: str | None = None,
) -> str:
    """
    Calculates exact invoice totals from the invoice database: invoice count,
    total tax base (matrah), total VAT and grand total. Also lists the invoices.
    Use this for any question about sums, totals or counts of invoices.

    Parameters:
        company : Optional seller company name, partial names work (e.g. 'Boğaziçi')
        year    : Optional year, e.g. 2026
        month   : Optional month number 1-12, e.g. 9 for September (Eylül)
        date    : Optional exact date, 'DD.MM.YYYY' or 'YYYY-MM-DD'.
                  When the question names a specific day (e.g. '15 şubat'), use this
                  instead of year/month.

    Returns: Totals and the list of matching invoices
    """
    if not DB_PATH.exists():
        return "Error: Invoice database not found. Run 'python ingest.py' first."

    where, params = [], []
    if company:
        full_name = resolve_company(company)
        if full_name is None:
            return unknown_company_message(company)
        where.append("company = ?")
        params.append(full_name)
    if year:
        where.append("year = ?")
        params.append(year)
    if month:
        where.append("month = ?")
        params.append(month)
    if date:
        if "." in date:  # DD.MM.YYYY -> YYYY-MM-DD
            day, mon, yr = date.split(".")
            date = f"{yr}-{mon}-{day}"
        where.append("date = ?")
        params.append(date)

    where_sql = f"WHERE {' AND '.join(where)}" if where else ""

    with sqlite3.connect(DB_PATH) as conn:
        invoices = conn.execute(
            f"SELECT invoice_no, company, date, matrah, total_vat, grand_total "
            f"FROM invoices {where_sql} ORDER BY date",
            params,
        ).fetchall()

    if not invoices:
        return "No invoices match these filters."

    lines = [
        f"Invoice Count : {len(invoices)}",
        f"Total Matrah  : {sum(r[3] for r in invoices):.2f} TRY",
        f"Total VAT     : {sum(r[4] for r in invoices):.2f} TRY",
        f"Grand Total   : {sum(r[5] for r in invoices):.2f} TRY",
        "",
        "Invoices:",
    ]
    for invoice_no, company_name, inv_date, _, vat, total in invoices:
        lines.append(f"  {invoice_no} | {company_name} | {inv_date} | VAT {vat:.2f} | Total {total:.2f} TRY")
    return "\n".join(lines)


rag_tools = [search_documents, read_full_document, query_invoices]
