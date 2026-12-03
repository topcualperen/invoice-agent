"""
Unit Tests — RAG Pipeline (ingest.py, rag_tools.py)
===================================================

No OpenAI requests and no real Chroma database: the vector store is replaced
by a fake one, and SQLite tests use a temporary database.

Running the tests:
    pytest tests/test_rag.py -v
"""

import pytest
from langchain_core.documents import Document

import ingest
import rag_tools
from ingest import (
    build_invoice_db,
    extract_invoice_fields,
    extract_metadata,
    parse_tr_number,
    split_documents,
)
from rag_tools import query_invoices, read_full_document, search_documents, tr_lower

COMPANIES = ("Anadolu Yazılım A.Ş.", "Boğaziçi Lojistik Ltd. Şti.", "Çınar Medya A.Ş.", "Defne Gıda San. ve Tic. A.Ş.")

INVOICE_TEXT = """e-FATURA
Satıcı: Defne Gıda San. ve Tic. A.Ş.
VKN: 4567890104
Alıcı: Örnek Holding A.Ş.
Alıcı VKN: 9998887776
Fatura No: FTR-D-2026-002
Fatura Tarihi: 15.02.2026
Vade Tarihi: 17.03.2026
Açıklama Miktar Birim Fiyat KDV % Tutar
Kahvaltılık ürün paketi 2 770,00 %10 1.540,00
Nakliye bedeli 1 1.000,00 %20 1.000,00
Matrah: 2.540,00 TL
KDV (%10): 154,00 TL
KDV (%20): 200,00 TL
Toplam KDV: 354,00 TL
Genel Toplam: 2.894,00 TL"""

REPORT_TEXT = """Çınar Medya A.Ş.
Ağustos 2026 Aylık Performans Raporu
Rapor Tarihi: 05.09.2026
1. Yönetici Özeti
Çınar Medya A.Ş., 2026 yılı Ağustos ayını dijital medya sektöründeki faaliyetleriyle tamamlamıştır.
Bu ay toplam 61.467 kullanıcıya ulaşılmış, gelirler bir önceki aya göre %8,8 artış göstermiştir."""


@pytest.fixture
def known_companies(monkeypatch):
    """Replaces the Chroma lookup of company names with a fixed list."""
    monkeypatch.setattr(rag_tools, "known_companies", lambda: COMPANIES)


# ---------------------------------------------------------------------------
# ingest.py
# ---------------------------------------------------------------------------

class TestParseTurkishNumber:

    def test_thousands_and_decimals(self):
        assert parse_tr_number("12.500,50") == 12500.5

    def test_millions(self):
        assert parse_tr_number("1.805.000,00") == 1805000.0

    def test_no_separators(self):
        assert parse_tr_number("154,00") == 154.0


class TestExtractMetadata:

    def test_invoice(self):
        m = extract_metadata(INVOICE_TEXT, "fatura.pdf")
        assert m["doc_type"] == "fatura"
        assert m["company"] == "Defne Gıda San. ve Tic. A.Ş."
        assert m["date"] == "2026-02-15"
        assert (m["year"], m["month"]) == (2026, 2)
        assert m["source"] == "fatura.pdf"

    def test_report(self):
        m = extract_metadata(REPORT_TEXT, "rapor.pdf")
        assert m["doc_type"] == "rapor"
        assert m["company"] == "Çınar Medya A.Ş."
        assert (m["year"], m["month"]) == (2026, 8)

    def test_unknown_document(self):
        m = extract_metadata("Toplantı notları, gündem maddeleri.", "not.pdf")
        assert m["doc_type"] == "diger"
        assert m["company"] == ""

    def test_metadata_values_are_chroma_compatible(self):
        """Chroma only accepts str / int / float / bool metadata values."""
        for text in (INVOICE_TEXT, REPORT_TEXT, "boş"):
            for value in extract_metadata(text, "x.pdf").values():
                assert isinstance(value, (str, int, float, bool))


class TestExtractInvoiceFields:

    def test_all_fields(self):
        f = extract_invoice_fields(INVOICE_TEXT)
        assert f["invoice_no"] == "FTR-D-2026-002"
        assert f["matrah"] == 2540.0
        assert f["total_vat"] == 354.0
        assert f["grand_total"] == 2894.0

    def test_seller_vkn_not_buyer_vkn(self):
        assert extract_invoice_fields(INVOICE_TEXT)["vkn"] == "4567890104"

    def test_vat_summed_when_total_line_missing(self):
        """Without a 'Toplam KDV' line, the per-rate VAT lines are added up."""
        text = INVOICE_TEXT.replace("Toplam KDV: 354,00 TL\n", "")
        assert extract_invoice_fields(text)["total_vat"] == 354.0

    def test_missing_fields_are_none(self):
        f = extract_invoice_fields("Fatura No: X-1")
        assert f["invoice_no"] == "X-1"
        assert f["matrah"] is None
        assert f["total_vat"] is None
        assert f["grand_total"] is None


class TestSplitDocuments:

    def test_chunks_keep_metadata_and_size(self):
        docs = [
            Document(page_content=REPORT_TEXT * 3, metadata=extract_metadata(REPORT_TEXT, "rapor.pdf")),
            Document(page_content=INVOICE_TEXT, metadata=extract_metadata(INVOICE_TEXT, "fatura.pdf")),
        ]
        chunks = split_documents(docs)

        assert len(chunks) > len(docs)
        for chunk in chunks:
            assert len(chunk.page_content) <= ingest.CHUNK_SIZE
            assert chunk.metadata["source"] in ("rapor.pdf", "fatura.pdf")

    def test_chunk_index_restarts_per_document(self):
        docs = [
            Document(page_content=REPORT_TEXT * 3, metadata={"source": "a.pdf"}),
            Document(page_content=REPORT_TEXT * 3, metadata={"source": "b.pdf"}),
        ]
        chunks = split_documents(docs)
        for source in ("a.pdf", "b.pdf"):
            indexes = [c.metadata["chunk_index"] for c in chunks if c.metadata["source"] == source]
            assert indexes == list(range(len(indexes)))

    def test_documents_are_not_mixed(self):
        """A chunk never contains text from two different documents."""
        docs = [
            Document(page_content="AAAA " * 100, metadata={"source": "a.pdf"}),
            Document(page_content="BBBB " * 100, metadata={"source": "b.pdf"}),
        ]
        for chunk in split_documents(docs):
            assert not ("AAAA" in chunk.page_content and "BBBB" in chunk.page_content)


# ---------------------------------------------------------------------------
# rag_tools.py — company names
# ---------------------------------------------------------------------------

class TestCompanyNames:

    def test_turkish_lowercase(self):
        assert tr_lower("ÇINAR") == "çınar"
        assert tr_lower("İSTANBUL") == "istanbul"

    @pytest.mark.parametrize("name, expected", [
        ("Çınar", "Çınar Medya A.Ş."),
        ("ÇINAR", "Çınar Medya A.Ş."),
        ("boğaziçi lojistik", "Boğaziçi Lojistik Ltd. Şti."),
        ("Defne Gıda", "Defne Gıda San. ve Tic. A.Ş."),
    ])
    def test_partial_names_resolve(self, known_companies, name, expected):
        assert rag_tools.resolve_company(name) == expected

    def test_unknown_company(self, known_companies):
        assert rag_tools.resolve_company("XYZ Holding") is None

    def test_ambiguous_name_is_not_guessed(self, known_companies):
        """'A.Ş.' matches several companies, so no single company is picked."""
        assert rag_tools.resolve_company("A.Ş.") is None


# ---------------------------------------------------------------------------
# rag_tools.py — query_invoices (temporary SQLite database)
# ---------------------------------------------------------------------------

def invoice_doc(source, company, iso_date, matrah, vat, total):
    """A minimal invoice Document; amounts are given in Turkish format."""
    year, month, day = iso_date.split("-")
    text = (f"Satıcı: {company}\nVKN: 1234567890\nFatura No: {source}\n"
            f"Fatura Tarihi: {day}.{month}.{year}\n"
            f"Matrah: {matrah}\nToplam KDV: {vat}\nGenel Toplam: {total}")
    return Document(page_content=text, metadata=extract_metadata(text, f"{source}.pdf"))


@pytest.fixture
def invoice_db(tmp_path, monkeypatch, known_companies):
    """Builds a small invoice table with ingest.build_invoice_db."""
    db_path = tmp_path / "invoices.db"
    monkeypatch.setattr(ingest, "DB_PATH", db_path)
    monkeypatch.setattr(rag_tools, "DB_PATH", db_path)

    docs = [
        invoice_doc("FTR-B-1", "Boğaziçi Lojistik Ltd. Şti.", "2026-09-03", "1.000,00", "200,00", "1.200,00"),
        invoice_doc("FTR-B-2", "Boğaziçi Lojistik Ltd. Şti.", "2026-09-20", "2.000,00", "400,00", "2.400,00"),
        invoice_doc("FTR-B-3", "Boğaziçi Lojistik Ltd. Şti.", "2026-10-01", "5.000,00", "1.000,00", "6.000,00"),
        invoice_doc("FTR-D-1", "Defne Gıda San. ve Tic. A.Ş.", "2026-02-15", "1.540,00", "154,00", "1.694,00"),
        invoice_doc("FTR-D-2", "Defne Gıda San. ve Tic. A.Ş.", "2026-02-20", "3.000,00", "300,00", "3.300,00"),
        Document(page_content=REPORT_TEXT, metadata=extract_metadata(REPORT_TEXT, "rapor.pdf")),
    ]
    assert build_invoice_db(docs) == 5  # the report is not an invoice
    return db_path


class TestQueryInvoices:

    def test_company_and_month(self, invoice_db):
        result = query_invoices.invoke({"company": "Boğaziçi", "month": 9})
        assert "Invoice Count : 2" in result
        assert "Total Matrah  : 3000.00" in result
        assert "Total VAT     : 600.00" in result
        assert "Grand Total   : 3600.00" in result

    def test_exact_date_turkish_format(self, invoice_db):
        result = query_invoices.invoke({"company": "defne", "date": "15.02.2026"})
        assert "Invoice Count : 1" in result
        assert "Total VAT     : 154.00" in result

    def test_exact_date_iso_format(self, invoice_db):
        result = query_invoices.invoke({"company": "defne", "date": "2026-02-15"})
        assert "Invoice Count : 1" in result

    def test_date_differs_from_month(self, invoice_db):
        """Same month, different day: a date filter must not return the whole month."""
        month  = query_invoices.invoke({"company": "Defne", "month": 2})
        day    = query_invoices.invoke({"company": "Defne", "date": "15.02.2026"})
        assert "Invoice Count : 2" in month
        assert "Invoice Count : 1" in day

    def test_all_companies(self, invoice_db):
        result = query_invoices.invoke({"year": 2026})
        assert "Invoice Count : 5" in result

    def test_lists_invoices(self, invoice_db):
        result = query_invoices.invoke({"company": "Boğaziçi", "month": 9})
        assert "FTR-B-1" in result and "FTR-B-2" in result
        assert "FTR-B-3" not in result

    def test_no_match(self, invoice_db):
        assert "No invoices match" in query_invoices.invoke({"company": "Boğaziçi", "month": 1})

    def test_unknown_company(self, invoice_db):
        result = query_invoices.invoke({"company": "XYZ"})
        assert "not found" in result
        assert "Çınar Medya A.Ş." in result  # known companies are listed

    def test_missing_database(self, tmp_path, monkeypatch):
        monkeypatch.setattr(rag_tools, "DB_PATH", tmp_path / "missing.db")
        assert "ingest.py" in query_invoices.invoke({})


# ---------------------------------------------------------------------------
# rag_tools.py — read_full_document
# ---------------------------------------------------------------------------

class TestReadFullDocument:

    @pytest.fixture
    def pdf_dir(self, tmp_path, monkeypatch):
        folder = tmp_path / "pdfs"
        folder.mkdir()
        (folder / "rapor.pdf").write_bytes(b"fake")
        (tmp_path / "secret.pdf").write_bytes(b"fake")
        monkeypatch.setattr(rag_tools, "PDF_DIR", folder)
        monkeypatch.setattr(rag_tools, "read_pdf_text", lambda path: f"text of {path.name}")
        return folder

    def test_reads_document(self, pdf_dir):
        assert read_full_document.invoke({"file_name": "rapor.pdf"}) == "text of rapor.pdf"

    def test_missing_file(self, pdf_dir):
        assert "not found" in read_full_document.invoke({"file_name": "yok.pdf"})

    @pytest.mark.parametrize("path", ["../secret.pdf", "..\\secret.pdf", "/etc/passwd"])
    def test_cannot_read_outside_pdf_folder(self, pdf_dir, path):
        assert "not found" in read_full_document.invoke({"file_name": path})


# ---------------------------------------------------------------------------
# rag_tools.py — search_documents (fake vector store)
# ---------------------------------------------------------------------------

class FakeVectorStore:
    """Records the search call and returns fixed results."""

    def __init__(self, results):
        self.results = results
        self.calls   = []

    def similarity_search(self, query, k, filter=None):
        self.calls.append({"query": query, "k": k, "filter": filter})
        return self.results


@pytest.fixture
def fake_store(monkeypatch, known_companies):
    meta  = {"source": "rapor_C_2026-08_performans.pdf", "company": "Çınar Medya A.Ş.",
             "doc_type": "rapor", "year": 2026, "month": 8}
    store = FakeVectorStore([Document(page_content="Bu ay toplam 61.467 kullanıcıya ulaşılmış.", metadata=meta)])
    monkeypatch.setattr(rag_tools, "get_vector_store", lambda: store)
    return store


class TestSearchDocuments:

    def test_no_filter(self, fake_store):
        search_documents.invoke({"query": "kullanıcı sayısı"})
        assert fake_store.calls[0]["filter"] is None
        assert fake_store.calls[0]["k"] == rag_tools.TOP_K

    def test_single_filter(self, fake_store):
        search_documents.invoke({"query": "kullanıcı", "doc_type": "rapor"})
        assert fake_store.calls[0]["filter"] == {"doc_type": "rapor"}

    def test_company_and_type_filter(self, fake_store):
        search_documents.invoke({"query": "kullanıcı", "company": "ÇINAR", "doc_type": "rapor"})
        assert fake_store.calls[0]["filter"] == {
            "$and": [{"company": "Çınar Medya A.Ş."}, {"doc_type": "rapor"}]
        }

    def test_result_contains_source_and_text(self, fake_store):
        result = search_documents.invoke({"query": "kullanıcı"})
        assert "Source: rapor_C_2026-08_performans.pdf" in result
        assert "08/2026" in result
        assert "61.467" in result

    def test_unknown_company_skips_search(self, fake_store):
        result = search_documents.invoke({"query": "kullanıcı", "company": "XYZ"})
        assert "not found" in result
        assert fake_store.calls == []

    def test_no_results(self, fake_store):
        fake_store.results = []
        assert "No matching documents" in search_documents.invoke({"query": "x"})
