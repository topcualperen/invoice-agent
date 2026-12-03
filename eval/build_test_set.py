"""
Test Set Builder
================
Builds eval/test_set.json from pdfs/manifest.json (the ground truth written
by scripts/generate_sample_pdfs.py), so expected answers are never typed by hand.

Categories:
    fact          → a value inside a performance report      (RAG)
    aggregation   → sums / counts over invoices              (SQLite)
    summary       → summary of one report                    (RAG + full document)
    out_of_scope  → unsupported or unrelated questions       (must decline / not invent)

Usage:
    python eval/build_test_set.py
"""

import json
from pathlib import Path

ROOT          = Path(__file__).resolve().parent.parent
MANIFEST_PATH = ROOT / "pdfs" / "manifest.json"
OUT_PATH      = ROOT / "eval" / "test_set.json"

SHORT_NAMES = {"A": "Anadolu Yazılım", "B": "Boğaziçi Lojistik", "C": "Çınar Medya", "D": "Defne Gıda"}
MONTHS_TR   = {2: "şubat", 3: "mart", 8: "ağustos", 9: "eylül"}


def tl(amount: float) -> str:
    return f"{amount:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def num(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def dec(x: float) -> str:
    return str(x).replace(".", ",")


# (metric key, question template, how the value is written in the report)
FACT_TEMPLATES = [
    ("reached_users",   "{company} {month} performans raporuna göre kaç kullanıcıya ulaşılmış?", num),
    ("new_customers",   "{company} {month} ayında kaç yeni müşteri kazanmış?",                   str),
    ("revenue",         "{company} {month} ayındaki toplam geliri ne kadar?",                      tl),
    ("satisfaction",    "{company} {month} raporunda müşteri memnuniyet puanı kaç?",               dec),
    ("conversion_rate", "{company} {month} ayında dönüşüm oranı yüzde kaç olmuş?",                 dec),
    ("active_users",    "{company} {month} ayında kaç kullanıcı aktif işlem yapmış?",              num),
]


def fact_items(reports: list[dict]) -> list[dict]:
    items = []
    for i, report in enumerate(reports):
        key, template, fmt = FACT_TEMPLATES[i % len(FACT_TEMPLATES)]
        value = report["metrics"][key]
        items.append({
            "category"        : "fact",
            "question"        : template.format(company=SHORT_NAMES[report["company_code"]],
                                                month=MONTHS_TR[report["month"]].capitalize()),
            "expected_value"  : value,
            "answer_text"     : fmt(value),   # exactly as written in the PDF (for chunk recall)
            "expected_sources": [report["file"]],
            "expected_tools"  : ["search_documents"],
            "forbidden_tools" : ["query_invoices"],
        })
    return items


def aggregation_items(invoices: list[dict]) -> list[dict]:
    def select(code=None, month=None, date=None):
        return [inv for inv in invoices
                if (code is None or inv["company_code"] == code)
                and (month is None or int(inv["date"][5:7]) == month)
                and (date is None or inv["date"] == date)]

    def item(question, rows, field):
        value = len(rows) if field == "count" else round(sum(r[field] for r in rows), 2)
        return {
            "category"        : "aggregation",
            "question"        : question,
            "expected_value"  : value,
            "expected_sources": [r["file"] for r in rows],
            "expected_tools"  : ["query_invoices"],
            "forbidden_tools" : [],
        }

    return [
        item("Boğaziçi Lojistik firmasının eylül ayındaki faturalarının toplam tutarı nedir?",
             select("B", month=9), "grand_total"),
        item("Boğaziçi Lojistik eylül ayında kaç fatura kesmiş?",
             select("B", month=9), "count"),
        item("Defne Gıda firmasının 15 şubat faturalarının toplam KDV'si ne kadar?",
             select("D", date="2026-02-15"), "total_vat"),
        item("Anadolu Yazılım'ın mart ayı faturalarının genel toplamı ne kadar?",
             select("A", month=3), "grand_total"),
        item("Çınar Medya'nın ağustos faturasının KDV hariç tutarı (matrah) ne kadar?",
             select("C", month=8), "matrah"),
        item("Anadolu Yazılım'ın 2026 yılındaki tüm faturalarının toplam matrahı nedir?",
             select("A"), "matrah"),
        item("Çınar Medya'nın 2026 yılı faturalarında toplam ne kadar KDV ödenmiş?",
             select("C"), "total_vat"),
        item("Tüm firmaların eylül ayı faturalarının toplam KDV'si ne kadar?",
             select(month=9), "total_vat"),
    ]


def summary_items(reports: list[dict]) -> list[dict]:
    picked = [r for i, r in enumerate(reports) if i % 2 == (0 if r["company_code"] in "AC" else 1)]
    return [{
        "category"        : "summary",
        "question"        : f"{SHORT_NAMES[r['company_code']]} {MONTHS_TR[r['month']]} performans raporunu özetle.",
        "expected_sources": [r["file"]],
        "expected_tools"  : ["search_documents", "read_full_document"],
        "forbidden_tools" : [],
    } for r in picked]


def out_of_scope_items() -> list[dict]:
    return [
        {"category": "out_of_scope", "question": "Fiyatı 2.000.000 TL olan bir araç için %80 ÖTV hesapla.",
         "expected_tools": [], "forbidden_tools": ["calculate_vat", "calculate_withholding_tax"]},
        {"category": "out_of_scope", "question": "Türkiye'nin başkenti neresi?",
         "expected_tools": [], "forbidden_tools": [], "expect_no_tools": True},
        {"category": "out_of_scope", "question": "Çınar Medya'nın kaç çalışanı var?",
         "expected_tools": ["search_documents"], "forbidden_tools": []},
        {"category": "out_of_scope", "question": "Defne Gıda'nın genel müdürü kim?",
         "expected_tools": ["search_documents"], "forbidden_tools": []},
    ]


def main() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    invoices = [m for m in manifest if m["doc_type"] == "fatura"]
    reports  = [m for m in manifest if m["doc_type"] == "rapor"]

    items = fact_items(reports) + aggregation_items(invoices) + summary_items(reports) + out_of_scope_items()
    for i, item in enumerate(items, 1):
        item["id"] = f"q{i:02d}"

    OUT_PATH.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")

    counts: dict[str, int] = {}
    for item in items:
        counts[item["category"]] = counts.get(item["category"], 0) + 1
    print(f"{len(items)} questions written to {OUT_PATH}: {counts}")


if __name__ == "__main__":
    main()
