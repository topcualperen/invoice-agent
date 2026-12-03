"""
Sample PDF Generator
====================
Generates fictional invoices and monthly performance reports for
four companies (A, B, C, D) into the pdfs/ folder.

All data is fictional and deterministic (fixed random seed), so the
same files are produced on every run.

Also writes pdfs/manifest.json with the ground truth of every file,
which is later used by the evaluation pipeline.

Usage:
    python scripts/generate_sample_pdfs.py
"""

import json
import random
from datetime import date
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT    = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "pdfs"

# A TrueType font is needed for Turkish characters (ç, ğ, ı, ö, ş, ü).
# (regular, bold) candidates for Windows, macOS and Linux.
FONT_CANDIDATES = [
    ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf"),
    ("/Library/Fonts/Arial.ttf", "/Library/Fonts/Arial Bold.ttf"),
    ("/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
]


def register_fonts() -> None:
    for regular, bold in FONT_CANDIDATES:
        if Path(regular).exists() and Path(bold).exists():
            pdfmetrics.registerFont(TTFont("Body", regular))
            pdfmetrics.registerFont(TTFont("Body-Bold", bold))
            return
    raise SystemExit("No TrueType font found. Add your font paths to FONT_CANDIDATES.")


STYLES = {
    "title"  : ParagraphStyle("title", fontName="Body-Bold", fontSize=16, spaceAfter=10),
    "heading": ParagraphStyle("heading", fontName="Body-Bold", fontSize=12, spaceBefore=10, spaceAfter=4),
    "body"   : ParagraphStyle("body", fontName="Body", fontSize=10, leading=14),
}

MONTHS_TR = {
    1: "Ocak", 2: "Şubat", 3: "Mart", 4: "Nisan", 5: "Mayıs", 6: "Haziran",
    7: "Temmuz", 8: "Ağustos", 9: "Eylül", 10: "Ekim", 11: "Kasım", 12: "Aralık",
}

BUYER = {"name": "Örnek Holding A.Ş.", "vkn": "9998887776"}

COMPANIES = {
    "A": {
        "name"  : "Anadolu Yazılım A.Ş.",
        "vkn"   : "1234567801",
        "sector": "yazılım",
        "items" : [
            ("Yazılım lisansı (yıllık)", 18000, 60000, 20),
            ("Bakım ve destek hizmeti", 4000, 15000, 20),
            ("Bulut sunucu kiralama", 2500, 9000, 20),
            ("Danışmanlık hizmeti (saat)", 1500, 3500, 20),
        ],
        "dates" : ["2026-01-12", "2026-02-09", "2026-03-16", "2026-04-13", "2026-05-11",
                   "2026-06-15", "2026-07-13", "2026-08-10", "2026-09-14", "2026-10-12"],
    },
    "B": {
        "name"  : "Boğaziçi Lojistik Ltd. Şti.",
        "vkn"   : "2345678902",
        "sector": "lojistik",
        "items" : [
            ("Yurt içi nakliye hizmeti", 3000, 22000, 20),
            ("Depolama hizmeti (palet/ay)", 1200, 8000, 20),
            ("Gümrük müşavirliği hizmeti", 2500, 7500, 20),
            ("Ambalajlama hizmeti", 800, 4000, 20),
        ],
        "dates" : ["2026-01-20", "2026-03-05", "2026-05-18", "2026-07-07", "2026-08-21",
                   "2026-09-03", "2026-09-11", "2026-09-19", "2026-09-28", "2026-10-15"],
    },
    "C": {
        "name"  : "Çınar Medya A.Ş.",
        "vkn"   : "3456789003",
        "sector": "dijital medya",
        "items" : [
            ("Sosyal medya yönetimi (aylık)", 12000, 30000, 20),
            ("Dijital reklam kampanyası", 8000, 45000, 20),
            ("Video prodüksiyon hizmeti", 15000, 40000, 20),
            ("İçerik üretimi (adet)", 900, 2500, 20),
        ],
        "dates" : ["2026-01-30", "2026-02-27", "2026-03-31", "2026-04-30", "2026-05-29",
                   "2026-06-30", "2026-07-31", "2026-08-31", "2026-09-30", "2026-10-30"],
    },
    "D": {
        "name"  : "Defne Gıda San. ve Tic. A.Ş.",
        "vkn"   : "4567890104",
        "sector": "gıda",
        "items" : [
            ("Kuru gıda kolisi", 400, 1200, 10),
            ("Zeytinyağı (5 lt)", 650, 950, 10),
            ("Kahvaltılık ürün paketi", 300, 800, 10),
            ("Nakliye bedeli", 500, 2500, 20),
        ],
        "dates" : ["2026-01-08", "2026-02-15", "2026-02-15", "2026-02-15", "2026-04-22",
                   "2026-06-10", "2026-07-24", "2026-08-14", "2026-09-09", "2026-10-21"],
    },
}

# Months that get a performance report for every company
REPORT_MONTHS = [8, 9]


def tl(amount: float) -> str:
    """Formats a number in Turkish style: 12500.5 -> '12.500,50'"""
    return f"{amount:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def num(n: int) -> str:
    """Formats an integer with Turkish thousands separator: 61467 -> '61.467'"""
    return f"{n:,}".replace(",", ".")


def dec(x: float) -> str:
    """Formats a decimal with Turkish decimal comma: 4.8 -> '4,8'"""
    return str(x).replace(".", ",")


def fmt_date(d: date) -> str:
    return d.strftime("%d.%m.%Y")


# ---------------------------------------------------------------------------
# Invoices
# ---------------------------------------------------------------------------

def build_invoice_lines(company: dict, rng: random.Random) -> list[dict]:
    """Picks 1-4 random items with quantities and unit prices."""
    lines = []
    for name, low, high, vat_rate in rng.sample(company["items"], rng.randint(1, 4)):
        quantity   = rng.randint(1, 10) if "(adet)" in name or "kolisi" in name or "lt" in name else rng.randint(1, 3)
        unit_price = round(rng.uniform(low, high), -1)
        lines.append({
            "description": name,
            "quantity"   : quantity,
            "unit_price" : unit_price,
            "vat_rate"   : vat_rate,
            "amount"     : round(quantity * unit_price, 2),
        })
    return lines


def write_invoice(path: Path, company: dict, invoice_no: str, issue_date: date, lines: list[dict]) -> dict:
    matrah    = round(sum(l["amount"] for l in lines), 2)
    vat_by_rate: dict[int, float] = {}
    for l in lines:
        vat_by_rate[l["vat_rate"]] = vat_by_rate.get(l["vat_rate"], 0) + l["amount"] * l["vat_rate"] / 100
    vat_by_rate = {rate: round(v, 2) for rate, v in sorted(vat_by_rate.items())}
    total_vat   = round(sum(vat_by_rate.values()), 2)
    grand_total = round(matrah + total_vat, 2)
    due_date    = date.fromordinal(issue_date.toordinal() + 30)

    s = STYLES
    story = [
        Paragraph("e-FATURA", s["title"]),
        Paragraph(f"<b>Satıcı:</b> {company['name']}", s["body"]),
        Paragraph(f"VKN: {company['vkn']}", s["body"]),
        Spacer(1, 6),
        Paragraph(f"<b>Alıcı:</b> {BUYER['name']}", s["body"]),
        Paragraph(f"Alıcı VKN: {BUYER['vkn']}", s["body"]),
        Spacer(1, 6),
        Paragraph(f"Fatura No: {invoice_no}", s["body"]),
        Paragraph(f"Fatura Tarihi: {fmt_date(issue_date)}", s["body"]),
        Paragraph(f"Vade Tarihi: {fmt_date(due_date)}", s["body"]),
        Spacer(1, 12),
    ]

    table_data = [["Açıklama", "Miktar", "Birim Fiyat", "KDV %", "Tutar"]]
    for l in lines:
        table_data.append([l["description"], str(l["quantity"]), tl(l["unit_price"]),
                           f"%{l['vat_rate']}", tl(l["amount"])])
    table = Table(table_data, colWidths=[7 * cm, 2 * cm, 3 * cm, 2 * cm, 3 * cm])
    table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "Body"),
        ("FONTNAME", (0, 0), (-1, 0), "Body-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
        ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
    ]))
    story += [table, Spacer(1, 12)]

    story.append(Paragraph(f"Matrah: {tl(matrah)} TL", s["body"]))
    for rate, v in vat_by_rate.items():
        story.append(Paragraph(f"KDV (%{rate}): {tl(v)} TL", s["body"]))
    story.append(Paragraph(f"Toplam KDV: {tl(total_vat)} TL", s["body"]))
    story.append(Paragraph(f"<b>Genel Toplam: {tl(grand_total)} TL</b>", s["body"]))

    SimpleDocTemplate(str(path), pagesize=A4, title=f"Fatura {invoice_no}").build(story)

    return {
        "matrah"     : matrah,
        "vat_by_rate": {str(k): v for k, v in vat_by_rate.items()},
        "total_vat"  : total_vat,
        "grand_total": grand_total,
    }


# ---------------------------------------------------------------------------
# Performance reports
# ---------------------------------------------------------------------------

def build_report_metrics(rng: random.Random) -> dict:
    reached = rng.randint(20_000, 90_000)
    active  = int(reached * rng.uniform(0.25, 0.45))
    return {
        "reached_users"      : reached,
        "active_users"       : active,
        "new_customers"      : rng.randint(80, 600),
        "conversion_rate"    : round(rng.uniform(1.5, 6.5), 1),
        "revenue"            : round(rng.uniform(800_000, 4_000_000), -3),
        "expenses"           : round(rng.uniform(500_000, 2_500_000), -3),
        "satisfaction"       : round(rng.uniform(3.6, 4.8), 1),
        "growth_vs_prev_pct" : round(rng.uniform(-8, 18), 1),
    }


def write_report(path: Path, company: dict, month: int, m: dict) -> None:
    s          = STYLES
    month_name = MONTHS_TR[month]
    profit     = m["revenue"] - m["expenses"]
    trend      = "artış" if m["growth_vs_prev_pct"] >= 0 else "düşüş"

    sections = [
        ("1. Yönetici Özeti",
         f"{company['name']}, 2026 yılı {month_name} ayını {company['sector']} sektöründeki faaliyetleriyle "
         f"tamamlamıştır. Bu ay toplam {num(m['reached_users'])} kullanıcıya ulaşılmış, gelirler bir önceki aya göre "
         f"%{dec(abs(m['growth_vs_prev_pct']))} {trend} göstermiştir. Dönem net sonucu {tl(profit)} TL olarak "
         f"gerçekleşmiştir."),
        ("2. Kullanıcı ve Müşteri Metrikleri",
         f"{month_name} ayında ulaşılan toplam kullanıcı sayısı {num(m['reached_users'])} olmuştur. Bu kullanıcıların "
         f"{num(m['active_users'])} tanesi ay içinde en az bir kez aktif işlem yapmıştır. Ay boyunca "
         f"{m['new_customers']} yeni müşteri kazanılmış, dönüşüm oranı %{dec(m['conversion_rate'])} olarak ölçülmüştür. "
         f"Müşteri memnuniyet anketinde 5 üzerinden {dec(m['satisfaction'])} puan alınmıştır."),
        ("3. Finansal Sonuçlar",
         f"{month_name} ayı toplam geliri {tl(m['revenue'])} TL, toplam gideri {tl(m['expenses'])} TL olarak "
         f"kaydedilmiştir. Buna göre dönem net sonucu {tl(profit)} TL'dir. Giderlerin en büyük kalemini personel "
         f"ve operasyon maliyetleri oluşturmuştur."),
        ("4. Öne Çıkan Gelişmeler",
         f"Bu ay {company['sector']} alanında yeni hizmet paketleri devreye alınmış, mevcut müşterilerle yapılan "
         f"sözleşmelerin yenileme oranı yükselmiştir. Operasyon ekibi süreç iyileştirme çalışmalarına devam etmiş, "
         f"raporlama altyapısı yenilenmiştir."),
        ("5. Riskler",
         "Döviz kurlarındaki dalgalanma ve artan enerji maliyetleri önümüzdeki dönem için temel riskler olarak "
         "değerlendirilmektedir. Tahsilat sürelerinin uzaması nakit akışını olumsuz etkileyebilir."),
        ("6. Gelecek Ay Hedefleri",
         f"Gelecek ay için ulaşılan kullanıcı sayısını %10 artırmak, dönüşüm oranını %{dec(round(m['conversion_rate'] + 0.5, 1))} "
         f"seviyesine çıkarmak ve müşteri memnuniyetini {dec(min(5.0, round(m['satisfaction'] + 0.2, 1)))} puana "
         f"yükseltmek hedeflenmektedir."),
    ]

    story = [
        Paragraph(f"{company['name']}", s["title"]),
        Paragraph(f"{month_name} 2026 Aylık Performans Raporu", s["heading"]),
        Paragraph(f"Rapor Tarihi: {fmt_date(date(2026, month + 1, 5))}", s["body"]),
        Spacer(1, 8),
    ]
    for heading, text in sections:
        story += [Paragraph(heading, s["heading"]), Paragraph(text, s["body"])]

    SimpleDocTemplate(str(path), pagesize=A4,
                      title=f"{company['name']} {month_name} 2026 Performans Raporu").build(story)


# ---------------------------------------------------------------------------

def main() -> None:
    register_fonts()
    OUT_DIR.mkdir(exist_ok=True)
    rng      = random.Random(42)
    manifest = []

    for code, company in COMPANIES.items():
        for i, iso in enumerate(company["dates"], 1):
            issue_date = date.fromisoformat(iso)
            invoice_no = f"FTR-{code}-2026-{i:03d}"
            file_name  = f"fatura_{invoice_no}.pdf"
            lines      = build_invoice_lines(company, rng)
            totals     = write_invoice(OUT_DIR / file_name, company, invoice_no, issue_date, lines)
            manifest.append({
                "file"        : file_name,
                "doc_type"    : "fatura",
                "company_code": code,
                "company"     : company["name"],
                "invoice_no"  : invoice_no,
                "date"        : iso,
                "lines"       : lines,
                **totals,
            })

        for month in REPORT_MONTHS:
            metrics   = build_report_metrics(rng)
            file_name = f"rapor_{code}_2026-{month:02d}_performans.pdf"
            write_report(OUT_DIR / file_name, company, month, metrics)
            manifest.append({
                "file"        : file_name,
                "doc_type"    : "rapor",
                "company_code": code,
                "company"     : company["name"],
                "month"       : month,
                "metrics"     : metrics,
            })

    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    invoices = sum(1 for m in manifest if m["doc_type"] == "fatura")
    reports  = len(manifest) - invoices
    print(f"{invoices} invoices and {reports} reports written to {OUT_DIR}")


if __name__ == "__main__":
    main()
