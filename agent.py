"""
Turkish E-Invoice Analysis Agent
================================
Extracts data from PDF invoices using LangChain + LangGraph,
calculates VAT/withholding tax, and performs queries in Turkish natural language.
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.tools import tool
from langgraph.prebuilt import create_react_agent
import pdfplumber
import re

load_dotenv()

@tool
def read_invoice_pdf(file_path: str) -> str:
    """
    Reads the PDF invoice at the given path and returns the raw text.
    Example: read_invoice_pdf('data/sample_invoices/invoice1.pdf')
    """
    try:
        with pdfplumber.open(file_path) as pdf:
            text = ""
            for page in pdf.pages:
                text += page.extract_text() or ""
            if not text.strip():
                return "PDF could not be read or does not contain text."
            return text
    except FileNotFoundError:
        return f"Error: '{file_path}' not found."
    except Exception as e:
        return f"PDF reading error: {str(e)}"
    

@tool
def calculate_vat(net_amount: float, vat_rate: float = 20.0) -> str:
    """
    Calculates VAT and total amount based on the net amount.
    The standard VAT rate in Turkey is 20% (as of 2024).

    Parameters:
        net_amount : Amount excluding VAT (TRY)
        vat_rate   : VAT rate in percentage (default: 20.0)

    Returns: Explanation of VAT amount and total
    """
    if net_amount <= 0:
        return "Error: Net amount must be greater than zero."
    if vat_rate < 0 or vat_rate > 100:
        return "Error: VAT rate must be between 0 and 100."

    vat_amount = round(net_amount * vat_rate / 100, 2)
    total      = round(net_amount + vat_amount, 2)

    return (
        f"Net Amount : {net_amount:.2f} TRY\n"
        f"VAT Rate   : %{vat_rate}\n"
        f"VAT Amount : {vat_amount:.2f} TRY\n"
        f"Total      : {total:.2f} TRY"
    )


@tool
def calculate_withholding_tax(gross_amount: float, withholding_rate: float = 20.0) -> str:
    """
    Calculates withholding tax (income tax deduction) for freelance receipts.
    In Turkey, the common withholding rate is 20%.

    Parameters:
        gross_amount      : Gross payment amount (TRY)
        withholding_rate  : Withholding rate in percentage (default: 20.0)

    Returns: Withholding deduction and net payment explanation
    """
    if gross_amount <= 0:
        return "Error: Gross amount must be greater than zero."

    withholding_amount = round(gross_amount * withholding_rate / 100, 2)
    net_payment        = round(gross_amount - withholding_amount, 2)

    return (
        f"Gross Amount       : {gross_amount:.2f} TRY\n"
        f"Withholding Rate   : %{withholding_rate}\n"
        f"Withholding Amount : {withholding_amount:.2f} TRY\n"
        f"Net Payment        : {net_payment:.2f} TRY"
    )


@tool
def extract_amounts_from_invoice(invoice_text: str) -> str:
    """
    Extracts amounts (net, VAT, total) from invoice text using regex.
    Provide the output of read_invoice_pdf to this tool.

    Parameters:
        invoice_text: Raw text read from the PDF

    Returns: List of detected amounts
    """
    # Flexible regex patterns for different invoice formats
    patterns = {
        "Tax Base / Net Amount": r"(?:matrah|net tutar|ara toplam)[^\d]*(\d[\d.,]+)",
        "VAT Amount"           : r"(?:kdv tutarı|k\.d\.v|kdv)\s*(?:\([^)]*\))?\s*[:\s]+(\d[\d.,]+)",
        "Grand Total"          : r"(?:genel toplam|toplam tutar|ödenecek tutar)[^\d]*(\d[\d.,]+)",
    }

    results = []
    text_lower = invoice_text.lower()

    for label, pattern in patterns.items():
        match = re.search(pattern, text_lower)
        if match:
            results.append(f"{label}: {match.group(1)} TRY")

    if not results:
        return "No standard amount format found in the invoice text. Please enter the amounts manually."

    return "\n".join(results)


@tool
def extract_invoice_metadata(invoice_text: str) -> str:
    """
    Extracts invoice number, date, and company tax ID from invoice text.

    Parameters:
        invoice_text: Raw text read from the PDF

    Returns: Invoice metadata
    """
    text_lower = invoice_text.lower()
    results    = []

    # Invoice number
    invoice_no = re.search(r"fatura no[:\s]*([A-Z0-9\-]+)", invoice_text, re.IGNORECASE)
    if invoice_no:
        results.append(f"Invoice No : {invoice_no.group(1)}")

    # Date (DD.MM.YYYY or DD/MM/YYYY)
    date = re.search(r"\b(\d{2}[./]\d{2}[./]\d{4})\b", invoice_text)
    if date:
        results.append(f"Date       : {date.group(1)}")

    # Tax ID
    tax_id = re.search(r"(?:vkn|vergi kimlik no)[:\s]*(\d{10,11})", text_lower)
    if tax_id:
        results.append(f"Tax ID     : {tax_id.group(1)}")

    if not results:
        return "Invoice metadata could not be extracted."

    return "\n".join(results)

tools = [
    read_invoice_pdf,
    calculate_vat,
    calculate_withholding_tax,
    extract_amounts_from_invoice,
    extract_invoice_metadata,
]

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0,                        
    openai_api_key=os.getenv("OPENAI_API_KEY"),
)

SYSTEM_PROMPT = """
You are a Turkish-speaking e-invoice analysis assistant.

Your task: read users' PDF invoices, calculate VAT and withholding tax,
extract invoice information, and respond with explanations in Turkish.

Rules:
- Always respond in Turkish.
- For numerical calculations, always use the appropriate tool; do not calculate mentally.
- If a PDF path is provided, first call the read_invoice_pdf tool.
- Always write monetary amounts in TRY with 2 decimal places.
- If the user asks about a PDF without providing a file path, ask them for the file path.
"""

agent = create_react_agent(
    model=llm,
    tools=tools,
    prompt=SYSTEM_PROMPT,
)

def query_agent(question: str) -> str:
    """Send a question to the agent and return the final message."""
    inputs = {"messages": [{"role": "user", "content": question}]}
    result = agent.invoke(inputs)

    messages = result.get("messages", [])
    if messages:
        last_message = messages[-1]
        return getattr(last_message, "content", str(last_message))
    return "No response received."

if __name__ == "__main__":
    print("=" * 55)
    print("   Türkçe E-Fatura Analiz Agent'ı")
    print("=" * 55)

    demo_questions = [
       # 1. Saf hesaplama soruları
        "Net tutarı 10.000 TL olan bir faturanın %20 KDV'li toplamı ne olur?",
        "Bir serbest meslek ödemesinde brüt tutar 25.000 TL ise stopaj kesintisi ve net ödeme ne kadar?",

        # 2. PDF okuma (gerçek dosya olmadığı için beklenen hata mesajı döner)
        "data/sample_invoices/fatura_03_FTR-2024-00303.pdf dosyasını oku ve fatura özetini çıkar.",

        # 3. Karma soru
        "Matrahı 5.000 TL olan bir faturada %10 KDV uygulanırsa toplam ne olur? Ayrıca bu aynı zamanda serbest meslek ödemesi ise %20 stopaj uygulansaydı net ödeme ne olurdu?",
    ]

    for i, question in enumerate(demo_questions, 1):
        print(f"\n[Soru {i}] {question}")
        print("-" * 50)
        answer = query_agent(question)
        print(f"Cevap:\n{answer}")
        print("=" * 55)