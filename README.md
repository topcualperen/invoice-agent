# 📄 Turkish E-Invoice Analysis Agent

An AI-powered agent that automatically extracts data from PDF invoices, calculates VAT and withholding tax, and enables natural language queries in Turkish.

Built with **LangChain + LangGraph** using the **ReAct (Reason + Act)** architecture.

---

## 🎯 Features

| Feature | Description |
|---|---|
| 📥 PDF Extraction | Reads and extracts text from PDF invoices using `pdfplumber` |
| 🔍 Data Parsing | Uses regex to extract invoice numbers, dates, tax IDs, amounts |
| 🧮 VAT Calculation | Automatically calculates VAT amounts and totals |
| ✂️ Withholding Tax | Computes withholding tax deductions for freelance payments |
| 💬 Natural Language Interface | Query in Turkish for intelligent, context-aware responses |
| 🧪 Unit Tests | Comprehensive test suite for all calculation tools |

---

## 🏗️ Architecture

```
User (Turkish Query)
        │
        ▼
  ┌─────────────┐
  │  LangGraph  │  ← ReAct Loop: Think → Choose Tool → Execute → Respond
  │    Agent    │
  └──────┬──────┘
         │ tool invocation
         ▼
  ┌──────────────────────────────────┐
  │            TOOLS                 │
  │  read_invoice_pdf                │
  │  extract_amounts_from_invoice    │
  │  extract_invoice_metadata        │
  │  calculate_vat                   │
  │  calculate_withholding_tax       │
  └──────────────────────────────────┘
         │ result
         ▼
  Intelligent Turkish Response
```

**Why ReAct?** The model reasons about the task first, then selects and executes the appropriate tool. No need to write separate code for each question type—"What is the VAT on 150 TRY?" is handled intelligently.

---

## 🚀 Installation

### Prerequisites
- Python 3.10+
- OpenAI API key (set as `OPENAI_API_KEY` environment variable)

### Setup

```bash
# Clone the repository
git clone <repository-url>
cd invoice_agent

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Create .env file with your OpenAI API key
echo "OPENAI_API_KEY=your_api_key_here" > .env
```

---

## 💻 Usage

### Interactive Mode

```bash
python cli.py
```

This starts an interactive prompt where you can ask questions in Turkish about invoices:

```
Sorunuz: Fatura 001'in KDV'si nedir?
Cevap: ...
```

### Programmatic Usage

```python
from agent import query_agent

response = query_agent("data/sample_invoices/invoice.pdf KDV'si kaç TL?")
print(response)
```

---

## 🧪 Testing

Run the unit tests to verify all calculation tools work correctly:

```bash
pytest tests/test_tools.py -v
```

To run a specific test class:

```bash
pytest tests/test_tools.py -v -k TestVAT
```

---

## 📋 Example Queries

- "Fatura PDF dosyasındaki tutarı bana söyleyin"
- "1000 TL'nin KDV'si kaç olur?"
- "5000 TL brütten stopaj kesintisi yap"
- "Tüm faturaları analiz et ve özet oluştur"

---

## 📦 Dependencies

- **langchain** - LLM orchestration framework
- **langgraph** - Graph-based agent implementation
- **openai** - OpenAI API client
- **pdfplumber** - PDF text extraction
- **pytest** - Testing framework
- **python-dotenv** - Environment variable management

See [requirements.txt](requirements.txt) for complete list.

---

## 🔒 Security

- **Never commit `.env` files** containing API keys
- **Use environment variables** for sensitive credentials
- **Sanitize example invoices** before sharing—remove personal/confidential data
- Ensure `.gitignore` includes: `.env`, `*.pdf`, `__pycache__/`, `venv/`

---

## 🎓 How It Works

1. **PDF Reading**: `read_invoice_pdf()` extracts text from invoice PDFs
2. **Data Extraction**: `extract_amounts_from_invoice()` uses regex to parse numbers and metadata
3. **Calculations**: `calculate_vat()` and `calculate_withholding_tax()` compute financial figures
4. **Agent Decision**: LangGraph's ReAct agent decides which tools to use based on user queries
5. **Turkish Response**: OpenAI's LLM generates clear explanations in Turkish

---

<br>

---

# 📄 Türkçe E-Fatura Analiz Agent'ı

PDF faturalardan otomatik veri çıkaran, KDV ve stopaj hesaplayan, **Türkçe doğal dil** ile sorgulama yapılabilen bir AI agent uygulaması.

**LangChain + LangGraph** üzerine kurulu **ReAct (Reason + Act)** mimarisi kullanılmıştır.

---

## 🎯 Özellikler

| Özellik | Açıklama |
|---|---|
| 📥 PDF Okuma | `pdfplumber` ile PDF faturadan ham metin çıkarır |
| 🔍 Veri Çıkarma | Regex ile fatura no, tarih, VKN, tutarları bulur |
| 🧮 KDV Hesaplama | Net tutardan KDV ve genel toplamı hesaplar |
| ✂️ Stopaj Hesaplama | Serbest meslek ödemelerinde stopaj kesintisini hesaplar |
| 💬 Doğal Dil Arayüzü | Türkçe soru sorarak tüm işlemleri yaptırabilirsiniz |
| 🧪 Birim Testler | Tüm hesaplama araçları için kapsamlı test paketi |

---

## 🏗️ Mimari

```
Kullanıcı (Türkçe Soru)
        │
        ▼
  ┌─────────────┐
  │  LangGraph  │  ← ReAct Döngüsü: Düşün → Araç Seç → Çalıştır → Yanıt
  │    Agent    │
  └──────┬──────┘
         │ araç çağrısı
         ▼
  ┌──────────────────────────────────┐
  │            ARAÇLAR               │
  │  read_invoice_pdf                │
  │  extract_amounts_from_invoice    │
  │  extract_invoice_metadata        │
  │  calculate_vat                   │
  │  calculate_withholding_tax       │
  └──────────────────────────────────┘
         │ sonuç
         ▼
  Akıllı Türkçe Yanıt
```

**Neden ReAct?** Model önce *ne yapması gerektiğini düşünür* (Reason), sonra *doğru aracı seçer ve çalıştırır* (Act). Bu sayede "150 TL'nin KDV'si?" gibi sorular için ayrı kod yazmak gerekmez.

---

## 🚀 Kurulum

### Gereksinimler
- Python 3.10+
- OpenAI API anahtarı (`OPENAI_API_KEY` ortam değişkeni olarak ayarlanmalı)

### Adımlar

```bash
# Depoyu klonlayın
git clone <repository-url>
cd invoice_agent

# Sanal ortam oluşturun ve etkinleştirin
python -m venv venv
source venv/bin/activate  # Windows'ta: venv\Scripts\activate

# Bağımlılıkları yükleyin
pip install -r requirements.txt

# .env dosyası oluşturun ve API anahtarınızı ekleyin
echo "OPENAI_API_KEY=api_anahtarı_buraya" > .env
```

---

## 💻 Kullanım

### Etkileşimli Mod

```bash
python cli.py
```

Bu komut, faturalar hakkında Türkçe sorular sorabilirsiniz etkileşimli bir terminal açar:

```
Sorunuz: Fatura 001'in KDV'si nedir?
Cevap: ...
```

### Program İçinden Kullanım

```python
from agent import query_agent

response = query_agent("data/sample_invoices/fatura.pdf KDV'si kaç TL?")
print(response)
```

---

## 🧪 Testler

Tüm hesaplama araçlarının doğru çalışmasını doğrulamak için testleri çalıştırın:

```bash
pytest tests/test_tools.py -v
```

Belirli bir test sınıfını çalıştırmak için:

```bash
pytest tests/test_tools.py -v -k TestVAT
```

---

## 📋 Örnek Sorgular

- "Fatura PDF dosyasındaki tutarı bana söyleyin"
- "1000 TL'nin KDV'si kaç olur?"
- "5000 TL brütten stopaj kesintisini hesapla"
- "Tüm faturaları analiz et ve özet oluştur"

---

## 📦 Bağımlılıklar

- **langchain** - LLM orkestrasyon framework'ü
- **langgraph** - Grafik tabanlı agent uygulaması
- **openai** - OpenAI API istemcisi
- **pdfplumber** - PDF metin çıkarma
- **pytest** - Test framework'ü
- **python-dotenv** - Ortam değişkenlerinin yönetimi

Tam liste için [requirements.txt](requirements.txt) dosyasına bakın.

---

## 🔒 Güvenlik

- **.env dosyalarını asla commit etmeyin** — API anahtarlarını içerir
- **Ortam değişkenlerini kullanın** — hassas kimlik bilgileri için
- **Örnek faturaları sanitize edin** — paylaşmadan önce kişisel/gizli verileri çıkarın
- `.gitignore` dosyanız şunları içermeli: `.env`, `*.pdf`, `__pycache__/`, `venv/`

---

## 🎓 Nasıl Çalışır?

1. **PDF Okuma**: `read_invoice_pdf()` faturalardaki metni çıkarır
2. **Veri Çıkarma**: `extract_amounts_from_invoice()` regex ile sayı ve metaveriyi analiz eder
3. **Hesaplamalar**: `calculate_vat()` ve `calculate_withholding_tax()` mali hesaplamaları yapar
4. **Agent Kararı**: LangGraph'ın ReAct agent'ı kullanıcı sorgusuna göre hangi araçları kullanacağına karar verir
5. **Türkçe Yanıt**: OpenAI'ın LLM'i Türkçe olarak açık açıklamalar üretir

---

```bash
# 1. Repoyu klonla
git clone https://github.com/kullanici_adin/fatura-agent.git
cd fatura-agent

# 2. Sanal ortam oluştur (önerilir)
python -m venv venv
source venv/bin/activate      # Linux / Mac
venv\Scripts\activate         # Windows

# 3. Bağımlılıkları yükle
pip install -r requirements.txt

# 4. API anahtarını ayarla
cp .env.example .env
# .env dosyasını açıp OPENAI_API_KEY değerini gir
```

---

## ▶️ Kullanım

### Demo (hazır sorular)
```bash
python agent.py
```

### Etkileşimli konsol
```bash
python cli.py
```

```
Sorunuz: Net tutarı 8.500 TL olan bir faturanın %20 KDV'li toplamı ne olur?
Cevap:
Net Tutar   : 8500.00 TL
KDV Oranı   : %20.0
KDV Tutarı  : 1700.00 TL
Genel Toplam: 10200.00 TL
```

### PDF Fatura Analizi
```
Sorunuz: data/sample_invoices/fatura.pdf dosyasını oku ve KDV hesapla.
```

---

## 🧪 Testler

```bash
pytest tests/ -v
```

Testler LLM'e bağlanmadan çalışır — sadece araç (tool) fonksiyonlarını doğrular.

---

## 📂 Proje Yapısı

```
fatura-agent/
│
├── agent.py                    # Ana agent + tool tanımları
├── cli.py                      # Etkileşimli konsol arayüzü
├── requirements.txt
├── .env.example
│
├── data/
│   └── sample_invoices/        # Test PDF'leri buraya
│
└── tests/
    └── test_tools.py           # Birim testler
```

---

## 🔧 Araç Detayları

### `pdf_fatura_oku(dosya_yolu)`
PDF dosyasını okur ve ham metni döndürür.

### `kdv_hesapla(net_tutar, kdv_orani=20.0)`
Türkiye'deki genel KDV oranı 2024 itibarıyla **%20**'dir.  
Net tutardan KDV ve genel toplamı hesaplar.

### `stopaj_hesapla(brut_tutar, stopaj_orani=20.0)`
Serbest meslek makbuzlarında uygulanan **%20 gelir vergisi stopajını** hesaplar.

### `faturadan_tutar_cek(fatura_metni)`
Regex ile metinden matrah, KDV tutarı ve genel toplamı çıkarır.

### `fatura_ozeti_cikar(fatura_metni)`
Fatura numarası, tarih ve VKN gibi meta bilgileri çıkarır.

---

## 🛠️ Kullanılan Teknolojiler

| Teknoloji | Amaç |
|---|---|
| `langchain` | Tool tanımı (`@tool` dekoratörü) |
| `langgraph` | ReAct agent mimarisi |
| `langchain-openai` | GPT-4o-mini entegrasyonu |
| `pdfplumber` | PDF metin çıkarma |
| `python-dotenv` | Ortam değişkeni yönetimi |
| `pytest` | Birim testler |

---

## ⚖️ Yasal Sorumluluk Reddi (Disclaimer)

### Türkçe

Bu proje eğitim ve araştırma amaçlarıyla geliştirilmiştir. Proje yazarları ve katkıda bulunanlar, bu yazılımın kullanılmasından kaynaklanan doğrudan veya dolaylı zararlar için hiçbir sorumluluk kabul etmemektedir.

**Kullanıcılar şu konularda sorumludur:**
- Yazılımın kendi risk altında kullanılması
- Üretilen veya işlenen verinin doğruluğundan emin olmak
- İlgili yasalar ve düzenlemelerle uyumluluk (Türk Vergi Kanunu, E-İmza Yasası vb.)
- Kişisel veya hassas verilerin güvenliğini sağlamak

Bu yazılım "olduğu gibi" (as-is) sunulmakta olup, herhangi bir garanti veya açık/zımni taahhüt bulunmamaktadır.

---

### English

This project is developed for educational and research purposes. The project authors and contributors assume no liability for any direct or indirect damages arising from the use of this software.

**Users are responsible for:**
- Using the software at their own risk
- Verifying the accuracy of generated or processed data
- Compliance with applicable laws and regulations (Turkish Tax Code, E-Signature Law, etc.)
- Ensuring the security of personal or sensitive data

This software is provided "as is" without any warranty or explicit/implicit guarantees.

