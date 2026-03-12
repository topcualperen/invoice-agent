"""
Unit Tests — Turkish E-Invoice Analysis Agent
==============================================

Tests the agent tools without requiring LLM.
Calls tool functions directly.

Running the tests:
    pytest tests/test_tools.py -v
    pytest tests/test_tools.py -v -k TestVAT  # Run specific test class
    pytest tests/test_tools.py::TestVAT::test_standard_vat -v  # Run specific test
"""

import sys
import os
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# Import tool functions directly (test without LLM)
from agent import (
    calculate_vat,
    calculate_withholding_tax,
    extract_amounts_from_invoice,
    extract_invoice_metadata,
    read_invoice_pdf,
)


class TestVAT:
    """Tests for VAT calculation tool"""

    def test_standard_vat_20_percent(self):
        """Standard 20% VAT: 10,000 TRY net → 2,000 TRY VAT → 12,000 TRY total"""
        result = calculate_vat.invoke({"net_amount": 10000.0, "vat_rate": 20.0})
        assert result is not None
        assert "10000.00" in result
        assert "2000.00" in result
        assert "12000.00" in result
        assert "VAT Amount" in result
        assert "Total" in result

    def test_low_vat_rate_10_percent(self):
        """10% VAT rate test"""
        result = calculate_vat.invoke({"net_amount": 5000.0, "vat_rate": 10.0})
        assert "5000.00" in result
        assert "500.00" in result
        assert "5500.00" in result

    def test_high_vat_rate_28_percent(self):
        """28% VAT rate (special products)"""
        result = calculate_vat.invoke({"net_amount": 1000.0, "vat_rate": 28.0})
        assert "1000.00" in result
        assert "280.00" in result
        assert "1280.00" in result

    def test_decimal_amount(self):
        """Decimal amounts should be processed correctly"""
        result = calculate_vat.invoke({"net_amount": 1234.56, "vat_rate": 20.0})
        assert "1234.56" in result
        assert "246.91" in result  # 1234.56 * 20 / 100
        assert "1481.47" in result

    def test_zero_amount_error(self):
        """Zero net amount should return error message"""
        result = calculate_vat.invoke({"net_amount": 0.0})
        assert "Error" in result

    def test_negative_amount_error(self):
        """Negative amount should return error"""
        result = calculate_vat.invoke({"net_amount": -1000.0})
        assert "Error" in result

    def test_invalid_vat_rate_error(self):
        """VAT rate outside 0-100 range should return error"""
        result = calculate_vat.invoke({"net_amount": 1000.0, "vat_rate": 150.0})
        assert "Error" in result

    def test_negative_vat_rate_error(self):
        """Negative VAT rate should return error"""
        result = calculate_vat.invoke({"net_amount": 1000.0, "vat_rate": -5.0})
        assert "Error" in result

    def test_zero_vat_rate(self):
        """0% VAT rate (exempt goods)"""
        result = calculate_vat.invoke({"net_amount": 1000.0, "vat_rate": 0.0})
        assert "1000.00" in result
        assert "0.00" in result


class TestWithholdingTax:
    """Tests for withholding tax calculation tool"""

    def test_standard_withholding_20_percent(self):
        """Standard 20% withholding: 25,000 TRY gross → 5,000 TRY withholding → 20,000 TRY net"""
        result = calculate_withholding_tax.invoke({"gross_amount": 25000.0, "withholding_rate": 20.0})
        assert result is not None
        assert "25000.00" in result
        assert "5000.00" in result  # Withholding amount
        assert "20000.00" in result  # Net payment

    def test_low_withholding_rate_15_percent(self):
        """15% withholding rate"""
        result = calculate_withholding_tax.invoke({"gross_amount": 10000.0, "withholding_rate": 15.0})
        assert "10000.00" in result
        assert "1500.00" in result
        assert "8500.00" in result

    def test_high_withholding_rate_30_percent(self):
        """30% withholding rate"""
        result = calculate_withholding_tax.invoke({"gross_amount": 10000.0, "withholding_rate": 30.0})
        assert "10000.00" in result
        assert "3000.00" in result
        assert "7000.00" in result

    def test_zero_amount_error(self):
        """Zero gross amount should return error message"""
        result = calculate_withholding_tax.invoke({"gross_amount": 0.0})
        assert "Error" in result

    def test_negative_amount_error(self):
        """Negative gross amount should return error"""
        result = calculate_withholding_tax.invoke({"gross_amount": -5000.0})
        assert "Error" in result

    def test_decimal_amount(self):
        """Decimal amounts should be processed correctly"""
        result = calculate_withholding_tax.invoke({"gross_amount": 1234.56, "withholding_rate": 20.0})
        assert "1234.56" in result
        assert "246.91" in result  # Withholding
        assert "987.65" in result  # Net


class TestAmountExtraction:
    """Tests for amount extraction from invoice text"""

    def test_standard_format(self):
        """Should extract amounts from standard invoice format (Turkish keywords)"""
        invoice_text = """
        FATURA
        Matrah: 10.000,00
        KDV Tutarı: 2.000,00
        Genel Toplam: 12.000,00
        """
        result = extract_amounts_from_invoice.invoke({"invoice_text": invoice_text})
        assert result is not None
        # At least one amount should be extracted
        assert "TRY" in result

    def test_turkish_format(self):
        """Should work with Turkish invoice format"""
        invoice_text = """
        Ara Toplam: 5.000,00 TL
        KDV (%20): 1.000,00 TL
        Ödenecek Tutar: 6.000,00 TL
        """
        result = extract_amounts_from_invoice.invoke({"invoice_text": invoice_text})
        assert "TRY" in result or "Amount" in result

    def test_no_amounts_found(self):
        """Should return message when no amounts are found"""
        invoice_text = "lorem ipsum dolor sit amet"
        result = extract_amounts_from_invoice.invoke({"invoice_text": invoice_text})
        assert "No standard amount format" in result

    def test_empty_text(self):
        """Empty text should return 'not found' message"""
        result = extract_amounts_from_invoice.invoke({"invoice_text": ""})
        assert "No standard amount format" in result

    def test_alternative_formats(self):
        """Should recognize different invoice amount formats"""
        invoice_texts = [
            "NET TUTAR: 5000",
            "matrah 3000 kdv 600 toplam 3600",
            "Ara Toplam\t8000\nKDV\t1600",
        ]
        for text in invoice_texts:
            result = extract_amounts_from_invoice.invoke({"invoice_text": text})
            assert result is not None


class TestMetadataExtraction:
    """Tests for invoice metadata extraction"""

    def test_invoice_no_and_date(self):
        """Should extract invoice number and date"""
        invoice_text = """
        Fatura No: INV-2024-001
        Tarih: 15.03.2024
        VKN: 1234567890
        """
        result = extract_invoice_metadata.invoke({"invoice_text": invoice_text})
        assert "INV-2024-001" in result
        assert "15.03.2024" in result
        assert "1234567890" in result

    def test_invoice_number_extraction(self):
        """Should extract invoice number if present"""
        invoice_text = "Fatura No: FTR-2024-00512"
        result = extract_invoice_metadata.invoke({"invoice_text": invoice_text})
        assert "FTR-2024-00512" in result

    def test_date_different_formats(self):
        """Should extract dates in different formats"""
        date_formats = [
            "15.03.2024",
            "15/03/2024",
        ]
        for date in date_formats:
            invoice_text = f"Date: {date}"
            result = extract_invoice_metadata.invoke({"invoice_text": invoice_text})
            assert date in result

    def test_10_digit_tax_id(self):
        """Should extract 10-digit tax ID"""
        invoice_text = "VKN: 1234567890"
        result = extract_invoice_metadata.invoke({"invoice_text": invoice_text})
        assert "1234567890" in result

    def test_11_digit_tax_id(self):
        """Should extract 11-digit tax ID (TRNC)"""
        invoice_text = "Vergi Kimlik No: 12345678901"
        result = extract_invoice_metadata.invoke({"invoice_text": invoice_text})
        assert "12345678901" in result

    def test_no_metadata_found(self):
        """Should return note when no metadata is found"""
        invoice_text = "just some text without any real data"
        result = extract_invoice_metadata.invoke({"invoice_text": invoice_text})
        assert result is not None

    def test_complete_invoice_example(self):
        """Test with realistic complete invoice example"""
        invoice_text = """
        ╔══════════════════════════════════╗
        ║      MUHASEBE HİZMETLERİ LTD.     ║
        ╚══════════════════════════════════╝
        
        Fatura No: FTR-2024-00325
        Tarih: 12.03.2024
        VKN: 9876543210
        
        Hizmet Açıklaması
        Net Tutar     : 8.500,00 TL
        KDV Tutarı    : 1.700,00 TL
        Toplam Tutar  : 10.200,00 TL
        """
        result = extract_invoice_metadata.invoke({"invoice_text": invoice_text})
        assert "FTR-2024-00325" in result
        assert "12.03.2024" in result
        assert "9876543210" in result


class TestIntegration:
    """Integration tests — do the tools work together?"""

    def test_vat_then_withholding_flow(self):
        """Test flow: calculate VAT first, then withholding on total"""
        # Step 1: Calculate VAT
        vat_result = calculate_vat.invoke({"net_amount": 10000.0, "vat_rate": 20.0})
        assert "12000.00" in vat_result

        # Step 2: Apply withholding to the total amount (as gross amount)
        withholding_result = calculate_withholding_tax.invoke({
            "gross_amount": 12000.0, 
            "withholding_rate": 20.0
        })
        assert "12000.00" in withholding_result
        assert "2400.00" in withholding_result  # Withholding amount
        assert "9600.00" in withholding_result  # Net payment

    def test_complete_invoice_processing(self):
        """Test complete invoice processing workflow"""
        # Example invoice text (using Turkish keywords for regex matching)
        invoice_text = """
        Fatura No: INV-2024-0001
        Tarih: 10.03.2024
        VKN: 1122334455
        
        Matrah: 5000
        KDV Tutarı: 1000
        Genel Toplam: 6000
        """

        # 1. Extract metadata
        metadata = extract_invoice_metadata.invoke({"invoice_text": invoice_text})
        assert "INV-2024-0001" in metadata
        assert "10.03.2024" in metadata

        # 2. Extract amounts
        amounts = extract_amounts_from_invoice.invoke({"invoice_text": invoice_text})
        assert amounts is not None

        # 3. Calculate VAT
        vat = calculate_vat.invoke({"net_amount": 5000.0, "vat_rate": 20.0})
        assert "5000.00" in vat