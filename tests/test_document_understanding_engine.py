"""
tests/test_document_understanding_engine.py

Tests for the Document Understanding Engine using injected fake providers.
No network calls, no real PDFs.
"""

import os
import sys
import unittest
import json

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

os.environ["GEMINI_API_KEY"] = "test-key"
os.environ["GROQ_API_KEY"] = "test-key"


SAMPLE_SCHEMA_RESULT = {
    "document_metadata": {
        "document_type": "VENDOR_STATEMENT",
        "source_file": "test.pdf",
        "page_count": 2,
        "document_type_confidence": 0.95
    },
    "vendor_metadata": {
        "vendor_name": "Test Vendor Inc",
        "vendor_address": "123 Main St",
        "shop_or_entity": ["Vive Collision - Test Shop"],
        "vendor_confidence": 0.92
    },
    "statement_metadata": {
        "statement_date": "2026-05-31",
        "statement_period_start": "2026-05-01",
        "statement_period_end": "2026-05-31",
        "currency": "USD",
        "statement_total_as_printed": 1250.50,
        "statement_confidence": 0.90
    },
    "invoices": [
        {
            "invoice_number": "INV-001",
            "invoice_date": "2026-05-01",
            "due_date": "2026-05-31",
            "amount": 500.00,
            "outstanding_amount": 500.00,
            "ro_number": "RO-12345",
            "po_number": None,
            "work_order_number": None,
            "description": "Auto repair services",
            "credit": None,
            "shop": "Vive Collision - Test Shop",
            "page_number": 1,
            "row_number": 1,
            "line_confidence": 0.95
        },
        {
            "invoice_number": "INV-002",
            "invoice_date": "2026-05-15",
            "due_date": "2026-06-14",
            "amount": 750.50,
            "outstanding_amount": 750.50,
            "ro_number": "RO-12346",
            "po_number": None,
            "work_order_number": None,
            "description": "Parts and labor",
            "credit": None,
            "shop": "Vive Collision - Test Shop",
            "page_number": 1,
            "row_number": 2,
            "line_confidence": 0.93
        }
    ],
    "extraction_confidence": {
        "overall": 0.93,
        "table_detection_confidence": 0.97,
        "column_mapping_confidence": 0.90
    },
    "warnings": []
}


class TestDocumentUnderstandingEngine(unittest.TestCase):

    def test_engine_uses_first_provider_on_success(self):
        """When Gemini succeeds, it should be used and Groq should not be called."""
        from src.ai.gemini_client import GeminiClient
        from src.ai.groq_client import GroqClient

        gemini_called = {"count": 0}
        groq_called = {"count": 0}

        def gemini_transport(prompt, config):
            gemini_called["count"] += 1
            return True, json.dumps(SAMPLE_SCHEMA_RESULT), None

        def groq_transport(prompt, config):
            groq_called["count"] += 1
            return True, json.dumps(SAMPLE_SCHEMA_RESULT), None

        # Patch the factory to use our fake clients
        import src.ai.client_factory as factory
        original_get = factory.get_ai_client

        def fake_get_client(provider_name=None):
            if provider_name == "gemini":
                from src.ai.gemini_client import GeminiClient
                config = {"provider": "gemini", "model": "gemini-2.5-flash",
                         "api_key_env_var": "GEMINI_API_KEY", "temperature": 0.1,
                         "max_output_tokens": 100, "timeout_seconds": 5,
                         "retry_policy": {"max_retries": 0, "backoff_seconds": 0, "backoff_multiplier": 1}}
                return GeminiClient(config, transport=gemini_transport)
            elif provider_name == "groq":
                config = {"provider": "groq", "model": "llama-3.3-70b-versatile",
                         "api_key_env_var": "GROQ_API_KEY", "temperature": 0.1,
                         "max_output_tokens": 100, "timeout_seconds": 5,
                         "retry_policy": {"max_retries": 0, "backoff_seconds": 0, "backoff_multiplier": 1}}
                return GroqClient(config, transport=groq_transport)
            raise ValueError(f"Unknown: {provider_name}")

        factory.get_ai_client = fake_get_client
        try:
            from src.ai.document_understanding_engine import DocumentUnderstandingEngine
            engine = DocumentUnderstandingEngine()
            result = engine.understand("sample pdf text", "test.pdf")

            self.assertEqual(gemini_called["count"], 1)
            self.assertEqual(groq_called["count"], 0)
            self.assertEqual(result["document_metadata"]["document_type"], "VENDOR_STATEMENT")
            self.assertEqual(len(result["invoices"]), 2)
        finally:
            factory.get_ai_client = original_get

    def test_engine_falls_back_to_groq_when_gemini_fails(self):
        """When Gemini fails, Groq should be tried."""
        import src.ai.client_factory as factory
        original_get = factory.get_ai_client

        groq_called = {"count": 0}

        def fake_get_client(provider_name=None):
            if provider_name == "gemini":
                from src.ai.gemini_client import GeminiClient
                config = {"provider": "gemini", "model": "gemini-2.5-flash",
                         "api_key_env_var": "GEMINI_API_KEY", "temperature": 0.1,
                         "max_output_tokens": 100, "timeout_seconds": 5,
                         "retry_policy": {"max_retries": 0, "backoff_seconds": 0, "backoff_multiplier": 1}}
                def fail_transport(prompt, config):
                    return False, "", "API quota exceeded"
                return GeminiClient(config, transport=fail_transport)
            elif provider_name == "groq":
                from src.ai.groq_client import GroqClient
                config = {"provider": "groq", "model": "llama-3.3-70b-versatile",
                         "api_key_env_var": "GROQ_API_KEY", "temperature": 0.1,
                         "max_output_tokens": 100, "timeout_seconds": 5,
                         "retry_policy": {"max_retries": 0, "backoff_seconds": 0, "backoff_multiplier": 1}}
                def groq_transport(prompt, config):
                    groq_called["count"] += 1
                    return True, json.dumps(SAMPLE_SCHEMA_RESULT), None
                return GroqClient(config, transport=groq_transport)
            raise ValueError(f"Unknown: {provider_name}")

        factory.get_ai_client = fake_get_client
        try:
            from src.ai.document_understanding_engine import DocumentUnderstandingEngine
            engine = DocumentUnderstandingEngine()
            result = engine.understand("sample pdf text", "test.pdf")

            self.assertEqual(groq_called["count"], 1)
            self.assertEqual(result["_provider_used"], "groq")
        finally:
            factory.get_ai_client = original_get

    def test_extracted_invoices_have_required_fields(self):
        """Verify the sample result has all required invoice fields."""
        invoices = SAMPLE_SCHEMA_RESULT["invoices"]
        required = ["invoice_number", "outstanding_amount", "page_number", "row_number", "line_confidence"]
        for inv in invoices:
            for field in required:
                self.assertIn(field, inv, f"Missing field: {field}")

    def test_validate_invoice_rejects_missing_invoice_number(self):
        """Validation should reject invoices missing mandatory fields."""
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        # Import the validation function from the intake script
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "intake",
            os.path.join(os.path.dirname(__file__), "..", "notebooks", "01_document_intake.py")
        )
        intake = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(intake)

        rules = {
            "required_fields": ["invoice_number", "outstanding_amount"],
            "numeric_fields": ["outstanding_amount"],
            "confidence_threshold": 0.60
        }
        bad_invoice = {"outstanding_amount": 100.0, "line_confidence": 0.9}
        is_valid, reason = intake.validate_invoice(bad_invoice, rules)
        self.assertFalse(is_valid)
        self.assertIn("MISSING_MANDATORY_FIELD", reason)

    def test_validate_invoice_accepts_good_record(self):
        """A complete invoice should pass validation."""
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "intake",
            os.path.join(os.path.dirname(__file__), "..", "notebooks", "01_document_intake.py")
        )
        intake = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(intake)

        rules = {
            "required_fields": ["invoice_number", "outstanding_amount"],
            "numeric_fields": ["outstanding_amount"],
            "confidence_threshold": 0.60
        }
        good_invoice = {
            "invoice_number": "INV-001",
            "outstanding_amount": 500.0,
            "line_confidence": 0.95
        }
        is_valid, reason = intake.validate_invoice(good_invoice, rules)
        self.assertTrue(is_valid)
        self.assertEqual(reason, "")


if __name__ == "__main__":
    unittest.main(verbosity=2)
