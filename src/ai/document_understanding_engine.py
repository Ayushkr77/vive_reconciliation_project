"""
document_understanding_engine.py

The core AI stage. Takes PDF text, calls the AI provider chain,
returns a Universal Financial Document Schema dict.

One class, one public method: understand(pdf_text, pdf_path) -> dict

The rest of the pipeline never knows whether Gemini or Groq produced
the result — it just gets the Universal Schema.
"""

import json
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.ai import client_factory
from src.ai.pdfplumber_fallback import extract_with_pdfplumber
from src.ai.audit_logger import log_ai_call


EXTRACTION_PROMPT_VERSION = "v1"

EXTRACTION_PROMPT_TEMPLATE = """You are a financial document understanding system.

Analyze the following text extracted from a financial document PDF and extract all invoice/line-item data.

Return ONLY a valid JSON object matching this exact schema. No explanation, no markdown, just the JSON.

Required JSON structure:
{{
  "document_metadata": {{
    "document_type": "VENDOR_STATEMENT",
    "source_file": "{source_file}",
    "page_count": <integer>,
    "document_type_confidence": <float 0.0-1.0>
  }},
  "vendor_metadata": {{
    "vendor_name": "<vendor company name or null>",
    "vendor_address": "<vendor address or null>",
    "shop_or_entity": ["<shop/location name>"],
    "vendor_confidence": <float 0.0-1.0>
  }},
  "statement_metadata": {{
    "statement_date": "<YYYY-MM-DD or null>",
    "statement_period_start": "<YYYY-MM-DD or null>",
    "statement_period_end": "<YYYY-MM-DD or null>",
    "currency": "<USD or other ISO-4217 code or null>",
    "statement_total_as_printed": <float or null>,
    "statement_confidence": <float 0.0-1.0>
  }},
  "invoices": [
    {{
      "invoice_number": "<invoice number string or null>",
      "invoice_date": "<YYYY-MM-DD or null>",
      "due_date": "<YYYY-MM-DD or null>",
      "amount": <float or null>,
      "outstanding_amount": <float or null>,
      "ro_number": "<RO/repair order number or null>",
      "po_number": "<PO number or null>",
      "work_order_number": "<work order number or null>",
      "description": "<line description or null>",
      "credit": <float or null>,
      "shop": "<shop name for this line or null>",
      "page_number": <integer>,
      "row_number": <integer>,
      "line_confidence": <float 0.0-1.0>
    }}
  ],
  "extraction_confidence": {{
    "overall": <float 0.0-1.0>,
    "table_detection_confidence": <float 0.0-1.0>,
    "column_mapping_confidence": <float 0.0-1.0>
  }},
  "warnings": [
    {{
      "code": "<AMBIGUOUS_COLUMN|LOW_CONFIDENCE_FIELD|OTHER>",
      "message": "<description>",
      "severity": "<LOW|MEDIUM|HIGH>"
    }}
  ]
}}

Instructions:
- Extract EVERY invoice/line item you can find in the document
- document_type should almost always be "VENDOR_STATEMENT" for monthly statement PDFs
- For invoice dates and due dates, convert to YYYY-MM-DD format
- For amounts, extract as plain numbers (no $ or commas)
- If a field is not present in the document, use null
- Set line_confidence based on how clearly you can read each line (0.9+ = very clear, 0.6-0.9 = readable, below 0.6 = uncertain)
- Set overall extraction_confidence based on how well you understood the document overall
- If you see a "Total" row at the bottom, capture it in statement_total_as_printed but do NOT include it as an invoice line
- warnings[] should list any ambiguities you encountered (empty array if none)

PDF TEXT TO ANALYZE:
---
{pdf_text}
---

Return only the JSON object. Begin with {{ and end with }}.
"""


class DocumentUnderstandingEngine:
    """
    Orchestrates the AI provider chain to extract invoice data from PDF text.

    Usage:
        engine = DocumentUnderstandingEngine()
        result = engine.understand(pdf_text, pdf_path)
        # result is a dict matching the Universal Financial Document Schema
    """

    def __init__(self):
        self.provider_chain = client_factory.get_provider_chain()

    def understand(self, pdf_text: str, pdf_path: str, statement_id: str = None) -> dict:
        """
        Main entry point. Tries each provider in the chain.

        Args:
            pdf_text: Raw text extracted from the PDF by pdfplumber
            pdf_path: Original PDF file path (used for source_file field)
            statement_id: Optional, for audit logging

        Returns:
            Universal Financial Document Schema dict
        """
        source_file = os.path.basename(pdf_path)

        for provider_name in self.provider_chain:
            if provider_name == "pdfplumber":
                # Last resort — use pdfplumber directly on the file
                print(f"  [Engine] Falling back to pdfplumber (all AI providers failed)")
                result = extract_with_pdfplumber(pdf_path)
                result["_provider_used"] = "pdfplumber"
                return result

            print(f"  [Engine] Trying provider: {provider_name}")
            try:
                client = client_factory.get_ai_client(provider_name)
            except Exception as e:
                print(f"  [Engine] Could not load {provider_name} client: {e}")
                continue

            # Build the prompt
            prompt = EXTRACTION_PROMPT_TEMPLATE.format(
                source_file=source_file,
                pdf_text=pdf_text[:50000],  # cap at ~50k chars to stay within token limits
            )

            # Call the AI provider
            response = client.generate(prompt)

            # Log the call regardless of outcome
            try:
                log_ai_call(
                    response,
                    interaction_type="DOCUMENT_UNDERSTANDING",
                    prompt_version=EXTRACTION_PROMPT_VERSION,
                    source_file=source_file,
                    statement_id=statement_id,
                    extraction_confidence=(
                        response.parsed_json.get("extraction_confidence", {}).get("overall")
                        if response.parsed_json else None
                    ),
                    validation_result="SUCCESS" if response.success else "FAILED",
                )
            except Exception as log_err:
                print(f"  [Engine] Warning: audit log write failed: {log_err}")

            if response.success and response.parsed_json:
                result = response.parsed_json
                result["_provider_used"] = provider_name
                result["_model_used"] = response.model
                print(f"  [Engine] Success with {provider_name} — "
                      f"{len(result.get('invoices', []))} invoices extracted")
                return result
            else:
                print(f"  [Engine] {provider_name} failed: {response.error}")
                # Try next provider
                continue

        # Should not reach here (pdfplumber is always last in chain)
        return _empty_schema(pdf_path)


def extract_pdf_text(pdf_path: str):
    """
    Extract raw text from all pages of a PDF using pdfplumber.
    Returns (text, page_count).

    This is called FIRST, before any AI provider — all paths
    (Gemini, Groq, and pdfplumber fallback) start with this.
    """
    import pdfplumber
    pages_text = []
    with pdfplumber.open(pdf_path) as pdf:
        page_count = len(pdf.pages)
        for i, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            pages_text.append(f"--- PAGE {i} ---\n{text}")

    return "\n\n".join(pages_text), page_count


def _empty_schema(pdf_path: str) -> dict:
    return {
        "document_metadata": {
            "document_type": "UNKNOWN",
            "source_file": pdf_path,
            "page_count": 0,
            "document_type_confidence": 0.0,
        },
        "vendor_metadata": {"vendor_name": None, "vendor_address": None, "shop_or_entity": [], "vendor_confidence": None},
        "statement_metadata": {"statement_date": None, "statement_period_start": None, "statement_period_end": None, "currency": None, "statement_total_as_printed": None, "statement_confidence": None},
        "invoices": [],
        "extraction_confidence": {"overall": 0.0, "table_detection_confidence": 0.0, "column_mapping_confidence": 0.0},
        "warnings": [{"code": "OTHER", "message": "All providers failed — no extraction possible", "severity": "HIGH"}],
        "_provider_used": "none",
    }
