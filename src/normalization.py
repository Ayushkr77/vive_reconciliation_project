"""
Invoice number normalization — config-driven, no vendor knowledge baked in.
Strips revision suffixes so 'SIN12345-1' and 'SIN12345' match.
"""

import re

def normalize_invoice_number(raw_invoice_number, revision_suffixes=None):
    """
    Strip revision suffixes from an invoice number.

    If no revision_suffixes are provided (generic mode — no vendor profile),
    returns the invoice number unchanged. This is deliberately conservative:
    we don't guess at suffix patterns without explicit configuration.

    Args:
        raw_invoice_number: e.g. "9298046X1"
        revision_suffixes: list of regex patterns, e.g. ["X\\d+$", "-\\d+$", "R$"]

    Returns:
        Normalized invoice number, e.g. "9298046"
    """
    if not raw_invoice_number:
        return raw_invoice_number

    if not revision_suffixes:
        return raw_invoice_number.strip()

    normalized = raw_invoice_number.strip()
    for _ in range(5):  # safety cap
        stripped = False
        for pattern in revision_suffixes:
            match = re.search(pattern, normalized)
            if match and match.start() > 0:
                normalized = normalized[:match.start()]
                stripped = True
        if not stripped:
            break

    return normalized
