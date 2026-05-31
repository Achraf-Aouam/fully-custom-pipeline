"""
Preset configurations package.

Import preset configurations for quick setup.
"""

from .high_quality import get_high_quality_config
from .fast_processing import get_fast_processing_config
from .balanced import get_balanced_config
from .custom_template import get_custom_config
from .vehicle_document import get_vehicle_document_config
from .order_document import get_order_document_config
from .order_document2 import get_order_document2_config
from .order_document3 import get_order_document3_config
from .order_document2_codex import get_order_document2_codex_config
from .order_document3_codex import get_order_document3_codex_config
from .new_vehicle_document import get_new_vehicle_document_config
from .invoice_document import get_invoice_document_config

__all__ = [
    "get_high_quality_config",
    "get_fast_processing_config",
    "get_balanced_config",
    "get_custom_config",
    "get_vehicle_document_config",
    "get_order_document_config",
    "get_order_document2_config",
    "get_order_document2_codex_config",
    "get_new_vehicle_document_config",
    "get_order_document3_config",
    "get_order_document3_codex_config",
    "get_invoice_document_config",
]
