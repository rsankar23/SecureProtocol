"""Optional integration examples with no third-party client dependencies."""

from .model_backed_detector import (
    ExternalModelClient,
    ExternalModelDetection,
    ExternalModelInjectionDetector,
    ExternalModelRequest,
)

__all__ = [
    "ExternalModelClient",
    "ExternalModelDetection",
    "ExternalModelInjectionDetector",
    "ExternalModelRequest",
]
