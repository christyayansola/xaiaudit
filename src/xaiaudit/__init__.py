"""xaiaudit: audit the reliability of SHAP and LIME explanations for tree-based classifiers."""
from .audit import AuditConfig, AuditReport, Finding, audit

__all__ = ["audit", "AuditConfig", "AuditReport", "Finding"]
__version__ = "0.1.0"
