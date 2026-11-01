"""Evidence-preserving controller-overlay extraction toolkit (T-117).

Adapted from the vendored controller-overlay dataset toolkit staged at
``_staging/fcods/tools/``. Measures ONLY a calibrated on-screen controller
overlay; never infers controls from gameplay. Rows carry
``label_source="overlay_observed"`` — an observation of a rendered overlay,
not action ground truth — and are NOT merged into HUMAN labels.

No model training, no separate bot, no separate UI. Extraction from real
video is DATA BLOCKED until a rights-cleared overlay video exists
(docs/DATA_SOURCE_LEDGER.md C.1); until then the modules are code-verified
by synthetic fixtures only.
"""

__version__ = "1.0.0"
