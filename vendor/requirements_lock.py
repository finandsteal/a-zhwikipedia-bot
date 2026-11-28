"""Pure-Python wheels for Toolforge builds (no internet needed).

Each line is a package==version.  ``toolforge/setup.sh`` downloads these on the
build service, so the running containers never need network access.
"""
from __future__ import annotations

REQUIREMENTS = [
    "numpy",
    "requests",
    "scikit-learn",
    "joblib",
    "torch",
    "transformers",
    "sentencepiece",
    "accelerate",
    "safetensors",
    "OpenCC",
    "pytest",
]
