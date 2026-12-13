"""Shared test setup.

The real ``models.semantic_matching`` downloads the MiniLM embedding model when
imported. Unit tests must run offline and quickly, so a tiny stand-in module is
registered instead (word-overlap similarity). The real model is exercised by
``evaluation/run_custom_evaluation.py`` and by the app itself.
"""
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _fake_similarity(jd_text, resume_text):
    a, b = set(jd_text.lower().split()), set(resume_text.lower().split())
    return len(a & b) / len(a | b) if a | b else 0.0


fake = types.ModuleType("models.semantic_matching")
fake.calculate_similarity = _fake_similarity
sys.modules["models.semantic_matching"] = fake
