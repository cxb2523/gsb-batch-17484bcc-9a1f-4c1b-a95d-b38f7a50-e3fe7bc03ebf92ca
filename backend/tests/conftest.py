"""Shared test configuration.

The real application imports the Vertex AI SDK (``vertexai``) at module import
time through ``backend.app.llm.vertex_ai_utils``. The local acceptance run uses
a FakeLLM and never touches Vertex, so the SDK is not required here. This
conftest installs a minimal in-memory stub *before* application modules are
imported, keeping the tests free of real credentials.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

# Ensure the repo root (containing the ``backend`` package) is importable.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

if "vertexai" not in sys.modules:
    vertexai_stub = types.ModuleType("vertexai")
    vertexai_stub.init = lambda *args, **kwargs: None  # type: ignore[attr-defined]

    generative_models_stub = types.ModuleType("vertexai.generative_models")

    class _GenerativeModel:  # pragma: no cover - never instantiated in tests
        def __init__(self, *args, **kwargs):
            raise RuntimeError("vertexai is stubbed in tests; real Vertex calls are not allowed")

    generative_models_stub.GenerativeModel = _GenerativeModel  # type: ignore[attr-defined]

    language_models_stub = types.ModuleType("vertexai.language_models")

    class _TextEmbeddingModel:  # pragma: no cover - never instantiated in tests
        def __init__(self, *args, **kwargs):
            raise RuntimeError("vertexai is stubbed in tests; real Vertex calls are not allowed")

    language_models_stub.TextEmbeddingModel = _TextEmbeddingModel  # type: ignore[attr-defined]

    vertexai_stub.generative_models = generative_models_stub  # type: ignore[attr-defined]
    vertexai_stub.language_models = language_models_stub  # type: ignore[attr-defined]

    sys.modules["vertexai"] = vertexai_stub
    sys.modules["vertexai.generative_models"] = generative_models_stub
    sys.modules["vertexai.language_models"] = language_models_stub
