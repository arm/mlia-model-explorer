# SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Exercise installed runtime packages with real models in a clean frontend."""

import json
import sys
from importlib.metadata import distributions
from pathlib import Path

import pytest
from mlia.core.context import ExecutionContext
from mlia.plugins.analysis import AnalysisRunResult

from mlia.model_explorer.artifacts import write_artifacts
from mlia.model_explorer.bundler import build_artifacts_bundle


def test_runtime(model: Path, tmp_path: Path, pytestconfig: pytest.Config) -> None:
    """Export a graph and HTML bundle without importing runtime dependencies."""
    before = {d.metadata["Name"]: d.version for d in distributions()}
    output = tmp_path
    result = AnalysisRunResult(
        output=None,
        context=ExecutionContext(output_dir=output),
        args={},
        command_name="check",
        parameters={"model": model.resolve(), "noninteractive": True},
    )
    artifacts = write_artifacts(
        result, execution_profile=pytestconfig.getoption("execution_profile")
    )
    manifest = json.loads(artifacts.manifest.read_text())
    graph = json.loads((artifacts.root / manifest["model_path"]).read_text())
    assert graph["graphs"] and any(g["nodes"] for g in graph["graphs"])
    assert build_artifacts_bundle(artifacts.root).is_file()
    assert before == {d.metadata["Name"]: d.version for d in distributions()}
    assert not {"torch", "executorch", "onnx", "model_explorer"} & sys.modules.keys()
