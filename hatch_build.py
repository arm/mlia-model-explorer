# SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Build runtime resources and the wheel SBOM."""

from __future__ import annotations

import hashlib
import io
import json
import re
import runpy
from email import message_from_bytes
from importlib.metadata import distribution
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, cast
from zipfile import ZipFile

from cyclonedx.contrib.license.factories import LicenseFactory
from cyclonedx.model import ExternalReference, ExternalReferenceType, XsUri
from cyclonedx.model.bom import Bom, BomMetaData
from cyclonedx.model.component import Component, ComponentType
from cyclonedx.output import make_outputter
from cyclonedx.schema import OutputFormat, SchemaVersion
from hatchling.builders.hooks.plugin.interface import BuildHookInterface
from packageurl import PackageURL


def _external_reference_type(label: str) -> ExternalReferenceType:
    """Map common project URL labels to CycloneDX reference types."""
    normalized_label = re.sub(r"[^a-z]", "", label.casefold())
    return {
        "documentation": ExternalReferenceType.DOCUMENTATION,
        "homepage": ExternalReferenceType.WEBSITE,
        "issues": ExternalReferenceType.ISSUE_TRACKER,
        "issuetracker": ExternalReferenceType.ISSUE_TRACKER,
        "repository": ExternalReferenceType.SCM,
        "source": ExternalReferenceType.SCM,
    }.get(normalized_label, ExternalReferenceType.OTHER)


def create_sbom(
    *,
    name: str,
    normalized_name: str,
    version: str,
    description: str,
    license_expression: str,
    urls: dict[str, str],
) -> dict[str, Any]:
    """Create a CycloneDX SBOM describing the software contained in the wheel."""
    purl = PackageURL(type="pypi", name=normalized_name, version=version)
    component = Component(
        type=ComponentType.LIBRARY,
        name=name,
        version=version,
        bom_ref=str(purl),
        purl=purl,
        description=description or None,
        licenses=(
            [LicenseFactory().make_from_string(license_expression)]
            if license_expression
            else None
        ),
        external_references=[
            ExternalReference(
                type=_external_reference_type(label),
                url=XsUri(url),
                comment=label,
            )
            for label, url in urls.items()
        ],
    )
    bom = Bom(
        metadata=BomMetaData(
            component=component,
        )
    )

    # The wheel version and contents determine this SBOM, so omit generated
    # identifiers and timestamps to keep identical local builds reproducible.
    cast(Any, bom).serial_number = None
    cast(Any, bom.metadata).timestamp = None

    outputter = make_outputter(
        bom=bom,
        output_format=OutputFormat.JSON,
        schema_version=SchemaVersion.V1_6,
    )
    return cast(dict[str, Any], json.loads(outputter.output_as_string()))


def _sbom_component(
    name: str, version: str | None, license_name: str = "", ecosystem: str = "generic"
) -> dict:
    """Describe a bundled package using its declared identity and license."""
    component: dict[str, Any] = {"type": "library", "name": name}
    if version:
        component["version"] = version
        namespace, package = (
            name.split("/", 1)
            if ecosystem == "npm" and name.startswith("@")
            else (None, name)
        )
        component["purl"] = str(
            PackageURL(
                type=ecosystem, namespace=namespace, name=package, version=version
            )
        )
    if license_name:
        component["licenses"] = [{"license": {"name": license_name}}]
    return component


def _sbom_wheel(wheel: ZipFile, location: str, components: list[dict]) -> None:
    """Read bundled wheel metadata, embedded SBOMs, and copied core sources."""
    members = wheel.namelist()
    metadata = message_from_bytes(
        wheel.read(next(p for p in members if p.endswith(".dist-info/METADATA")))
    )
    name, version = metadata["Name"], metadata["Version"]
    if not name or not version:
        raise ValueError(f"Missing package identity in {location}")
    package = _sbom_component(
        name,
        version,
        metadata.get("License-Expression") or metadata.get("License") or "",
        "pypi",
    )
    package["properties"] = [{"name": "mlia:wheel-path", "value": location}]
    components.append(package)
    core = distribution("mlia")
    for item in core.files or []:
        if (
            str(item).endswith(".py")
            and str(item) in members
            and wheel.read(str(item)) == Path(str(core.locate_file(item))).read_bytes()
        ):
            components.append(
                _sbom_component(
                    "mlia",
                    core.version,
                    core.metadata["License-Expression"] or "Apache-2.0",
                    "pypi",
                )
            )
            break
    for member in sorted(members):
        if member.endswith(".whl"):
            with ZipFile(io.BytesIO(wheel.read(member))) as nested:
                _sbom_wheel(nested, location + "!/" + member, components)
        elif "/sboms/" in member and member.endswith(".cdx.json"):
            document = json.loads(wheel.read(member))
            for child in document.get("components", []):
                if (
                    child["name"].replace("_", "-").lower()
                    != name.replace("_", "-").lower()
                ):
                    components.append(child)


def _sbom_visualizer(root: Path, components: list[dict]) -> None:
    """Read the exact visualizer bundle's package and resource notices."""
    for asset in (root / "src/mlia").rglob("main_embedded.js"):
        notice = Path(str(asset) + ".license").read_text(encoding="utf-8")
        expected = re.search(r"^Bundle-SHA256: ([a-f0-9]{64})$", notice, re.M)
        if (
            not expected
            or expected[1] != hashlib.sha256(asset.read_bytes()).hexdigest()
        ):
            raise ValueError("Visualizer notice does not match its bundle")
        components.append(
            _sbom_component("Model Explorer embedded visualizer", None, "Apache-2.0")
        )
        for name, version, license_name in re.findall(
            r"^- (.+)@([^:\s]+): (.+)$", notice, re.M
        ):
            components.append(_sbom_component(name, version, license_name, "npm"))
        assets = notice.split("Embedded upstream assets:", 1)[1].split(
            "Generated assets:", 1
        )[0]
        components.extend(
            {"type": "file", "name": name}
            for name in re.findall(r"^- (.+)$", assets, re.M)
        )


def _stage_package_sbom(hook: Any, build_data: dict, **extra: Any) -> None:
    """Generate the wheel SBOM once, preserving it in source distributions."""
    root = Path(hook.root)
    prepared = root / "sbom.cdx.json"
    project = hook.metadata.core
    document = create_sbom(
        name=project.raw_name,
        normalized_name=project.name,
        version=hook.metadata.version,
        description=project.description,
        license_expression=project.license_expression,
        urls=project.urls,
        **extra,
    )
    if (root / "PKG-INFO").is_file():
        saved = json.loads(prepared.read_text(encoding="utf-8"))
        if saved["metadata"]["component"]["version"] != hook.metadata.version:
            raise ValueError("Prepared SBOM version differs from package version")
        document = saved
    else:
        components = document.get("components", [])
        for source, target in build_data.get("force_include", {}).items():
            if str(source).endswith(".whl"):
                path = root / source
                before = len(components)
                with ZipFile(path) as wheel:
                    _sbom_wheel(wheel, str(target).removeprefix("src/"), components)
                components[before]["hashes"] = [
                    {
                        "alg": "SHA-256",
                        "content": hashlib.sha256(path.read_bytes()).hexdigest(),
                    }
                ]
        _sbom_visualizer(root, components)
        document["components"] = components
    components = document.get("components", [])
    unique: dict[tuple[str, str | None, str], dict[str, Any]] = {}
    for component in components:
        key = (
            component["name"].lower().replace("_", "-"),
            component.get("version"),
            json.dumps(component.get("hashes", []), sort_keys=True),
        )
        if key in unique:
            for prop in component.get("properties", []):
                if prop not in unique[key].setdefault("properties", []):
                    unique[key]["properties"].append(prop)
            continue
        component["bom-ref"] = (
            "component:" + hashlib.sha256(repr(key).encode()).hexdigest()
        )
        unique[key] = component
    document["components"] = list(unique.values())
    document["dependencies"] = [
        {
            "ref": document["metadata"]["component"]["bom-ref"],
            "dependsOn": [c["bom-ref"] for c in unique.values()],
        }
    ]
    document["compositions"] = [
        {
            "aggregate": "incomplete",
            "assemblies": [document["metadata"]["component"]["bom-ref"]],
        }
    ]
    hook._sbom_directory = TemporaryDirectory(prefix="mlia-sbom-")
    path = Path(hook._sbom_directory.name) / f"{hook.metadata.core.name}.cdx.json"
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    if hook.target_name == "wheel":
        build_data.setdefault("sbom_files", []).append(str(path))
    else:
        build_data.setdefault("force_include", {})[str(path)] = "sbom.cdx.json"


class CustomBuildHook(BuildHookInterface):
    """Prepare runtime resources and include the package SBOM."""

    _sbom_directory: TemporaryDirectory[str]

    def initialize(self, version: str, build_data: dict) -> None:
        """Run existing runtime preparation before describing the wheel contents."""
        runtime_hook = runpy.run_path(
            str(Path(self.root) / "runtime/hatch_runtime.py")
        )["RuntimeBuildHook"]
        runtime_hook.initialize(self, version, build_data)
        _stage_package_sbom(self, build_data)

    def finalize(self, version: str, build_data: dict, artifact_path: str) -> None:
        """Remove the temporary SBOM after packaging."""
        self._sbom_directory.cleanup()
