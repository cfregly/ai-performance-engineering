"""NCCL launch environment identity for Chapter 4 NVSHMEM receipts."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any


NCCL_POLICIES = ("tuned", "inherit")
_POLICY_KEY = "nccl_policy"
_DIGEST_KEY = "nccl_environment_sha256"


def nccl_launch_provenance(policy: str, resolved: dict[str, str]) -> dict[str, str]:
    """Hash the worker environment after overrides and before workload startup."""
    encoded = json.dumps(resolved, sort_keys=True, separators=(",", ":")).encode("ascii")
    return {_POLICY_KEY: policy, _DIGEST_KEY: hashlib.sha256(encoded).hexdigest()}


def split_nccl_provenance(
    configuration: Any,
    *,
    required: bool,
) -> tuple[dict[str, Any], dict[str, str] | None]:
    """Separate the child-observed NCCL settings from the declared workload."""
    if not isinstance(configuration, dict):
        raise RuntimeError("NVSHMEM child configuration must be an object")

    workload = dict(configuration)
    provenance = {
        key: workload.pop(key) for key in (_POLICY_KEY, _DIGEST_KEY) if key in workload
    }
    if not provenance and not required:
        return workload, None
    if provenance.get(_POLICY_KEY) not in NCCL_POLICIES:
        raise RuntimeError("NVSHMEM child result is missing a valid NCCL policy")
    digest = provenance.get(_DIGEST_KEY)
    if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise RuntimeError("NVSHMEM child result is missing a valid NCCL environment digest")
    return workload, provenance


class NVSHMEMNCCLProvenanceMixin:
    """Publish the matched rank receipt through the existing benchmark hooks."""

    _nvshmem_nccl_provenance: dict[str, str] | None = None
    signature_equivalence_group: str | None = None
    signature_equivalence_ignore_fields: tuple[str, ...] | None = None

    def _set_nvshmem_nccl_provenance(
        self,
        workload: str,
        provenance: dict[str, str] | None,
    ) -> None:
        self._nvshmem_nccl_provenance = provenance
        if provenance is None:
            self.signature_equivalence_group = None
            self.signature_equivalence_ignore_fields = None
        else:
            policy = provenance[_POLICY_KEY]
            digest = provenance[_DIGEST_KEY]
            self.signature_equivalence_group = f"ch04.nvshmem.{workload}.nccl.v1/{policy}/{digest}"
            self.signature_equivalence_ignore_fields = ()

    def get_story_metadata(self) -> dict[str, Any] | None:
        getter = getattr(super(), "get_story_metadata", None)
        existing = getter() if callable(getter) else None
        if self._nvshmem_nccl_provenance is None:
            return existing
        return {**(existing or {}), "nvshmem_nccl": dict(self._nvshmem_nccl_provenance)}
