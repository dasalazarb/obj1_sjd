"""Identity and storage for the active Effective cache."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
from .run_identity import build_identity, executable_source_hashes
from .settings import digest, write_json


def _active_cache_identity(cfg, resources):
    """Invalidate inference reuse when semantic code, rules or resources change."""
    compatibility = cfg.get("active_cache_compatibility", {})
    source = executable_source_hashes() if compatibility else {}
    if compatibility and all(source.get(name) == hashes["current"]
                             for name, hashes in compatibility.items()):
        # This release changes publication paths and leaves inference intact.
        # Recover the original identity only for the reviewed versions of the
        # modified files. All other code, resource and dependency checks apply.
        paths = dict(cfg["paths"])
        paths["output"] = paths.pop("historical_output")
        paths.pop("report", None)
        identity = build_identity({**cfg, "paths": paths}, resources, {})
        source.update({name: hashes["previous"] for name, hashes in compatibility.items()})
        identity["source"] = digest(source)
    else:
        identity = build_identity(cfg, resources, {})
    return digest(identity)


def _read_active_cache(path, identity):
    if not path.is_file() or path.is_symlink():
        return {}
    try:
        payload = json.loads(path.read_text())
        if payload.get("identity") == identity and isinstance(payload.get("values"), dict):
            return payload["values"]
    except (ValueError, OSError, AttributeError):
        pass
    return {}


def _write_active_cache(path, identity, values):
    """Private, atomic cache; never publish as a share artifact."""
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".cache-") as temp:
        staged = Path(temp) / path.name
        write_json(staged, {"identity": identity, "values": values})
        staged.chmod(0o600)
        staged.replace(path)
