"""WebUI backend package (separated HTTP server, workspace scanner, actions, jobs, config)."""

from __future__ import annotations

from typing import Any

_EXPORTS = {
    "ROOT": (".common", "ROOT"),
    "FRONTEND_DIR": (".common", "FRONTEND_DIR"),
    "STATIC_DIR": (".common", "STATIC_DIR"),
    "build_command": (".actions", "build_command"),
    "read_calib": (".config_io", "read_calib"),
    "update_calib_yaml": (".config_io", "update_calib_yaml"),
    "Job": (".jobs", "Job"),
    "JobManager": (".jobs", "JobManager"),
    "scan_workspace": (".workspace", "scan_workspace"),
    "list_stage_items": (".workspace", "list_stage_items"),
    "list_shard_rows": (".workspace", "list_shard_rows"),
    "get_train_acceptance": (".workspace", "get_train_acceptance"),
    "get_train_diagnosis": (".workspace", "get_train_diagnosis"),
    "make_handler": (".server", "make_handler"),
    "main": (".server", "main"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        import importlib

        mod_name, attr = _EXPORTS[name]
        module = importlib.import_module(mod_name, __name__)
        return getattr(module, attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
