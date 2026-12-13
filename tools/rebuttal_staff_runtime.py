"""Restore the archived scan-recovery entry points used by the frozen pipeline."""
from __future__ import annotations

import importlib.machinery
import importlib.util
import sys
import types

from rebuttal_common import ROOT, relative, sha256


def code_signature(code):
    constants = tuple(code_signature(v) if isinstance(v, types.CodeType) else v for v in code.co_consts)
    return (code.co_code, constants, code.co_names, code.co_varnames, code.co_argcount, code.co_kwonlyargcount, code.co_freevars, code.co_cellvars, code.co_exceptiontable)


def install_archived_staff_recovery():
    import traditional_omr_demo as current
    name = "rebuttal_archived_staff_runtime"
    path = ROOT / "tools_py311/traditional_omr_demo.pyc"
    loader = importlib.machinery.SourcelessFileLoader(name, str(path))
    spec = importlib.util.spec_from_loader(name, loader)
    archived = importlib.util.module_from_spec(spec)
    sys.modules[name] = archived
    loader.exec_module(archived)
    common = []
    for key, value in vars(current).items():
        if isinstance(value, types.FunctionType) and value.__module__ == current.__name__ and hasattr(archived, key):
            previous = getattr(archived, key)
            if code_signature(value.__code__) != code_signature(previous.__code__) or value.__defaults__ != previous.__defaults__ or value.__kwdefaults__ != previous.__kwdefaults__:
                raise RuntimeError(f"Current and archived shared function differ: {key}")
            common.append(key)
    names = ["find_staff_line_candidates_relaxed", "find_staff_line_candidates_morphological", "merge_staff_line_candidates", "group_staves_tolerant", "recover_complete_staves_by_template", "recover_staff_geometry_for_scans"]
    for key in names:
        if not hasattr(current, key):
            setattr(current, key, getattr(archived, key))
    return {"archive": relative(path), "archive_sha256": sha256(path), "restored_entrypoints": names, "shared_function_bytecode_and_defaults_identical": common,
            "purpose": "restore missing entry points from original archived runtime; shared source functions remain unchanged"}
