"""Lightweight shader macro preprocessor (vulnerable baseline)."""

from __future__ import annotations

import re

MAX_MACRO_DEPTH = 16
MAX_EXPANDED_CHARS = 65_536
MAX_MACROS = 128

_IDENT_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\b")
_DEFINE_RE = re.compile(r"^#define\s+([A-Za-z_][A-Za-z0-9_]*)(?:\(([^)]*)\))?(?:\s+(.*))?$")
_PARAM_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+?)\s*;?\s*$")


def _strip_line_comment(line: str) -> str:
    idx = line.find("//")
    return line[:idx] if idx >= 0 else line


def _expand_text(
    text: str,
    macros: dict[str, tuple[list[str] | None, str]],
) -> str:
    # VULNERABLE: no depth limit, no cycle detection, no output size limit.
    def repl(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in macros:
            return name
        params, body = macros[name]
        if params is not None:
            return name
        return _expand_text(body, macros)

    return _IDENT_RE.sub(repl, text)


def _substitute_func_macros(
    line: str,
    macros: dict[str, tuple[list[str] | None, str]],
) -> str:
    for name, (params, body) in macros.items():
        if params is None:
            continue
        pattern = re.compile(rf"\b{re.escape(name)}\s*\(([^)]*)\)")
        match = pattern.search(line)
        while match:
            raw_args = [a.strip() for a in match.group(1).split(",")] if match.group(1).strip() else []
            expanded = body
            for p_name, p_val in zip(params, raw_args):
                expanded = re.sub(rf"\b{re.escape(p_name)}\b", p_val, expanded)
            line = line[: match.start()] + expanded + line[match.end() :]
            match = pattern.search(line)
    return line


def preprocess_shader(source: str, defines: dict[str, str] | None = None) -> str:
    """Expand shader #define/#ifdef/#ifndef/#else/#endif directives."""
    macros: dict[str, tuple[list[str] | None, str]] = {}
    if defines:
        for key, val in defines.items():
            macros[str(key)] = (None, str(val))

    stack: list[tuple[bool, bool]] = []
    output_lines: list[str] = []

    def is_active() -> bool:
        return all(flag for flag, _ in stack)

    for raw_line in source.splitlines():
        line = _strip_line_comment(raw_line).strip()
        if not line:
            continue
        if line.startswith("#ifdef "):
            sym = line[len("#ifdef ") :].strip()
            cond = sym in macros
            stack.append((cond, cond))
            continue
        if line.startswith("#ifndef "):
            sym = line[len("#ifndef ") :].strip()
            cond = sym not in macros
            stack.append((cond, cond))
            continue
        if line == "#else":
            if stack:
                _, taken = stack.pop()
                stack.append((not taken, True))
            continue
        if line == "#endif":
            if stack:
                stack.pop()
            continue
        if not is_active():
            continue
        if line.startswith("#undef "):
            sym = line[len("#undef ") :].strip()
            macros.pop(sym, None)
            continue
        define_match = _DEFINE_RE.match(line)
        if define_match:
            name = define_match.group(1)
            raw_params = define_match.group(2)
            body = (define_match.group(3) or "").strip()
            params = [p.strip() for p in raw_params.split(",") if p.strip()] if raw_params is not None else None
            macros[name] = (params, body)
            continue
        with_funcs = _substitute_func_macros(line, macros)
        output_lines.append(_expand_text(with_funcs, macros))

    return "\n".join(output_lines)


def parse_shader_params(preprocessed: str) -> dict[str, float]:
    """Parse scalar shader parameters from preprocessed macro output."""
    params: dict[str, float] = {}
    for line in preprocessed.splitlines():
        match = _PARAM_RE.match(line)
        if not match:
            continue
        key = match.group(1)
        val_str = match.group(2).strip()
        try:
            params[key] = float(val_str)
        except ValueError:
            continue
    return params
