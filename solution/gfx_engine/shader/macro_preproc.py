"""Hardened shader macro preprocessor with depth, cycle, count, and size caps."""

from __future__ import annotations

import re
from dataclasses import dataclass

from gfx_engine.errors import ShaderMacroError

MAX_MACRO_DEPTH = 16
MAX_EXPANDED_CHARS = 65_536
MAX_MACROS = 128

_IDENT_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\b")
_DEFINE_RE = re.compile(r"^#define\s+([A-Za-z_][A-Za-z0-9_]*)(?:\(([^)]*)\))?(?:\s+(.*))?$")
_PARAM_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+?)\s*;?\s*$")


@dataclass
class _ExpandBudget:
    """Tracks cumulative emitted characters during bounded macro expansion."""

    total_chars: int = 0

    def charge(self, delta: int) -> None:
        self.total_chars += delta
        if self.total_chars > MAX_EXPANDED_CHARS:
            raise ShaderMacroError("Expanded shader output exceeds MAX_EXPANDED_CHARS")


def _strip_line_comment(line: str) -> str:
    idx = line.find("//")
    return line[:idx] if idx >= 0 else line


def _expand_func_call(
    name: str,
    params: list[str],
    body: str,
    line: str,
    macros: dict[str, tuple[list[str] | None, str]],
    depth: int,
    expanding: frozenset[str],
    budget: _ExpandBudget,
) -> tuple[str, bool]:
    pattern = re.compile(rf"\b{re.escape(name)}\s*\(([^)]*)\)")
    match = pattern.search(line)
    if not match:
        return line, False
    if name in expanding:
        raise ShaderMacroError(f"Recursive macro cycle detected for {name!r}")
    if depth >= MAX_MACRO_DEPTH:
        raise ShaderMacroError("Macro expansion depth exceeds MAX_MACRO_DEPTH")
    raw_args = [a.strip() for a in match.group(1).split(",")] if match.group(1).strip() else []
    if len(raw_args) != len(params):
        raise ShaderMacroError(f"Macro {name!r} argument count mismatch")
    substituted = body
    for p_name, p_val in zip(params, raw_args):
        substituted = re.sub(rf"\b{re.escape(p_name)}\b", p_val, substituted)
    expanded = _expand_text(substituted, macros, depth + 1, expanding | {name}, budget)
    updated = line[: match.start()] + expanded + line[match.end() :]
    if len(updated) > MAX_EXPANDED_CHARS:
        raise ShaderMacroError("Expanded shader line exceeds MAX_EXPANDED_CHARS")
    return updated, True


def _expand_text(
    text: str,
    macros: dict[str, tuple[list[str] | None, str]],
    depth: int,
    expanding: frozenset[str],
    budget: _ExpandBudget,
) -> str:
    parts: list[str] = []
    pos = 0
    for match in _IDENT_RE.finditer(text):
        lit = text[pos : match.start()]
        if lit:
            budget.charge(len(lit))
            parts.append(lit)
        name = match.group(1)
        pos = match.end()
        if name not in macros:
            budget.charge(len(name))
            parts.append(name)
            continue
        params, body = macros[name]
        if params is not None:
            budget.charge(len(name))
            parts.append(name)
            continue
        if name in expanding:
            raise ShaderMacroError(f"Recursive macro cycle detected for {name!r}")
        if depth >= MAX_MACRO_DEPTH:
            raise ShaderMacroError("Macro expansion depth exceeds MAX_MACRO_DEPTH")
        parts.append(_expand_text(body, macros, depth + 1, expanding | {name}, budget))
    tail = text[pos:]
    if tail:
        budget.charge(len(tail))
        parts.append(tail)
    return "".join(parts)


def _expand_line(
    line: str,
    macros: dict[str, tuple[list[str] | None, str]],
    budget: _ExpandBudget,
) -> str:
    current = line
    rounds = 0
    changed = True
    while changed:
        changed = False
        for name, (params, body) in macros.items():
            if params is None:
                continue
            current, hit = _expand_func_call(name, params, body, current, macros, rounds, frozenset(), budget)
            if hit:
                changed = True
                rounds += 1
                if rounds > MAX_MACRO_DEPTH:
                    raise ShaderMacroError("Macro expansion depth exceeds MAX_MACRO_DEPTH")
                break
    return _expand_text(current, macros, 0, frozenset(), budget)


def _handle_directive(
    line: str,
    macros: dict[str, tuple[list[str] | None, str]],
    stack: list[tuple[bool, bool]],
) -> bool:
    if line.startswith("#ifdef "):
        sym = line[len("#ifdef ") :].strip()
        cond = sym in macros
        stack.append((cond, cond))
        return True
    if line.startswith("#ifndef "):
        sym = line[len("#ifndef ") :].strip()
        cond = sym not in macros
        stack.append((cond, cond))
        return True
    if line == "#else":
        if not stack:
            raise ShaderMacroError("Unmatched #else directive")
        _, taken = stack.pop()
        stack.append((not taken, True))
        return True
    if line == "#endif":
        if not stack:
            raise ShaderMacroError("Unmatched #endif directive")
        stack.pop()
        return True
    return False


def _register_define(line: str, macros: dict[str, tuple[list[str] | None, str]]) -> None:
    match = _DEFINE_RE.match(line)
    if not match:
        raise ShaderMacroError("Malformed #define directive")
    name = match.group(1)
    if name not in macros and len(macros) >= MAX_MACROS:
        raise ShaderMacroError("Macro table exceeds MAX_MACROS")
    raw_params = match.group(2)
    body = (match.group(3) or "").strip()
    params = [p.strip() for p in raw_params.split(",") if p.strip()] if raw_params is not None else None
    macros[name] = (params, body)


def preprocess_shader(source: str, defines: dict[str, str] | None = None) -> str:
    """Expand shader macros with strict count, depth, cycle, and output limits."""
    macros: dict[str, tuple[list[str] | None, str]] = {}
    if defines:
        if len(defines) > MAX_MACROS:
            raise ShaderMacroError("Initial defines exceed MAX_MACROS")
        for key, val in defines.items():
            macros[str(key)] = (None, str(val))

    stack: list[tuple[bool, bool]] = []
    output_lines: list[str] = []
    total_output_chars = 0

    for raw_line in source.splitlines():
        line = _strip_line_comment(raw_line).strip()
        if not line:
            continue
        if _handle_directive(line, macros, stack):
            continue
        if not all(flag for flag, _ in stack):
            continue
        if line.startswith("#undef "):
            macros.pop(line[len("#undef ") :].strip(), None)
            continue
        if line.startswith("#define"):
            _register_define(line, macros)
            continue
        line_budget = _ExpandBudget(total_chars=total_output_chars)
        expanded = _expand_line(line, macros, line_budget)
        total_output_chars += len(expanded) + (1 if output_lines else 0)
        if total_output_chars > MAX_EXPANDED_CHARS:
            raise ShaderMacroError("Expanded shader output exceeds MAX_EXPANDED_CHARS")
        output_lines.append(expanded)

    if stack:
        raise ShaderMacroError("Unclosed conditional macro directive")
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
