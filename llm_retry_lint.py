"""llm-retry-lint: Static AST linter for LLM client error-handling anti-patterns.

Detects five mechanically checkable anti-patterns identified in our 300-app empirical study:
  LLM001  missing-timeout      LLM client or call without an explicit `timeout=` parameter
  LLM002  bare-except-retry    Retry loop catching bare `except:` or `except Exception:` (retries permanent 4xx errors)
  LLM003  nested-retries       Application-level retry loop/decorator around OpenAI/Anthropic SDK without `max_retries=0`
  LLM004  silent-fallback      Exception handler around an LLM call returning `None`, `""`, `{}`, `[]`, or a literal constant
  LLM005  no-backoff-retry     Retry loop around an LLM call with no sleep/backoff delay between attempts
"""
from __future__ import annotations
import ast, dataclasses, json, os, sys
from typing import Iterable, List, Optional, Set

SDK_CLIENT_CTORS = {"OpenAI", "AsyncOpenAI", "Anthropic", "AsyncAnthropic", "AzureOpenAI", "AsyncAzureOpenAI"}
LLM_CALL_ATTRS = {"create", "invoke", "ainvoke", "completion", "acompletion", "generate_content", "generate_content_async", "chat"}
RETRY_DECORATORS = {"retry", "retrying", "on_exception", "on_predicate", "backoff"}
SLEEP_NAMES = {"sleep", "asleep"}


@dataclasses.dataclass
class Finding:
    rule: str
    severity: str
    path: str
    line: int
    message: str


def _call_name(node: ast.Call) -> str:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return ""


def _kw_names(node: ast.Call) -> Set[str]:
    return {kw.arg for kw in node.keywords if kw.arg is not None}


def _kw_value(node: ast.Call, name: str) -> Optional[ast.AST]:
    for kw in node.keywords:
        if kw.arg == name:
            return kw.value
    return None


def _contains_llm_call(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            nm = _call_name(sub)
            if nm in LLM_CALL_ATTRS or nm in SDK_CLIENT_CTORS:
                return True
    return False


def _contains_sleep(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call) and _call_name(sub) in SLEEP_NAMES:
            return True
    return False


def _is_bare_or_exception_handler(h: ast.ExceptHandler) -> bool:
    if h.type is None:
        return True
    if isinstance(h.type, ast.Name) and h.type.id in ("Exception", "BaseException"):
        return True
    if isinstance(h.type, ast.Tuple):
        return any(isinstance(e, ast.Name) and e.id in ("Exception", "BaseException") for e in h.type.elts)
    return False


def _is_silent_return(stmt: ast.stmt) -> bool:
    if isinstance(stmt, ast.Return):
        v = stmt.value
        if v is None:
            return True
        if isinstance(v, ast.Constant) and (v.value is None or v.value == "" or isinstance(v.value, (int, float, bool))):
            return True
        if isinstance(v, (ast.Dict, ast.List, ast.Tuple)) and len(v.elts if hasattr(v, "elts") else v.keys) == 0:
            return True
    return False


def _has_raise(stmts: Iterable[ast.stmt]) -> bool:
    for s in stmts:
        for sub in ast.walk(s):
            if isinstance(sub, ast.Raise):
                return True
    return False


def lint_source(source: str, path: str = "<string>") -> List[Finding]:
    try:
        tree = ast.parse(source, filename=path)
    except SyntaxError:
        return []

    findings: List[Finding] = []

    # Track SDK clients initialized without max_retries=0 or without timeout=
    sdk_has_default_retries = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            nm = _call_name(node)
            if nm in SDK_CLIENT_CTORS:
                kws = _kw_names(node)
                if "timeout" not in kws:
                    findings.append(Finding(
                        "LLM001", "warning", path, node.lineno,
                        f"{nm}() instantiated without explicit timeout= (defaults to 600 s in OpenAI/Anthropic SDKs)."
                    ))
                mr = _kw_value(node, "max_retries")
                if mr is None or not (isinstance(mr, ast.Constant) and mr.value == 0):
                    sdk_has_default_retries = True

    # Check loops with try/except around LLM calls
    for node in ast.walk(tree):
        if isinstance(node, (ast.For, ast.While)):
            if not _contains_llm_call(node):
                continue
            has_try = any(isinstance(sub, ast.Try) for sub in ast.walk(node))
            if not has_try:
                continue
            if sdk_has_default_retries:
                findings.append(Finding(
                    "LLM003", "error", path, node.lineno,
                    "Application retry loop wraps an LLM SDK client whose built-in retries are not disabled (set max_retries=0)."
                ))
            if not _contains_sleep(node):
                findings.append(Finding(
                    "LLM005", "warning", path, node.lineno,
                    "Retry loop around LLM call has no sleep/backoff delay between attempts."
                ))
            for sub in ast.walk(node):
                if isinstance(sub, ast.Try) and _contains_llm_call(sub):
                    for h in sub.handlers:
                        if _is_bare_or_exception_handler(h):
                            findings.append(Finding(
                                "LLM002", "error", path, h.lineno,
                                "Retry loop catches bare except/Exception; permanent 4xx errors will be retried unnecessarily."
                            ))

        # Decorated retry functions (tenacity / backoff)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if any(
                (isinstance(d, ast.Call) and _call_name(d) in RETRY_DECORATORS)
                or (isinstance(d, ast.Name) and d.id in RETRY_DECORATORS)
                or (isinstance(d, ast.Attribute) and d.attr in RETRY_DECORATORS)
                for d in node.decorator_list
            ):
                if _contains_llm_call(node) and sdk_has_default_retries:
                    findings.append(Finding(
                        "LLM003", "error", path, node.lineno,
                        f"Retry-decorated function '{node.name}' calls an LLM SDK without max_retries=0 (nested retries)."
                    ))

        # Silent fallback in try/except around LLM call
        if isinstance(node, ast.Try) and _contains_llm_call(node):
            for h in node.handlers:
                if not _has_raise(h.body) and any(_is_silent_return(s) for s in h.body):
                    findings.append(Finding(
                        "LLM004", "warning", path, h.lineno,
                        "Exception handler around LLM call silently returns None/empty/constant without propagating failure."
                    ))

    # Deduplicate by (rule, line)
    seen = set()
    uniq = []
    for f in findings:
        key = (f.rule, f.line)
        if key not in seen:
            seen.add(key)
            uniq.append(f)
    return uniq


def lint_path(target: str) -> List[Finding]:
    results: List[Finding] = []
    if os.path.isfile(target):
        with open(target, encoding="utf-8", errors="ignore") as f:
            results.extend(lint_source(f.read(), target))
    else:
        for root, dirs, files in os.walk(target):
            dirs[:] = [d for d in dirs if d not in (".git", ".venv", "node_modules", "__pycache__", "tests", "test")]
            for fn in files:
                if fn.endswith(".py"):
                    p = os.path.join(root, fn)
                    with open(p, encoding="utf-8", errors="ignore") as f:
                        results.extend(lint_source(f.read(), p))
    return results


def main(argv: Optional[List[str]] = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    json_out = "--json" in args
    targets = [a for a in args if not a.startswith("-")] or ["."]
    all_findings: List[Finding] = []
    for t in targets:
        all_findings.extend(lint_path(t))
    if json_out:
        print(json.dumps([dataclasses.asdict(f) for f in all_findings], indent=2))
    else:
        for f in all_findings:
            print(f"{f.path}:{f.line}: [{f.rule}] ({f.severity}) {f.message}")
    return 1 if any(f.severity == "error" for f in all_findings) else 0


if __name__ == "__main__":
    raise SystemExit(main())
