"""Check an overlaid tree without importing it.

    python overlay/static_check.py <tree> [--report FILE] [--explain MODULE]

The wheel is Linux/CUDA-only, so the build machine cannot import it. These
checks read the source instead and catch the ways the overlay can ship a
package that builds and installs but is broken or weaker:

1. Startup path. Starting from the modules `sglang serve` loads, follow every
   module-level import of an sglang module (the same edges Python follows on
   import). Inside that set, a module-level import of a removed distribution
   or of a deleted sglang module would crash the server on ImportError.
   Imports inside functions, inside a module-level `try:` or under
   `if TYPE_CHECKING:` do not run at import and are not followed. The model
   and processor registries import every file in their package by pkgutil, so
   every file left there is a root as well.

2. Every `from sglang.x import name` on that path resolves.

3. The hardening edits are still in place (MUST_CONTAIN / MUST_NOT_CONTAIN):
   an anchor can match after upstream changed what surrounds it.

`--explain MOD[,MOD...]` prints the import chain from a root to each module.
`--third-party FILE` writes every third-party top-level package imported at
module level on the startup path (JSON: name -> first file:line). Only an
install can tell whether each is provided: a dependency upstream never
declared and used to get through a removed one (dill, jsonschema) is
invisible here. tests/smoke_linux.py checks the list against the install.
Exit status is non-zero on any finding.
"""
from __future__ import annotations

import ast
import sys
from collections import deque
from pathlib import Path

from removed import DELETED_DIRS, REMOVED_IMPORTS, RUST_EXTENSIONS_REMOVED

ROOT = Path(sys.argv[1]).resolve()
report = Path(sys.argv[sys.argv.index("--report") + 1]) if "--report" in sys.argv else None
explain = sys.argv[sys.argv.index("--explain") + 1].split(",") if "--explain" in sys.argv else None
third_party_out = Path(sys.argv[sys.argv.index("--third-party") + 1]) if "--third-party" in sys.argv else None

# What `sglang serve` / `python -m sglang.launch_server` load, in the API
# server process and in the scheduler / detokenizer subprocesses.
ROOTS = (
    "sglang.cli.main",
    "sglang.launch_server",
    "sglang.srt.entrypoints.http_server",
    "sglang.srt.entrypoints.engine",
    "sglang.srt.managers.scheduler",
    "sglang.srt.managers.tokenizer_manager",
    "sglang.srt.managers.detokenizer_manager",
    "sglang.srt.managers.multimodal_processor",
    "sglang.srt.model_executor.model_runner",
    "sglang.srt.hf_transformers.config",
    "sglang.srt.function_call.function_call_parser",
    "sglang.srt.parser.reasoning_parser",
)
# Packages whose every module is imported at startup by a registry.
REGISTRY_PACKAGES = ("sglang.srt.models", "sglang.srt.multimodal.processors")

findings: list[str] = []


def module_path(mod: str) -> Path | None:
    base = ROOT / mod.replace(".", "/")
    if base.with_suffix(".py").is_file():
        return base.with_suffix(".py")
    if (base / "__init__.py").is_file():
        return base / "__init__.py"
    return None


def is_package(mod: str) -> bool:
    return (ROOT / mod.replace(".", "/") / "__init__.py").is_file()


def import_time_nodes(tree: ast.Module):
    """Yield (node, guarded) for import statements that run on import."""

    def walk(body, guarded: bool):
        for node in body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                yield node, guarded
            elif isinstance(node, ast.Try):
                yield from walk(node.body, True)
                for h in node.handlers:
                    yield from walk(h.body, guarded)
                yield from walk(node.orelse, guarded)
                yield from walk(node.finalbody, guarded)
            elif isinstance(node, ast.If):
                t = node.test
                tc = (isinstance(t, ast.Name) and t.id == "TYPE_CHECKING") or (
                    isinstance(t, ast.Attribute) and t.attr == "TYPE_CHECKING")
                if not tc:
                    # Platform branches (`if is_cuda():`) run on the target;
                    # follow both arms but treat them as guarded for removed
                    # third-party imports only if the test is an availability check.
                    fn = t.func if isinstance(t, ast.Call) else None
                    name = fn.id if isinstance(fn, ast.Name) else fn.attr if isinstance(fn, ast.Attribute) else ""
                    avail = name.startswith(("has_", "is_package_available")) or (
                        name.startswith("is_") and name.endswith("_available"))
                    yield from walk(node.body, guarded or avail)
                yield from walk(node.orelse, guarded)
            elif isinstance(node, ast.With):
                yield from walk(node.body, guarded)

    yield from walk(tree.body, False)


def resolve_from(mod: str, node: ast.ImportFrom) -> str | None:
    if node.level == 0:
        return node.module
    pkg = mod if is_package(mod) else mod.rpartition(".")[0]
    parts = pkg.split(".")
    if node.level > 1:
        parts = parts[: len(parts) - (node.level - 1)]
    return ".".join(parts + ([node.module] if node.module else []))


_parsed: dict[str, ast.Module | None] = {}


def parse(mod: str) -> ast.Module | None:
    if mod not in _parsed:
        p = module_path(mod)
        if p is None:
            _parsed[mod] = None
        else:
            try:
                _parsed[mod] = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
            except SyntaxError as e:
                findings.append(f"{p.relative_to(ROOT)}: does not parse: {e}")
                _parsed[mod] = None
    return _parsed[mod]


def defined_names(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(n.name)
        elif isinstance(n, ast.Assign):
            for tg in n.targets:
                for x in ast.walk(tg):
                    if isinstance(x, ast.Name):
                        names.add(x.id)
        elif isinstance(n, (ast.AnnAssign, ast.AugAssign)) and isinstance(n.target, ast.Name):
            names.add(n.target.id)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for a in n.names:
                names.add((a.asname or a.name).split(".")[0])
        elif isinstance(n, ast.Call) and getattr(n.func, "id", "") == "globals":
            names.add("*")
    return names


def removed_hit(module: str) -> str | None:
    for name in REMOVED_IMPORTS:
        if module == name or module.startswith(name + "."):
            return name
    return None


def deleted_sglang(module: str) -> str | None:
    for d in DELETED_DIRS:
        dotted = d.replace("/", ".")
        if module == dotted or module.startswith(dotted + "."):
            return dotted
    return None


roots = [r for r in ROOTS]
for pkg in REGISTRY_PACKAGES:
    d = ROOT / pkg.replace(".", "/")
    roots += [f"{pkg}.{p.stem}" for p in sorted(d.glob("*.py")) if p.stem != "__init__"]

parent: dict[str, str | None] = {}
queue: deque[str] = deque()
third_party: dict[str, str] = {}


def visit(mod: str, frm: str | None) -> None:
    # Importing a.b.c runs a/__init__, a/b/__init__ first.
    parts = mod.split(".")
    for i in range(1, len(parts) + 1):
        m = ".".join(parts[:i])
        if m not in parent and module_path(m) is not None:
            parent[m] = frm
            queue.append(m)


for r in roots:
    if module_path(r) is None:
        findings.append(f"root module {r} is missing")
    visit(r, None)

while queue:
    mod = queue.popleft()
    tree = parse(mod)
    if tree is None:
        continue
    rel = module_path(mod).relative_to(ROOT).as_posix()
    for node, guarded in import_time_nodes(tree):
        targets: list[tuple[str, list[str]]] = []
        if isinstance(node, ast.Import):
            targets = [(a.name, []) for a in node.names]
        else:
            base = resolve_from(mod, node)
            if base is None:
                continue
            targets = [(base, [a.name for a in node.names])]
        for target, names in targets:
            hit = removed_hit(target)
            if hit and not guarded:
                findings.append(f"{rel}:{node.lineno}: module-level import of removed `{hit}` ({target})")
            if not target.startswith("sglang"):
                top = target.split(".")[0]
                if not guarded and top not in sys.stdlib_module_names and top != "__future__":
                    third_party.setdefault(top, f"{rel}:{node.lineno}")
                continue
            gone = deleted_sglang(target)
            if gone and not guarded:
                findings.append(f"{rel}:{node.lineno}: module-level import of deleted {gone} ({target})")
                continue
            if guarded:
                continue
            if module_path(target) is None:
                # `from sglang.x import y` where x is a namespace dir.
                if not (ROOT / target.replace(".", "/")).is_dir():
                    findings.append(f"{rel}:{node.lineno}: no module {target}")
                    continue
            visit(target, mod)
            tgt_tree = parse(target)
            defined = defined_names(tgt_tree) if tgt_tree is not None else set()
            for n in names:
                if n == "*":
                    continue
                sub = f"{target}.{n}"
                if module_path(sub) is not None:
                    visit(sub, mod)
                elif tgt_tree is not None and n not in defined and "*" not in defined and "__getattr__" not in defined:
                    findings.append(f"{rel}:{node.lineno}: {target} has no `{n}`")

if explain:
    for target in explain:
        chain = [target]
        while parent.get(chain[-1]):
            chain.append(parent[chain[-1]])
        print(" <- ".join(chain) if target in parent else f"{target}: not on the startup path")
    sys.exit(0)

for d in DELETED_DIRS:
    if (ROOT / d).exists():
        findings.append(f"{d}/: should have been deleted")
for so in RUST_EXTENSIONS_REMOVED:
    left = list((ROOT / "sglang/srt/rust_extensions").glob(f"{so}.*so"))
    if left:
        findings.append(f"{left[0].relative_to(ROOT)}: should have been deleted")

# ── Hardening still in place ──────────────────────────────────────────────
try:
    from hardening import MUST_CONTAIN, MUST_NOT_CONTAIN
except ImportError:  # before the overlay defines them
    MUST_CONTAIN, MUST_NOT_CONTAIN = {}, {}
for rel, needles in MUST_NOT_CONTAIN.items():
    p = ROOT / rel
    text = p.read_text(encoding="utf-8") if p.exists() else ""
    for n in needles:
        if n in text:
            findings.append(f"{rel}: still contains {n!r}")
for rel, needles in MUST_CONTAIN.items():
    p = ROOT / rel
    if not p.exists():
        findings.append(f"{rel}: missing file")
        continue
    text = p.read_text(encoding="utf-8")
    for n in needles:
        if n not in text:
            findings.append(f"{rel}: missing {n!r}")

if third_party_out:
    import json
    third_party_out.write_text(json.dumps(dict(sorted(third_party.items())), indent=1) + "\n",
                               encoding="utf-8")

findings = list(dict.fromkeys(findings))
summary = f"static check: {len(parent)} modules on the startup path, {len(findings)} finding(s)"
print(summary)
for f in findings:
    print(f"  - {f}")
if report:
    report.write_text(summary + "\n" + "".join(f"  - {f}\n" for f in findings), encoding="utf-8")
sys.exit(1 if findings else 0)
