"""File reader module — safe, read-only access to local text files.

Rules: extension allowlist, size cap, never executes anything.
Summaries and code explanations use the LLM when one is online and
degrade to offline analysis (AST for Python) when not.
"""

import ast
from pathlib import Path

from .base import Module, ModuleStatus

ALLOWED_EXTENSIONS = {".txt", ".md", ".py", ".json", ".csv"}
MAX_BYTES = 200_000
PREVIEW_LINES = 40
MAX_FIND_HITS = 20


class FilesModule(Module):
    name = "files"
    description = "read-only file access: " + " ".join(sorted(ALLOWED_EXTENSIONS))

    def _load(self, path: str) -> tuple[str | None, str | None, Path]:
        """Returns (content, error_message, resolved_path)."""
        p = Path(path).expanduser()
        if not p.exists():
            return None, f"I cannot find any file at {p}, sir.", p
        if not p.is_file():
            return None, f"{p} is a directory, sir, not a file.", p
        if p.suffix.lower() not in ALLOWED_EXTENSIONS:
            allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
            return None, (f"I only read {allowed} files, sir — "
                          f"{p.suffix or 'that'} is off the menu."), p
        try:
            raw = p.read_bytes()[:MAX_BYTES]
            return raw.decode("utf-8", errors="replace"), None, p
        except OSError as exc:
            return None, f"That file resists reading, sir ({exc}).", p

    def read_file(self, path: str) -> str:
        content, error, p = self._load(path)
        if error:
            return error
        lines = content.splitlines()
        shown = lines[:PREVIEW_LINES]
        header = f"{p.name} — {len(lines)} lines, {len(content):,} chars, sir:"
        body = "\n".join(f"  {i:>4} │ {line}" for i, line in enumerate(shown, 1))
        if len(lines) > PREVIEW_LINES:
            body += f"\n  … {len(lines) - PREVIEW_LINES} more lines not shown."
        return f"{header}\n{body}"

    def find(self, path: str, keyword: str) -> str:
        content, error, p = self._load(path)
        if error:
            return error
        k = keyword.strip().lower()
        hits = [
            (i, line) for i, line in enumerate(content.splitlines(), 1)
            if k in line.lower()
        ]
        if not hits:
            return f"No line of {p.name} mentions {keyword!r}, sir."
        lines = [f"{keyword!r} appears on {len(hits)} line(s) of {p.name}, sir:"]
        lines += [f"  {i:>4} │ {line.strip()}" for i, line in hits[:MAX_FIND_HITS]]
        if len(hits) > MAX_FIND_HITS:
            lines.append(f"  … and {len(hits) - MAX_FIND_HITS} more.")
        return "\n".join(lines)

    def summarize(self, path: str, brain=None) -> str:
        content, error, p = self._load(path)
        if error:
            return error
        if brain is not None and brain.active.name != "reflex-core":
            try:
                return brain.chat(
                    f"Summarize this file ({p.name}) in at most four "
                    f"sentences:\n\n{content[:8000]}"
                )
            except Exception:
                pass  # brain hiccup → offline digest below
        lines = content.splitlines()
        words = len(content.split())
        preview = " / ".join(line.strip() for line in lines[:3] if line.strip())
        return (
            f"Offline digest of {p.name}, sir: {len(lines)} lines, "
            f"{words:,} words. It opens with: “{preview[:200]}”."
        )

    def explain_code(self, path: str, brain=None) -> str:
        content, error, p = self._load(path)
        if error:
            return error
        if p.suffix.lower() != ".py":
            return self.summarize(path, brain)

        report = [f"Code analysis of {p.name}, sir:"]
        try:
            tree = ast.parse(content)
        except SyntaxError as exc:
            return (f"{p.name} does not parse as valid Python, sir "
                    f"(line {exc.lineno}: {exc.msg}).")

        doc = ast.get_docstring(tree)
        if doc:
            report.append(f"  • purpose: {doc.splitlines()[0]}")
        imports = sorted({
            (n.names[0].name if isinstance(n, ast.Import) else n.module or "")
            .split(".")[0]
            for n in ast.walk(tree)
            if isinstance(n, (ast.Import, ast.ImportFrom))
        } - {""})
        if imports:
            report.append(f"  • dependencies: {', '.join(imports)}")
        classes = [n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
        functions = [
            n.name for n in ast.walk(tree)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        ]
        if classes:
            report.append(f"  • classes: {', '.join(classes[:10])}")
        if functions:
            report.append(f"  • functions: {', '.join(functions[:15])}")

        issues = []
        bare_excepts = sum(
            1 for n in ast.walk(tree)
            if isinstance(n, ast.ExceptHandler) and n.type is None
        )
        if bare_excepts:
            issues.append(f"{bare_excepts} bare except clause(s)")
        todos = content.count("TODO") + content.count("FIXME")
        if todos:
            issues.append(f"{todos} TODO/FIXME marker(s)")
        if issues:
            report.append(f"  • possible issues: {'; '.join(issues)}")

        if brain is not None and brain.active.name != "reflex-core":
            try:
                narrative = brain.chat(
                    f"In two or three sentences, explain what this Python "
                    f"file does:\n\n{content[:8000]}"
                )
                report.append(f"  • in plain words: {narrative}")
            except Exception:
                pass  # AST report above stands on its own
        return "\n".join(report)

    def status(self) -> ModuleStatus:
        return ModuleStatus(
            self.name, True,
            "read-only: " + " ".join(sorted(e.lstrip('.') for e in ALLOWED_EXTENSIONS)),
        )
