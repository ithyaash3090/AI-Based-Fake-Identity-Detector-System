import py_compile
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IGNORE_DIRS = {".git", "venv", ".venv", "__pycache__", ".pytest_cache"}
TEXT_EXTENSIONS = {".py", ".md", ".yml", ".yaml", ".txt"}

# Unicode ranges covering common emojis and pictographs
EMOJI_PATTERN = re.compile(
    "["
    "\U0001F300-\U0001F9FF"
    "\U0001FA00-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0000FE0F"
    "]",
    flags=re.UNICODE,
)


def _iter_repo_files(extensions: set[str]):
    for path in ROOT.rglob("*"):
        if any(part in IGNORE_DIRS for part in path.parts):
            continue
        if path.is_file() and path.suffix.lower() in extensions:
            yield path


def check_zero_emoji_compliance() -> tuple[bool, str]:
    """Ensure no emojis exist in source, docs, or workflow files."""
    violations = []
    for path in _iter_repo_files(TEXT_EXTENSIONS):
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for lineno, line in enumerate(content.splitlines(), start=1):
            if EMOJI_PATTERN.search(line):
                violations.append(f"{path.relative_to(ROOT)}:{lineno}")

    if violations:
        return False, "Emoji compliance failed at: " + ", ".join(violations)
    return True, "Zero-emoji compliance passed across all repository files."


def check_python_syntax() -> tuple[bool, str]:
    """Compile all Python files to catch syntax errors."""
    errors = []
    count = 0
    for path in _iter_repo_files({".py"}):
        count += 1
        try:
            py_compile.compile(str(path), doraise=True)
        except py_compile.PyCompileError as exc:
            errors.append(f"{path.relative_to(ROOT)}: {exc.msg}")

    if errors:
        return False, "Python syntax errors: " + "; ".join(errors)
    return True, f"Python syntax compilation passed ({count} files)."


def main() -> int:
    checks = [check_zero_emoji_compliance, check_python_syntax]
    all_ok = True
    for fn in checks:
        ok, msg = fn()
        print(msg)
        if not ok:
            all_ok = False
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
