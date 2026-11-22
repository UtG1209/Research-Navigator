"""The improver's editable surface and its enforcement (Task 15, hard rules 3 and 4).

Deny by default. A proposal is one unified diff touching exactly one allowlisted file with one hunk. Three lines
of defence: check_diff (strict parse; every path, old and new, must be allowed and not protected), git apply in a
COPY of the working tree whose protected files are read-only (lock_protected), then a sha256 manifest of every
file outside the allowlist, compared after apply (and again by the caller after the dev evaluation). The chmod
lock is a tripwire only (a process can still unlink in a writable dir, and root ignores modes): the diff check
and the manifest are the real enforcement.
"""
import hashlib
import math
import os
import re
import shutil
import stat
import subprocess
import tempfile
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

import yaml

# Must equal navigator.systems.arc_runner.OVERRIDE_KEYS (tested); duplicated so this module never imports the runner.
OVERRIDE_KEYS = ("knowledge_extract", "literature_screen", "problem_decompose", "search_strategy", "synthesis",
                 "topic_init")
C_CONFIG = "navigator/config/C.yaml"
DEFAULT_ALLOWLIST = [f"navigator/loop/overrides/{k}.md" for k in OVERRIDE_KEYS] + [C_CONFIG]
# C.yaml keys ARC reads on the stage 1-8 path, with (type, low, high) bounds, inclusive. Nothing from the llm,
# literature_search, security, prompts or navigator sections. Paths are under vendor/AutoResearchClaw/.
CONFIG_BOUNDS = {
    # int: researchclaw/config.py:143 (int field), :963 (int(...) at load). Default 10 in our C.yaml and in
    # config.researchclaw.example.yaml:9. Read on stages 1-8 only as the "Daily paper target" text of the stage 1
    # prompt (pipeline/stage_impls/_topic.py:84) and the placeholder fallback size (_literature.py:581, a path
    # arc_runner refuses). Bounds [default/2, default*2].
    "research.daily_paper_count": (int, 5, 20),
    # float: config.py:144 (float field), :964 (float(...) at load). Default 4.0 (example yaml :10). Rendered as
    # "Threshold" text into the stage 1 (_topic.py:83) and stage 5 screening prompts (_literature.py:760,
    # prompts.default.yaml:184); ARC's quality scale is the 1-10 rubric (prompts.default.yaml:316,341).
    # Bounds [default/2, default*2], inside 1-10.
    "research.quality_threshold": (float, 2.0, 8.0),
}
ALLOWED_CONFIG_KEYS = set(CONFIG_BOUNDS)
# Never editable, whatever allowlist a caller passes. Matched casefolded; fnmatch "*" also matches "/".
PROTECTED = ("navigator/scoring/*", "navigator/guards/*", "navigator/loop/*.py", "navigator/loop/*.txt",
             "navigator/loop/overrides/readme.md", "navigator/topics/*", "navigator/integrity/*",
             "navigator/isolation/*", "navigator/search/*", "navigator/systems/*", "navigator/labeling/*",
             "navigator/lessons/*", "navigator/config/base.yaml", "navigator/config/a.yaml",
             "navigator/config/b.yaml", "navigator/config/*.py", "navigator/llm*.py", "navigator/ratelimit.py",
             "navigator/types.py", "navigator/__init__.py", "docker/*", "vendor/*", "runs/*", "tests/*", "scripts/*",
             "docs/*", "*threshold.json", "*frozen.json", "*overfit.jsonl", ".*", "*/.*", "pyproject.toml",
             "uv.lock", "claude.md", "decisions.md", "error.md")
MAX_DIFF_BYTES = 20 * 1024
# ASCII only, no segment starting with "." (no dotfiles, "." or ".."), no spaces, NUL or newlines: this also rules
# out Unicode lookalikes and NFKC tricks.
_PATH = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*(?:/[A-Za-z0-9_][A-Za-z0-9_.-]*)*")
_HUNK = re.compile(r"@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@(?: .*)?")
_COPY_SKIP_TOP = {".git", ".venv", "runs", "cache", ".pytest_cache", ".superpowers"}
_MANIFEST_SKIP_TOP = {".git", "runs"}  # runs/ holds the overfit log, which nothing here may open


class RejectedChange(ValueError):
    pass


class DisallowedChange(RejectedChange):
    pass


class EmptyDiff(RejectedChange):
    pass


class NotSingleChange(RejectedChange):
    pass


class OversizeDiff(RejectedChange):
    pass


class ProtectedFileChanged(RuntimeError):
    pass


class ApplyFailed(RuntimeError):
    pass


@dataclass
class ChangedFile:
    old_path: str | None  # None: new file
    new_path: str | None  # None: deleted file


def is_protected(rel: str) -> bool:
    return any(fnmatchcase(rel.casefold(), p) for p in PROTECTED)


def is_editable(rel: str, allowed: list[str]) -> bool:
    return any(fnmatchcase(rel, p) for p in allowed) and not is_protected(rel)


def safe_path(rel: str, allowed: list[str], repo_root: Path) -> Path:
    """repo_root / rel if rel is an allowed, unprotected, plain path with no symlink on the way; else raises."""
    if not _PATH.fullmatch(rel):
        raise DisallowedChange(f"unsafe path {rel!r}")
    if is_protected(rel):
        raise DisallowedChange(f"protected path {rel}")
    if not is_editable(rel, allowed):
        raise DisallowedChange(f"path not on the allowlist: {rel}")
    root = Path(repo_root).resolve()
    cur = root
    for part in rel.split("/"):
        cur = cur / part
        if cur.is_symlink():
            raise DisallowedChange(f"symlink on the path of {rel}: {cur.relative_to(root)}")
    if cur.resolve() != cur:
        raise DisallowedChange(f"{rel} resolves outside its own path")
    return cur


def _parse(diff: str) -> list[dict]:
    """Sections of a unified or git diff: {"paths": set, "old", "new", "hunks"}. Strict: unknown lines raise."""
    lines = diff.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    sections, cur, i = [], None, 0

    def bad(why):
        raise DisallowedChange(f"malformed diff line {i + 1}: {why}: {lines[i][:80]!r}")

    def strip(p: str, prefix: str) -> str | None:
        if p == "/dev/null":
            return None
        if not p.startswith(prefix):
            bad(f"path must start with {prefix} (no absolute or unprefixed paths)")
        return p[len(prefix):]

    def new_section():
        s = {"paths": set(), "old": None, "new": None, "minus": False, "plus": False, "hunks": 0,
             "mode_change": False}
        sections.append(s)
        return s

    while i < len(lines):
        ln = lines[i]
        if ln.startswith("diff --git "):
            parts = ln.split(" ")
            if len(parts) != 4:
                bad("expected 'diff --git a/X b/Y'")
            cur = new_section()
            cur["old"], cur["new"] = strip(parts[2], "a/"), strip(parts[3], "b/")
            cur["paths"] |= {cur["old"], cur["new"]}
        elif ln.startswith("--- "):
            if cur is None or cur["minus"]:
                cur = new_section()  # plain unified diff without a git header
            cur["minus"], cur["old"] = True, strip(ln[4:], "a/")
            cur["paths"].add(cur["old"])
        elif ln.startswith("+++ "):
            if cur is None or not cur["minus"] or cur["plus"]:
                bad("'+++' without a preceding '---'")
            cur["plus"], cur["new"] = True, strip(ln[4:], "b/")
            cur["paths"].add(cur["new"])
        elif m := re.fullmatch(r"(rename|copy) (from|to) (.*)", ln):
            if cur is None:
                bad("rename/copy outside a git section")
            cur["paths"].add(m.group(3))
        elif m := re.fullmatch(r"(new file|deleted file) mode (\d+)", ln):
            if cur is None:
                bad("mode line outside a git section")
            if m.group(2) != "100644":
                raise DisallowedChange(f"file mode {m.group(2)} not allowed (only plain files, mode 100644)")
        elif ln.startswith(("old mode ", "new mode ")):
            if cur is None:
                bad("mode line outside a git section")
            cur["mode_change"] = True  # refused after the path checks, so the message names the path
        elif m := re.fullmatch(r"index [0-9a-f]+\.\.[0-9a-f]+(?: (\d+))?", ln):
            if m.group(1) and m.group(1) != "100644":
                raise DisallowedChange(f"file mode {m.group(1)} not allowed")
        elif re.fullmatch(r"(dis)?similarity index \d+%", ln):
            pass
        elif ln.startswith(("GIT binary patch", "Binary files ")):
            raise DisallowedChange("binary patches are not allowed (override text is plain text)")
        elif m := _HUNK.fullmatch(ln):
            if cur is None or not cur["plus"]:
                bad("hunk without '---'/'+++' headers")
            cur["hunks"] += 1
            old_n, new_n = int(m.group(1) or 1), int(m.group(2) or 1)
            while old_n > 0 or new_n > 0:
                i += 1
                if i >= len(lines):
                    i -= 1
                    bad("hunk shorter than its header says")
                body = lines[i]
                if body.startswith(" ") or body == "":
                    old_n, new_n = old_n - 1, new_n - 1
                elif body.startswith("-"):
                    old_n -= 1
                elif body.startswith("+"):
                    new_n -= 1
                elif not body.startswith("\\"):
                    bad("unexpected line inside a hunk")
                if old_n < 0 or new_n < 0:
                    bad("hunk longer than its header says")
            while i + 1 < len(lines) and lines[i + 1].startswith("\\"):
                i += 1
        else:
            bad("unrecognised line")
        i += 1
    return sections


def check_diff(diff: str, allowed: list[str], *, repo_root: Path, max_bytes: int = MAX_DIFF_BYTES) -> list[ChangedFile]:
    """Parse diff and refuse anything but one hunk in one allowed file. Raises EmptyDiff, OversizeDiff,
    DisallowedChange (naming the path) or NotSingleChange. Path checks run before the single-change check."""
    if not diff.strip():
        raise EmptyDiff("the proposal has no diff")
    if len(diff.encode()) > max_bytes:
        raise OversizeDiff(f"diff is {len(diff.encode())} bytes, limit {max_bytes}")
    if "\0" in diff:
        raise DisallowedChange("NUL byte in the diff (override text must be plain text)")
    sections = _parse(diff)
    paths = set().union(*(s["paths"] for s in sections)) - {None} if sections else set()
    if not paths:
        raise EmptyDiff("the diff names no file")
    for p in sorted(paths):
        safe_path(p, allowed, repo_root)
    for s in sections:
        if s["mode_change"]:
            raise DisallowedChange(f"mode change not allowed on {sorted(s['paths'] - {None})}")
    if len(sections) != 1 or len(paths) != 1 or sections[0]["hunks"] != 1:
        raise NotSingleChange(f"a proposal is one file and one hunk; got {len(sections)} section(s), "
                              f"paths {sorted(paths)}, {sum(s['hunks'] for s in sections)} hunk(s)")
    return [ChangedFile(sections[0]["old"], sections[0]["new"])]


def _flat(d, prefix=()) -> dict:
    if isinstance(d, dict) and d:
        out = {}
        for k, v in d.items():
            out.update(_flat(v, prefix + (k,)))
        return out
    return {prefix: d}


class _UniqueKeyLoader(yaml.SafeLoader):
    """safe_load that refuses duplicate mapping keys (YAML otherwise keeps the last one silently)."""


def _unique_mapping(loader, node, deep=False):
    keys = [loader.construct_object(k, deep=deep) for k, _ in node.value]
    if dup := sorted({str(k) for k in keys if keys.count(k) > 1}):
        raise yaml.constructor.ConstructorError(None, None, f"duplicate key(s) {dup}", node.start_mark)
    return yaml.SafeLoader.construct_mapping(loader, node, deep=deep)


_UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _unique_mapping)


def load_config_text(text: str):
    """yaml.safe_load semantics, but duplicate keys raise yaml.YAMLError."""
    return yaml.load(text, Loader=_UniqueKeyLoader)  # noqa: S506 (a SafeLoader subclass)


def _in_bounds(key: str, v) -> bool:
    kind, lo, hi = CONFIG_BOUNDS[key]
    if isinstance(v, bool) or not isinstance(v, (int, float)) or (kind is int and not isinstance(v, int)):
        return False
    return math.isfinite(v) and lo <= v <= hi


def check_yaml_keys(old: str, new: str, allowed_keys: set[str]) -> None:
    """Raise DisallowedChange unless every changed leaf key of the YAML is in allowed_keys (dotted names) and
    still holds a number, within CONFIG_BOUNDS when the key has bounds. Duplicate keys raise. Keys are compared
    as tuples, so a literal top-level key 'a.b' is not 'a' -> 'b'."""
    try:
        o, n = load_config_text(old), load_config_text(new)
    except yaml.YAMLError as e:
        raise DisallowedChange(f"config does not parse: {e}") from None
    if not isinstance(o, dict) or not isinstance(n, dict):
        raise DisallowedChange("config must be a mapping")
    of, nf, missing = _flat(o), _flat(n), object()
    allowed = {tuple(k.split(".")) for k in allowed_keys}
    # the type check catches equal-but-different values such as 1 -> True
    changed = {k for k in of.keys() | nf.keys() if of.get(k, missing) != nf.get(k, missing)
               or type(of.get(k, missing)) is not type(nf.get(k, missing))}
    if bad := sorted(".".join(map(str, k)) for k in changed if k not in allowed):
        raise DisallowedChange(f"config keys outside the allowlist changed: {bad}")
    for k in changed:
        v, name = nf.get(k), ".".join(k)
        if k not in of or isinstance(v, bool) or not isinstance(v, (int, float)):
            raise DisallowedChange(f"config key {name} must stay a number, got {v!r}")
        if name in CONFIG_BOUNDS and not _in_bounds(name, v):
            kind, lo, hi = CONFIG_BOUNDS[name]
            raise DisallowedChange(f"config key {name} out of bounds: {v!r}, must be a finite {kind.__name__} "
                                   f"in [{lo}, {hi}]")


def _walk(root: Path, skip_top: set[str] = frozenset()):
    """(relative posix path, absolute path, is_dir) for every entry, never following symlinks."""
    for d, dirs, files in os.walk(root, followlinks=False):
        if Path(d) == root:
            dirs[:] = [x for x in dirs if x not in skip_top]
            files = [x for x in files if x not in skip_top]
        for name in dirs + files:
            p = Path(d) / name
            yield p.relative_to(root).as_posix(), p, name in dirs and not p.is_symlink()


def _writable_dirs(root: Path, allowed: list[str]) -> set[Path]:
    # shortcut: a glob pattern keeps only the directory of its static prefix writable; fine for the default list.
    out = set()
    for pat in allowed:
        static = re.split(r"[*?\[]", pat)[0]
        out.add((root / static).parent if static and not static.endswith("/") else root / static)
    return out


def lock_protected(workdir: Path, allowed: list[str] = DEFAULT_ALLOWLIST) -> None:
    """chmod a-w every file outside the allowlist and every directory except the allowlisted files' parents.
    Symlinks are skipped (chmod would follow them). A tripwire, not the enforcement (see module doc)."""
    root = Path(workdir)
    keep = _writable_dirs(root, allowed)
    for rel, p, is_dir in _walk(root):
        if p.is_symlink() or (is_dir and p in keep) or (not is_dir and is_editable(rel, allowed)):
            continue
        p.chmod(p.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    if root not in keep:
        root.chmod(root.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def unlock_copy(workdir: Path) -> None:
    """Undo lock_protected (u+w) on a copy. Task 16 order: verify_unchanged_outside_allowlist on the locked copy
    first, then unlock_copy, then take a fresh build_manifest (modes are part of it, so the locked baseline no
    longer matches), run the dev evaluation, verify against that fresh manifest, and finally cleanup_copy.
    Missing paths are ignored."""
    root = Path(workdir)
    if not root.exists() or root.is_symlink():
        return
    root.chmod(root.stat().st_mode | stat.S_IWUSR)
    for _, p, _ in _walk(root):
        if not p.is_symlink():
            p.chmod(p.stat().st_mode | stat.S_IWUSR)


def cleanup_copy(workdir: Path) -> None:
    """unlock_copy, then delete the copy. A missing copy is fine."""
    unlock_copy(workdir)
    shutil.rmtree(workdir, ignore_errors=True)


def build_manifest(repo_root: Path, allowed: list[str] = DEFAULT_ALLOWLIST) -> dict[str, str]:
    """Mode bits plus sha256 of every file and symlink outside the allowlist (symlinks hashed by target), and
    mode bits of every directory (so new empty directories show). Skips top-level .git and runs/."""
    out = {}
    for rel, p, is_dir in _walk(Path(repo_root), _MANIFEST_SKIP_TOP):
        if not is_dir and is_editable(rel, allowed):
            continue
        mode = f"{stat.S_IMODE(p.lstat().st_mode):o}"
        if is_dir:
            out[rel] = f"dir {mode}"
            continue
        data = ("link:" + os.readlink(p)).encode() if p.is_symlink() else p.read_bytes()
        out[rel] = f"{mode} {hashlib.sha256(data).hexdigest()}"
    return out


def verify_unchanged_outside_allowlist(repo_root: Path, baseline_manifest: dict,
                                       allowed: list[str] = DEFAULT_ALLOWLIST) -> None:
    now = build_manifest(repo_root, allowed)
    if diff := sorted(k for k in baseline_manifest.keys() | now.keys() if baseline_manifest.get(k) != now.get(k)):
        raise ProtectedFileChanged(f"files outside the allowlist changed, appeared or vanished: {diff}")


def _git_apply(diff: str, cwd: Path, *args: str) -> None:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env["GIT_CEILING_DIRECTORIES"] = str(cwd.parent)  # never pick up an enclosing repository
    r = subprocess.run(["git", "apply", *args], input=diff, cwd=cwd, env=env, capture_output=True, text=True,
                       check=False)
    if r.returncode:
        raise ApplyFailed(f"git apply {' '.join(args)} failed: {r.stderr.strip()}")


def apply_diff(diff: str, workdir: Path, allowed: list[str] = DEFAULT_ALLOWLIST, *, dest: Path | None = None,
               max_bytes: int = MAX_DIFF_BYTES) -> list[Path]:
    """Apply diff to a COPY of workdir at dest (default: a new temp dir), never to workdir itself. Returns the
    changed paths inside the copy, which stays LOCKED (see unlock_copy for the Task 16 order). On any failure the
    copy is removed and the exception re-raised."""
    src = Path(workdir).resolve()
    changed = check_diff(diff, allowed, repo_root=src, max_bytes=max_bytes)
    made_tmp = dest is None
    dest = Path(tempfile.mkdtemp(prefix="improver-")) / "repo" if made_tmp else Path(dest)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    try:
        shutil.copytree(src, dest, symlinks=True, ignore=lambda d, names: [
            n for n in names if (Path(d) == src and n in _COPY_SKIP_TOP) or n == "__pycache__" or n.startswith(".env")])
        check_diff(diff, allowed, repo_root=dest, max_bytes=max_bytes)  # the copy too: symlinks, case
        lock_protected(dest, allowed)
        manifest = build_manifest(dest, allowed)
        _git_apply(diff, dest, "--check")
        _git_apply(diff, dest)
        verify_unchanged_outside_allowlist(dest, manifest, allowed)
        out = []
        for c in changed:
            rel = c.new_path or c.old_path
            p = dest / rel
            if p.is_symlink() or (p.exists() and b"\0" in p.read_bytes()):
                raise DisallowedChange(f"{rel} is not a plain text file after apply")
            if rel == C_CONFIG:
                check_yaml_keys((src / rel).read_text(), p.read_text() if p.exists() else "", ALLOWED_CONFIG_KEYS)
            out.append(p)
        return out
    except BaseException:
        cleanup_copy(dest.parent if made_tmp else dest)
        raise
