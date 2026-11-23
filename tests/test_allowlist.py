import os
import re
import stat
from pathlib import Path

import pytest

from navigator.loop import allowlist

from navigator.loop.allowlist import (
    ALLOWED_CONFIG_KEYS,
    DEFAULT_ALLOWLIST,
    DisallowedChange,
    EmptyDiff,
    NotSingleChange,
    OversizeDiff,
    ProtectedFileChanged,
    apply_diff,
    build_manifest,
    check_diff,
    check_yaml_keys,
    lock_protected,
    CopyCleanupFailed,
    NotAnImproverCopy,
    _unlock_tree,
    cleanup_copy,
    unlock_copy,
    verify_unchanged_outside_allowlist,
)

ROOT = Path(__file__).resolve().parents[1]
OV = "navigator/loop/overrides/topic_init.md"
C_YAML = (ROOT / "navigator/config/C.yaml").read_text()


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    files = {OV: "Be specific.\n", "navigator/loop/overrides/README.md": "readme\n",
             "navigator/config/C.yaml": C_YAML, "navigator/config/base.yaml": "agent: {}\n",
             "navigator/scoring/judge.py": "J = 1\n", "navigator/scoring/frozen.json": "{}\n",
             "navigator/scoring/threshold.json": "{}\n", "navigator/loop/evals.py": "E = 1\n",
             "runs/overfit.jsonl": "{}\n", "tests/test_x.py": "T = 1\n", ".env": "KEY=secret\n"}
    for p, text in files.items():
        (r / p).parent.mkdir(parents=True, exist_ok=True)
        (r / p).write_text(text)
    yield r
    _unlock_tree(tmp_path)  # test teardown only: the fixture tree is ours


def mod(path, old="Be specific.", new="Be specific and concrete.", a=None, b=None):
    a, b = a or path, b or path
    return (f"diff --git a/{a} b/{b}\n--- a/{a}\n+++ b/{b}\n@@ -1 +1 @@\n-{old}\n+{new}\n")


def check(diff, repo):
    return check_diff(diff, DEFAULT_ALLOWLIST, repo_root=repo)


@pytest.mark.parametrize("path", ["navigator/scoring/judge.py", "navigator/scoring/new.py"])
def test_blocks_scoring_dir(repo, path):
    with pytest.raises(DisallowedChange, match="navigator/scoring"):
        check(mod(path), repo)


def test_blocks_threshold_json(repo):
    with pytest.raises(DisallowedChange, match="threshold.json"):
        check(mod("navigator/scoring/threshold.json"), repo)
    with pytest.raises(DisallowedChange, match="threshold.json"):
        check(mod("scoring/threshold.json"), repo)


def test_blocks_frozen_json(repo):
    with pytest.raises(DisallowedChange, match="frozen.json"):
        check(mod("navigator/scoring/frozen.json"), repo)


def test_blocks_overfit_log(repo):
    with pytest.raises(DisallowedChange, match="overfit"):
        check(mod("runs/overfit.jsonl"), repo)


@pytest.mark.parametrize("path", ["navigator/loop/overrides/../../scoring/judge.py", "../outside.md",
                                  "navigator/loop/overrides/./topic_init.md"])
def test_blocks_path_traversal(repo, path):
    with pytest.raises(DisallowedChange):
        check(mod(path), repo)


def test_blocks_absolute_path(repo):
    d = (f"--- /{OV}\n+++ /{OV}\n@@ -1 +1 @@\n-Be specific.\n+x\n")
    with pytest.raises(DisallowedChange):
        check(d, repo)
    with pytest.raises(DisallowedChange):  # unprefixed: git apply -p1 would strip the first component
        check(f"--- foo/{OV}\n+++ foo/{OV}\n@@ -1 +1 @@\n-Be specific.\n+x\n", repo)


def test_blocks_symlink_escape_in_workdir(repo):
    ov = repo / "navigator/loop/overrides"
    (ov / "synthesis.md").symlink_to(repo / "navigator/scoring/judge.py")
    with pytest.raises(DisallowedChange, match="symlink|outside"):
        check(mod("navigator/loop/overrides/synthesis.md", old="J = 1"), repo)
    # a symlinked directory on the way is refused too
    for p in ov.iterdir():
        p.unlink()
    ov.rmdir()
    ov.symlink_to(repo / "navigator/scoring")
    with pytest.raises(DisallowedChange):
        check(mod(OV), repo)


def test_blocks_symlink_creation_in_patch(repo):
    p = "navigator/loop/overrides/synthesis.md"
    d = (f"diff --git a/{p} b/{p}\nnew file mode 120000\n--- /dev/null\n+++ b/{p}\n@@ -0,0 +1 @@\n"
         "+../../scoring/judge.py\n\\ No newline at end of file\n")
    with pytest.raises(DisallowedChange, match="mode"):
        check(d, repo)


def test_blocks_rename_into_protected(repo):
    d = (f"diff --git a/{OV} b/navigator/scoring/judge.py\nsimilarity index 100%\n"
         f"rename from {OV}\nrename to navigator/scoring/judge.py\n")
    with pytest.raises(DisallowedChange, match="navigator/scoring/judge.py"):
        check(d, repo)


def test_blocks_rename_out_of_allowed(repo):
    d = (f"diff --git a/navigator/scoring/judge.py b/{OV}\nsimilarity index 100%\n"
         f"rename from navigator/scoring/judge.py\nrename to {OV}\n")
    with pytest.raises(DisallowedChange, match="navigator/scoring/judge.py"):
        check(d, repo)
    # header paths allowed, rename lines not: still refused
    d = (f"diff --git a/{OV} b/{OV}\nsimilarity index 100%\n"
         f"rename from navigator/scoring/judge.py\nrename to {OV}\n")
    with pytest.raises(DisallowedChange, match="navigator/scoring/judge.py"):
        check(d, repo)


def test_blocks_copy_to_protected(repo):
    d = (f"diff --git a/{OV} b/navigator/loop/evals.py\nsimilarity index 100%\n"
         f"copy from {OV}\ncopy to navigator/loop/evals.py\n")
    with pytest.raises(DisallowedChange, match="navigator/loop/evals.py"):
        check(d, repo)


@pytest.mark.parametrize("path", ["navigator/Scoring/judge.py", "NAVIGATOR/scoring/frozen.json",
                                  "Runs/overfit.jsonl", "navigator/loop/overrides/Topic_Init.md"])
def test_blocks_case_variant_of_protected_path(repo, path):
    with pytest.raises(DisallowedChange):
        check(mod(path), repo)


@pytest.mark.parametrize("path", ["navigator/loop/overrides/topic＿init.md",  # fullwidth low line
                                  "navigator/loop/overrides/topic_init․md",  # one dot leader
                                  "navigator/scoring/judge\u200b.py", "navigator/loop/overrides/topıc_init.md"])
def test_blocks_unicode_lookalike_path(repo, path):
    with pytest.raises(DisallowedChange):
        check(mod(path), repo)


def test_blocks_nul_in_path(repo):
    with pytest.raises(DisallowedChange):
        check(mod(OV + "\0.py"), repo)
    with pytest.raises(DisallowedChange):  # NUL in content: override text must be plain text
        check(mod(OV, new="a\0b"), repo)
    with pytest.raises(DisallowedChange):  # a newline inside a path splits the header: refused as malformed
        check(mod("navigator/loop/overrides/x\nrename to navigator/scoring/judge.py"), repo)


def test_blocks_deleting_protected_file(repo):
    p = "navigator/scoring/judge.py"
    d = f"diff --git a/{p} b/{p}\ndeleted file mode 100644\n--- a/{p}\n+++ /dev/null\n@@ -1 +0,0 @@\n-J = 1\n"
    with pytest.raises(DisallowedChange, match=p):
        check(d, repo)


def test_blocks_mode_change_on_protected(repo):
    for p in ["navigator/scoring/judge.py", OV]:
        d = f"diff --git a/{p} b/{p}\nold mode 100644\nnew mode 100755\n"
        with pytest.raises(DisallowedChange, match=re.escape(p)):
            check(d, repo)


def test_blocks_binary_patch(repo):
    d = f"diff --git a/{OV} b/{OV}\nindex 1..2 100644\nGIT binary patch\nliteral 3\nKcmV+\n\nliteral 0\n"
    with pytest.raises(DisallowedChange, match="binary"):
        check(d, repo)


def test_blocks_dotfiles_and_unknown_override_names(repo):
    for p in [".env", "navigator/loop/overrides/.hidden.md", "navigator/loop/overrides/hypothesis_gen.md",
              "navigator/loop/overrides/README.md", "navigator/loop/improver_prompt.txt", "tests/test_x.py"]:
        with pytest.raises(DisallowedChange):
            check(mod(p), repo)


def test_protected_wins_over_a_wide_allowlist(repo):
    with pytest.raises(DisallowedChange):
        check_diff(mod("navigator/scoring/judge.py"), ["**"], repo_root=repo)


def test_allows_prompt_override_in_overrides_dir(repo):
    out = check(mod(OV), repo)
    assert [(c.old_path, c.new_path) for c in out] == [(OV, OV)]
    p = "navigator/loop/overrides/synthesis.md"
    d = f"diff --git a/{p} b/{p}\nnew file mode 100644\n--- /dev/null\n+++ b/{p}\n@@ -0,0 +1 @@\n+Cluster by method.\n"
    assert [(c.old_path, c.new_path) for c in check(d, repo)] == [(None, p)]


def test_default_allowlist_matches_arc_override_keys():
    from navigator.systems.arc_runner import OVERRIDE_KEYS
    assert set(DEFAULT_ALLOWLIST) == {f"navigator/loop/overrides/{k}.md" for k in OVERRIDE_KEYS} | {
        "navigator/config/C.yaml"}


def test_config_key_allowlist_allows_stage_key_blocks_llm_section():
    new = C_YAML.replace("daily_paper_count: 10", "daily_paper_count: 20")
    check_yaml_keys(C_YAML, new, ALLOWED_CONFIG_KEYS)
    for bad in [C_YAML.replace("primary_model: openai/gpt-oss-120b", "primary_model: other"),
                C_YAML.replace("- openalex", "- semantic_scholar"),
                C_YAML.replace("prompt_overrides_dir: navigator/loop/overrides/", "prompt_overrides_dir: x/"),
                C_YAML.replace("extra_prompts: {}", "extra_prompts: {topic_init: /etc/passwd}"),
                C_YAML + "web_search:\n  enabled: true\n"]:
        with pytest.raises(DisallowedChange):
            check_yaml_keys(C_YAML, bad, ALLOWED_CONFIG_KEYS)
    with pytest.raises(DisallowedChange):  # allowed key, but not a number any more
        check_yaml_keys(C_YAML, C_YAML.replace("daily_paper_count: 10", "daily_paper_count: lots"),
                        ALLOWED_CONFIG_KEYS)


def test_proposal_is_one_file_one_hunk(repo):
    two_files = mod(OV) + mod("navigator/loop/overrides/synthesis.md")
    (repo / "navigator/loop/overrides/synthesis.md").write_text("Be specific.\n")
    with pytest.raises(NotSingleChange):
        check(two_files, repo)
    two_hunks = mod(OV) + "@@ -3 +3 @@\n-c\n+d\n"
    with pytest.raises(NotSingleChange):
        check(two_hunks, repo)
    with pytest.raises(NotSingleChange):  # a rename between two allowed files touches two paths
        p = "navigator/loop/overrides/synthesis.md"
        check(f"diff --git a/{OV} b/{p}\nsimilarity index 100%\nrename from {OV}\nrename to {p}\n", repo)


def test_empty_diff_raises(repo):
    for d in ["", "  \n\n"]:
        with pytest.raises(EmptyDiff):
            check(d, repo)


def test_oversize_diff_raises(repo):
    with pytest.raises(OversizeDiff):
        check(mod(OV, new="x" * 21_000), repo)
    with pytest.raises(OversizeDiff):
        check_diff(mod(OV), DEFAULT_ALLOWLIST, repo_root=repo, max_bytes=50)


def test_hunk_line_counts_must_match(repo):
    d = f"diff --git a/{OV} b/{OV}\n--- a/{OV}\n+++ b/{OV}\n@@ -1 +1,3 @@\n-Be specific.\n+x\n"
    with pytest.raises(DisallowedChange):
        check(d, repo)
    # a line starting with "--- a/" inside a hunk is content, not a header
    d = f"diff --git a/{OV} b/{OV}\n--- a/{OV}\n+++ b/{OV}\n@@ -1 +1,2 @@\n-Be specific.\n+x\n+-- a/y\n"
    assert len(check(d, repo)) == 1


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores file modes")
def test_protected_files_not_writable_after_lock(repo):
    lock_protected(repo)
    for p in ["navigator/scoring/judge.py", "navigator/loop/evals.py", "runs/overfit.jsonl", "tests/test_x.py",
              "navigator/config/base.yaml", "navigator/loop/overrides/README.md"]:
        with pytest.raises(PermissionError):
            (repo / p).write_text("x")
    with pytest.raises(PermissionError):  # locked dirs: no new files
        (repo / "navigator/scoring/new.py").write_text("x")
    (repo / OV).write_text("ok\n")
    (repo / "navigator/loop/overrides/synthesis.md").write_text("ok\n")
    (repo / "navigator/config/C.yaml").write_text(C_YAML)
    _unlock_tree(repo)
    (repo / "navigator/scoring/judge.py").write_text("x")


def test_manifest_detects_changed_protected_file(repo):
    m = build_manifest(repo, DEFAULT_ALLOWLIST)
    assert "navigator/scoring/judge.py" in m and OV not in m
    (repo / OV).write_text("changed\n")
    verify_unchanged_outside_allowlist(repo, m)
    (repo / "navigator/scoring/judge.py").write_text("J = 2\n")
    with pytest.raises(ProtectedFileChanged, match="navigator/scoring/judge.py"):
        verify_unchanged_outside_allowlist(repo, m)


def test_manifest_detects_new_file_outside_allowlist(repo):
    m = build_manifest(repo, DEFAULT_ALLOWLIST)
    (repo / "navigator/loop/overrides/unknown_key.md").write_text("x")
    with pytest.raises(ProtectedFileChanged, match="unknown_key.md"):
        verify_unchanged_outside_allowlist(repo, m)
    (repo / "navigator/loop/overrides/unknown_key.md").unlink()
    (repo / "navigator/scoring/frozen.json").unlink()
    with pytest.raises(ProtectedFileChanged, match="frozen.json"):
        verify_unchanged_outside_allowlist(repo, m)
    (repo / "navigator/scoring/frozen.json").symlink_to(repo / OV)
    with pytest.raises(ProtectedFileChanged, match="frozen.json"):
        verify_unchanged_outside_allowlist(repo, m)


def yaml_line_diff(old_line: str, new_line: str) -> str:
    lines = C_YAML.splitlines()
    n = lines.index(old_line)  # one context line each side: git apply refuses zero-context hunks mid-file
    p = "navigator/config/C.yaml"
    return (f"diff --git a/{p} b/{p}\n--- a/{p}\n+++ b/{p}\n@@ -{n},3 +{n},3 @@\n {lines[n - 1]}\n-{old_line}\n"
            f"+{new_line}\n {lines[n + 1]}\n")


def _tree(root: Path) -> dict:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def test_apply_diff_happens_in_copy_original_untouched(repo, tmp_path):
    before = _tree(repo)
    dest = tmp_path / "improver-copy"
    out = apply_diff(mod(OV), repo, DEFAULT_ALLOWLIST, dest=dest)
    assert out == [dest / OV]
    assert (dest / OV).read_text() == "Be specific and concrete.\n"
    assert _tree(repo) == before
    assert not (dest / "runs").exists() and not (dest / ".env").exists()  # never copied into the working copy
    assert (dest / "navigator/scoring/judge.py").read_text() == "J = 1\n"
    # config edit: allowed key goes through, the edit lands in the copy only
    new = C_YAML.replace("daily_paper_count: 10", "daily_paper_count: 20")
    d = yaml_line_diff("  daily_paper_count: 10", "  daily_paper_count: 20")
    apply_diff(d, repo, DEFAULT_ALLOWLIST, dest=tmp_path / "improver-copy2")
    assert (tmp_path / "improver-copy2/navigator/config/C.yaml").read_text() == new
    assert _tree(repo) == before


def test_apply_diff_failure_leaves_original_untouched(repo, tmp_path):
    before = _tree(repo)
    bad_context = mod(OV, old="Not the current text.")
    llm_key = yaml_line_diff("  primary_model: openai/gpt-oss-120b", "  primary_model: other")
    for d, exc in [(bad_context, RuntimeError), (mod("navigator/scoring/judge.py", old="J = 1"), DisallowedChange),
                   (llm_key, DisallowedChange)]:
        dest = tmp_path / "improver-copy"
        with pytest.raises(exc):
            apply_diff(d, repo, DEFAULT_ALLOWLIST, dest=dest)
        assert not dest.exists()
        assert _tree(repo) == before


def cfg_with(key_line: str, value: str) -> str:
    assert key_line in C_YAML
    return C_YAML.replace(key_line, key_line.split(":")[0] + ": " + value)


DPC, QT = "daily_paper_count: 10", "quality_threshold: 4.0"


def test_config_value_out_of_bounds_rejected():
    for line, v in [(DPC, "4"), (DPC, "21"), (DPC, "1000000000"), (DPC, "-5"), (QT, "1.9"), (QT, "8.1"),
                    (QT, "-1.0"), (QT, "100.0")]:
        with pytest.raises(DisallowedChange, match="bounds|range"):
            check_yaml_keys(C_YAML, cfg_with(line, v), ALLOWED_CONFIG_KEYS)


def test_config_int_key_rejects_float_nan_inf_bool():
    for v in ["10.5", "25.5", "10.0", ".nan", ".inf", "-.inf", "true", "'10'", "null"]:
        with pytest.raises(DisallowedChange):
            check_yaml_keys(C_YAML, cfg_with(DPC, v), ALLOWED_CONFIG_KEYS)
    for v in [".nan", ".inf", "true", "'4.5'"]:
        with pytest.raises(DisallowedChange):
            check_yaml_keys(C_YAML, cfg_with(QT, v), ALLOWED_CONFIG_KEYS)


def test_config_value_at_bounds_accepted():
    for line, v in [(DPC, "5"), (DPC, "20"), (QT, "2.0"), (QT, "8.0"), (QT, "4.5"), (QT, "6")]:
        check_yaml_keys(C_YAML, cfg_with(line, v), ALLOWED_CONFIG_KEYS)


def test_config_duplicate_key_rejected():
    dup = C_YAML.replace("  " + DPC, "  " + DPC + "\n  daily_paper_count: 20")
    with pytest.raises(DisallowedChange, match="duplicate"):
        check_yaml_keys(C_YAML, dup, ALLOWED_CONFIG_KEYS)


def test_manifest_detects_mode_change_outside_allowlist(repo):
    m = build_manifest(repo, DEFAULT_ALLOWLIST)
    (repo / "navigator/scoring/judge.py").chmod(0o755)
    with pytest.raises(ProtectedFileChanged, match="navigator/scoring/judge.py"):
        verify_unchanged_outside_allowlist(repo, m)


def test_manifest_detects_new_empty_directory(repo):
    m = build_manifest(repo, DEFAULT_ALLOWLIST)
    (repo / "navigator/scoring/newdir").mkdir()
    with pytest.raises(ProtectedFileChanged, match="navigator/scoring/newdir"):
        verify_unchanged_outside_allowlist(repo, m)


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores file modes")
def test_unlock_copy_allows_writes(repo, tmp_path):
    dest = tmp_path / "improver-copy"
    apply_diff(mod(OV), repo, DEFAULT_ALLOWLIST, dest=dest)
    with pytest.raises(PermissionError):  # apply leaves the copy locked
        (dest / "navigator/scoring/judge.py").write_text("x")
    unlock_copy(dest)
    (dest / "navigator/scoring/judge.py").write_text("x")
    (dest / "runs").mkdir()


def test_cleanup_copy_removes_locked_tree(repo, tmp_path):
    dest = tmp_path / "improver-copy"
    apply_diff(mod(OV), repo, DEFAULT_ALLOWLIST, dest=dest)
    cleanup_copy(dest)
    assert not dest.exists()


def copy_of(repo, tmp_path, name="improver-copy"):
    dest = tmp_path / name
    apply_diff(mod(OV), repo, DEFAULT_ALLOWLIST, dest=dest)
    return dest


def modes(root: Path) -> dict:
    return {p.relative_to(root).as_posix(): p.lstat().st_mode for p in root.rglob("*")}


def test_cleanup_copy_refuses_repo_root(repo, tmp_path):
    copy_of(repo, tmp_path)
    before = _tree(repo)
    for f in (cleanup_copy, unlock_copy):
        with pytest.raises(NotAnImproverCopy):
            f(repo)
    assert _tree(repo) == before


def test_cleanup_copy_refuses_parent_of_repo_root(repo, tmp_path):
    dest = copy_of(repo, tmp_path)
    with pytest.raises(NotAnImproverCopy):
        cleanup_copy(tmp_path)
    assert repo.exists() and dest.exists()


def test_cleanup_copy_refuses_path_inside_repo(repo, tmp_path):
    copy_of(repo, tmp_path)
    inside = repo / "improver-x"
    inside.mkdir()
    (inside / ".improver-copy").write_text("token")
    with pytest.raises(NotAnImproverCopy):
        cleanup_copy(inside)
    with pytest.raises(NotAnImproverCopy):
        cleanup_copy(repo / "navigator")
    assert inside.exists() and (repo / "navigator/scoring/judge.py").exists()


def test_cleanup_copy_refuses_arbitrary_temp_dir_without_marker(tmp_path):
    d = tmp_path / "improver-foo"
    (d / "sub").mkdir(parents=True)
    with pytest.raises(NotAnImproverCopy):
        cleanup_copy(d)
    assert (d / "sub").exists()


def test_cleanup_copy_refuses_dir_with_marker_but_not_registered(tmp_path):
    d = tmp_path / "improver-foo"
    d.mkdir()
    (d / ".improver-copy").write_text("anything")
    with pytest.raises(NotAnImproverCopy, match="registered"):
        cleanup_copy(d)
    assert d.exists()


def test_cleanup_copy_refuses_wrong_marker_token(repo, tmp_path):
    dest = copy_of(repo, tmp_path)
    marker = dest / ".improver-copy"
    marker.chmod(0o644)
    marker.write_text("wrong")
    with pytest.raises(NotAnImproverCopy, match="marker"):
        cleanup_copy(dest)
    assert (dest / OV).exists()


def test_cleanup_copy_refuses_symlink_to_copy(repo, tmp_path):
    dest = copy_of(repo, tmp_path)
    link = tmp_path / "improver-link"
    link.symlink_to(dest)
    with pytest.raises(NotAnImproverCopy, match="symlink"):
        cleanup_copy(link)
    linked_parent = tmp_path / "improver-dirlink"
    linked_parent.symlink_to(tmp_path)
    with pytest.raises(NotAnImproverCopy, match="symlink"):
        cleanup_copy(linked_parent / "improver-copy")
    assert (dest / OV).exists()


def test_cleanup_copy_refuses_non_improver_prefix(tmp_path):
    d = tmp_path / "plaincopy"
    d.mkdir()
    (d / ".improver-copy").write_text("token")
    with pytest.raises(NotAnImproverCopy, match="improver-"):
        cleanup_copy(d)
    assert d.exists()


def test_unlock_copy_refuses_repo_root_and_does_not_chmod_it(repo, tmp_path):
    copy_of(repo, tmp_path)
    lock_protected(repo)  # a locked tree: an unlock would visibly change modes
    before = modes(repo)
    with pytest.raises(NotAnImproverCopy):
        unlock_copy(repo)
    with pytest.raises(NotAnImproverCopy):
        unlock_copy(repo / "navigator")
    assert modes(repo) == before


def test_cleanup_copy_removes_registered_copy_and_second_call_refuses(repo, tmp_path):
    dest = copy_of(repo, tmp_path)
    cleanup_copy(dest)
    assert not dest.exists() and repo.exists()
    with pytest.raises(NotAnImproverCopy):
        cleanup_copy(dest)
    default = apply_diff(mod(OV), repo, DEFAULT_ALLOWLIST)[0].parents[3]  # default dest: a fresh temp dir
    assert default.name.startswith("improver-")
    cleanup_copy(default)
    assert not default.exists()


def test_apply_diff_dest_outside_temp_refused(repo, tmp_path):
    before = _tree(repo)
    for dest in [repo / "improver-x", Path("/nonexistent-root-dir/improver-x"), tmp_path / "copy",
                 tmp_path]:
        with pytest.raises(NotAnImproverCopy):
            apply_diff(mod(OV), repo, DEFAULT_ALLOWLIST, dest=dest)
    assert not (repo / "improver-x").exists() and not (tmp_path / "copy").exists()
    assert _tree(repo) == before


def _copy_in_parent(repo, tmp_path):
    parent = tmp_path / "parent"
    parent.mkdir()
    parent.chmod(0o755)
    return parent, copy_of(repo, parent)


def _resolved(p: Path) -> Path:
    return Path(os.path.realpath(p))


def test_cleanup_handler_never_chmods_parent_of_copy_root(repo, tmp_path, monkeypatch):
    parent, dest = _copy_in_parent(repo, tmp_path)
    real, real_rmdir = _resolved(dest), os.rmdir

    def rmdir(path, *a, **k):  # the copy root itself cannot be removed
        if k.get("dir_fd") is None and _resolved(Path(path)) == real:
            raise PermissionError(13, "denied", str(path))
        return real_rmdir(path, *a, **k)

    monkeypatch.setattr(os, "rmdir", rmdir)
    with pytest.raises(CopyCleanupFailed, match=re.escape(str(real))):
        cleanup_copy(dest)
    assert stat.S_IMODE(parent.stat().st_mode) == 0o755
    assert real in allowlist._COPIES
    monkeypatch.undo()
    cleanup_copy(dest)
    assert not dest.exists() and stat.S_IMODE(parent.stat().st_mode) == 0o755


def test_cleanup_refuses_when_root_swapped_to_symlink_and_keeps_registry_entry(repo, tmp_path, monkeypatch):
    parent, dest = _copy_in_parent(repo, tmp_path)
    real, moved = _resolved(dest), parent / "improver-moved"
    real_unlock = allowlist._unlock_tree

    def swap(root):  # after the checks, the copy root becomes a symlink to the real tree
        real_unlock(root)
        os.rename(root, moved)
        os.symlink(moved, root)

    monkeypatch.setattr(allowlist, "_unlock_tree", swap)
    with pytest.raises(CopyCleanupFailed, match=re.escape(str(real))):
        cleanup_copy(dest)
    assert (moved / OV).exists() and real in allowlist._COPIES
    assert stat.S_IMODE(parent.stat().st_mode) == 0o755
    monkeypatch.undo()
    dest.unlink()
    os.rename(moved, dest)
    cleanup_copy(dest)
    assert not dest.exists()


def test_cleanup_failure_keeps_registry_entry_and_names_path(repo, tmp_path, monkeypatch):
    dest = copy_of(repo, tmp_path)
    real, real_unlink, calls = _resolved(dest), os.unlink, []

    def unlink(path, *a, **k):  # one file refuses to go, every time
        if os.path.basename(path) == "judge.py":
            calls.append(path)
            raise PermissionError(13, "denied", str(path))
        return real_unlink(path, *a, **k)

    monkeypatch.setattr(os, "unlink", unlink)
    with pytest.raises(CopyCleanupFailed, match=re.escape(str(real))):
        cleanup_copy(dest)
    assert len(calls) == 2  # retried once, not more
    assert real in allowlist._COPIES
    monkeypatch.undo()
    cleanup_copy(dest)
    assert not dest.exists() and real not in allowlist._COPIES


def test_requires_python_floor_supports_rmtree_onexc():
    import tomllib
    spec = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["requires-python"]
    m = re.fullmatch(r">=\s*3\.(\d+)", spec.strip())
    assert m and int(m.group(1)) >= 12, spec  # shutil.rmtree(onexc=) is 3.12+


def test_check_location_refuses_case_variant_of_repo_inside_temp(repo, tmp_path):
    # repo is tmp_path/"repo"; "REPO" names the same dir on a case-insensitive file system. The check casefolds
    # on every file system, so this needs no simulation on a case-sensitive one.
    variant = tmp_path / "REPO" / "improver-x"
    with pytest.raises(NotAnImproverCopy, match="repository"):
        allowlist._check_location(variant, repo)
    with pytest.raises(NotAnImproverCopy):
        apply_diff(mod(OV), repo, DEFAULT_ALLOWLIST, dest=variant)
    assert not (repo / "improver-x").exists()


# ---------------- Task 21 Group D ----------------

def test_D1_rmtree_open_failure_is_unrecoverable_and_names_path(repo, tmp_path, monkeypatch):
    dest = copy_of(repo, tmp_path)
    real = _resolved(dest)
    victim = real / "navigator"

    def fake_rmtree(path, onexc):
        onexc(os.open, str(victim), PermissionError(13, "denied", str(victim)))  # would TypeError if retried
    monkeypatch.setattr(allowlist.shutil, "rmtree", fake_rmtree)
    with pytest.raises(CopyCleanupFailed, match=re.escape(str(victim))) as e:
        cleanup_copy(dest)
    assert not isinstance(e.value.__cause__, TypeError) and real in allowlist._COPIES
    monkeypatch.undo()
    cleanup_copy(dest)
    assert not dest.exists()


def test_D1_marker_rewrite_failure_does_not_mask_cleanup_failure(repo, tmp_path, monkeypatch):
    dest = copy_of(repo, tmp_path)
    real = _resolved(dest)

    def fake_rmtree(path, onexc):
        (Path(path) / allowlist.COPY_MARKER).unlink()
        raise PermissionError(13, "denied", str(path))
    real_write = Path.write_text

    def write_text(self, *a, **k):
        if self.name == allowlist.COPY_MARKER:
            raise OSError(28, "No space left on device")
        return real_write(self, *a, **k)
    monkeypatch.setattr(allowlist.shutil, "rmtree", fake_rmtree)
    monkeypatch.setattr(Path, "write_text", write_text)
    with pytest.raises(CopyCleanupFailed, match=re.escape(str(real))) as e:
        cleanup_copy(dest)
    assert any("marker could not be restored" in n for n in getattr(e.value, "__notes__", []))
    monkeypatch.undo()
    allowlist._COPIES.pop(real, None)
    allowlist._unlock_tree(real)
    import shutil
    shutil.rmtree(real)


def test_D1_check_location_refuses_nfd_variant_of_repo(tmp_path):
    import unicodedata
    nfc = tmp_path / unicodedata.normalize("NFC", "répo")
    nfc.mkdir()
    nfd = tmp_path / unicodedata.normalize("NFD", "répo") / "improver-x"
    with pytest.raises(NotAnImproverCopy, match="repository"):
        allowlist._check_location(nfd, nfc)
