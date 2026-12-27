#!/usr/bin/env python3
"""Check and publish a release of a commit of main: an annotated tag vX.Y.Z and a GitHub release.

.github/workflows/release.yml runs it from a checkout of main. It reads the commit to release through git and runs
none of that commit's code, so a commit older than this script can be released.

    release.py check     refuse a request that cannot be released, before the gates run; writes nothing
    release.py publish   the same checks, then create what is missing: the annotated tag, then the release

Environment: RELEASE_VERSION (X.Y.Z), RELEASE_SHA (40 hex digits), GITHUB_REPOSITORY, GITHUB_REF and a token for gh.
No command moves a tag or edits a release that exists, so a run that stopped halfway can be run again.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

CHECK_VERSIONS = Path(__file__).resolve().parent / "check_versions.py"
MAIN = "refs/remotes/origin/main"
TREE_FILES = ("pyproject.toml", "src/main.mojo", "uv.lock", "CHANGELOG.md")
BY_HAND = "Release it by hand instead (docs/development.md, Releasing)."


class Refused(Exception):
    """Why nothing (more) is released. Status 2 is a bad input, 1 everything else."""

    def __init__(self, message: str, status: int = 1) -> None:
        super().__init__(" ".join(message.split()))
        self.status = status


def run(command: list[str], root: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, cwd=root, capture_output=True, text=True, encoding="utf-8", check=False)


def git(root: Path, *args: str) -> str:
    result = run(["git", *args], root)
    if result.returncode != 0:
        raise Refused(f"git {' '.join(args)} failed: {result.stderr}")
    return result.stdout


def gh(root: Path, *args: str) -> str:
    result = run(["gh", *args], root)
    if result.returncode != 0:
        raise Refused(f"gh {' '.join(args[:4])} failed: {result.stderr}")
    return result.stdout


def get(root: Path, path: str) -> dict | None:
    """One API object, or None for HTTP 404. Any other failure stops the run: it does not mean "absent"."""
    result = run(["gh", "api", path], root)
    if result.returncode == 0:
        return json.loads(result.stdout)
    if "(HTTP 404)" in result.stderr:
        return None
    raise Refused(f"gh api {path} failed: {result.stderr}")


def post(root: Path, path: str, **fields: str) -> dict:
    pairs = [word for key, value in fields.items() for word in ("-f", f"{key}={value}")]
    return json.loads(gh(root, "api", "--method", "POST", path, *pairs))


def tagged_commit(root: Path, repo: str, tag: str) -> str | None:
    """The commit of the annotated tag, or None when there is no such tag."""
    ref = get(root, f"repos/{repo}/git/ref/tags/{tag}")
    if ref is None:
        return None
    kind, sha = ref["object"]["type"], ref["object"]["sha"]
    if kind != "tag":
        raise Refused(f"tag {tag} exists and is not annotated (it points at {sha}); a release made in the web UI "
                      "leaves such a tag. Nothing was changed.")
    target = get(root, f"repos/{repo}/git/tags/{sha}")
    if target is None or target["object"]["type"] != "commit":
        raise Refused(f"tag {tag} exists and what it points to is not a commit. Nothing was changed.")
    return target["object"]["sha"]


def releases_named(root: Path, repo: str, tag: str) -> list[bool]:
    """The draft flag of each release that names the tag. A draft is listed only to a token that can write."""
    output = gh(root, "api", "--paginate", f"repos/{repo}/releases?per_page=100",
                "--jq", ".[] | [.tag_name, .draft] | @json")
    return [draft for name, draft in map(json.loads, output.splitlines()) if name == tag]


def section(changelog: str, name: str) -> str:
    """The lines under `## [name]`, selected as the awk command in docs/development.md does, without blank ends."""
    lines: list[str] = []
    inside = False
    for line in changelog.splitlines():
        if line.startswith("## ["):
            inside = line.startswith(f"## [{name}]")
        elif inside:
            lines.append(line)
    text = "\n".join(lines)
    return text.strip("\n") + "\n" if text.strip() else ""


def release_notes(root: Path, sha: str, version: str) -> str:
    """Check the version numbers and the CHANGELOG as they are at `sha`, and return the notes."""
    with tempfile.TemporaryDirectory() as directory:
        tree = Path(directory)
        for name in TREE_FILES:
            (tree / name).parent.mkdir(parents=True, exist_ok=True)
            (tree / name).write_text(git(root, "show", f"{sha}:{name}"), encoding="utf-8")
        result = run([sys.executable, str(CHECK_VERSIONS), "--root", str(tree), "--tag", f"v{version}"], root)
        if result.returncode != 0:
            raise Refused(f"at {sha}: {result.stdout} {result.stderr}")
        changelog = (tree / "CHANGELOG.md").read_text(encoding="utf-8")
    if section(changelog, "Unreleased"):
        raise Refused(f"CHANGELOG.md at {sha} still lists changes under [Unreleased]: that commit holds them and "
                      f"the {version} notes would not. Release an earlier commit, or move them into {version} first.")
    notes = section(changelog, version)
    if not notes:
        raise Refused(f"CHANGELOG.md section for {version} is empty at {sha}")
    return notes


def workflows(root: Path, revision: str) -> dict[str, str]:
    listing = git(root, "ls-tree", "-r", revision, "--", ".github/workflows")
    return {path: meta.split()[2] for meta, path in (line.split("\t", 1) for line in listing.splitlines())}


def check_workflows(root: Path, sha: str) -> None:
    """GitHub refuses a workflow's own token a ref on a commit that adds or changes a workflow file relative to
    the default branch, and only after the gates have run. Say so before them."""
    main = workflows(root, MAIN)
    differ = sorted(path for path, blob in workflows(root, sha).items() if main.get(path) != blob)
    if differ:
        raise Refused(f"this workflow's token cannot tag {sha}: its workflow files differ from main's "
                      f"({', '.join(differ)}). {BY_HAND}")


def inspect(root: Path, env: dict[str, str]) -> tuple[str, str, str, bool, bool]:
    """Every check. Returns (version, sha, notes, whether to create the tag, whether to create the release)."""
    if env.get("GITHUB_REF") != "refs/heads/main":
        raise Refused(f"start the workflow from main, not from {env.get('GITHUB_REF')!r}", 2)
    version, sha, repo = env.get("RELEASE_VERSION", ""), env.get("RELEASE_SHA", ""), env["GITHUB_REPOSITORY"]
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version):
        raise Refused(f"version must be three numbers such as 0.5.0, without a v; got {version!r}", 2)
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise Refused(f"sha must be the full commit SHA, 40 lowercase hex digits; got {sha!r}", 2)
    kind = run(["git", "cat-file", "-t", sha], root)
    if kind.returncode != 0 or kind.stdout.strip() != "commit":
        raise Refused(f"{sha} is not a commit of this repository")
    # First parents only: a commit that arrived inside a merge was never the state of main.
    if sha not in git(root, "rev-list", "--first-parent", MAIN).split():
        raise Refused(f"{sha} is not on main")
    notes = release_notes(root, sha, version)

    tag = f"v{version}"
    commit = tagged_commit(root, repo, tag)
    if commit is not None and commit != sha:
        raise Refused(f"tag {tag} exists and points at {commit}, not at {sha}. Nothing was changed.")
    drafts = releases_named(root, repo, tag)
    if drafts and (drafts != [False] or commit is None):
        raise Refused(f"a release for {tag} already exists as a draft, more than once, or without the tag. "
                      "Nothing was changed; look at the Releases page.")
    if commit is None:
        check_workflows(root, sha)
    return version, sha, notes, commit is None, not drafts


def publish(root: Path, repo: str, version: str, sha: str, notes: str, need_tag: bool) -> None:
    tag, title = f"v{version}", f"mojo-dllm {version}"
    if need_tag:
        try:
            annotation = post(root, f"repos/{repo}/git/tags", tag=tag, message=title, object=sha, type="commit")
            # Creating a ref fails when it exists, so this cannot move a tag that appeared since the check.
            post(root, f"repos/{repo}/git/refs", ref=f"refs/tags/{tag}", sha=annotation["sha"])
        except Refused as error:
            raise Refused(f"could not create tag {tag}: {error} {BY_HAND}") from error
        if tagged_commit(root, repo, tag) != sha:
            raise Refused(f"tag {tag} was created and does not point at {sha}; no release was made")
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "notes.md"
        path.write_text(notes, encoding="utf-8")
        print(gh(root, "release", "create", tag, "--repo", repo, "--verify-tag", "--title", title,
                 "--notes-file", str(path)).strip())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check or publish a release of a commit of main.")
    parser.add_argument("command", choices=("check", "publish"))
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args(argv)
    env = dict(os.environ)
    try:
        version, sha, notes, need_tag, need_release = inspect(args.root, env)
        if not need_release:
            print(f"v{version} is already released at {sha}; nothing to do")
        elif args.command == "check":
            what = "the annotated tag and the release" if need_tag else "the release (the tag exists)"
            print(f"v{version} at {sha}: the version numbers and the CHANGELOG agree; publish will create {what}")
        else:
            publish(args.root, env["GITHUB_REPOSITORY"], version, sha, notes, need_tag)
    except Refused as error:
        mark = "::error::" if env.get("GITHUB_ACTIONS") == "true" else ""
        print(f"{mark}release: {error}", file=sys.stderr)
        return error.status
    return 0


if __name__ == "__main__":
    sys.exit(main())
