"""scripts/release.py and .github/workflows/release.yml, the release a maintainer starts by hand.

The script runs against a scratch git repository and a `gh` stub that keeps tags and releases in a JSON file, so
nothing here reaches GitHub. PyYAML is not in the `test` group, so the workflow is read as text.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "release.py"
WORKFLOW = ROOT / ".github" / "workflows" / "release.yml"
CI = ROOT / ".github" / "workflows" / "ci.yml"

GH_STUB = r"""
import json, os, sys
state_path = os.environ["GH_STATE"]
state = json.load(open(state_path))
args = sys.argv[1:]
state["calls"].append(args)


def save():
    json.dump(state, open(state_path, "w"))


def http_error(code, text):
    save()
    print(f"gh: {text} (HTTP {code})", file=sys.stderr)
    sys.exit(1)


if args[0] == "api":
    method, path, fields = "GET", None, {}
    rest = args[1:]
    while rest:
        arg = rest.pop(0)
        if arg == "--method":
            method = rest.pop(0)
        elif arg == "-f":
            key, value = rest.pop(0).split("=", 1)
            fields[key] = value
        elif arg == "--jq":
            rest.pop(0)
        elif arg != "--paginate":
            path = arg
    route = f"{method} {path.split('?')[0]}"
    for prefix, code in state["errors"].items():
        if route.startswith(prefix):
            http_error(code, "refused by the stub")
    base = "repos/o/r/"
    if route.startswith(f"GET {base}git/ref/tags/"):
        tag = path.rsplit("/", 1)[1]
        if tag not in state["refs"]:
            http_error(404, "Not Found")
        print(json.dumps({"ref": f"refs/tags/{tag}", "object": state["refs"][tag]}))
    elif route.startswith(f"GET {base}git/tags/"):
        print(json.dumps(state["tags"][path.rsplit("/", 1)[1]]))
    elif route == f"POST {base}git/tags":
        sha = format(len(state["tags"]) + 1, "040x")
        state["tags"][sha] = {"tag": fields["tag"], "message": fields["message"],
                              "object": {"type": fields["type"], "sha": fields["object"]}}
        print(json.dumps({"sha": sha}))
    elif route == f"POST {base}git/refs":
        tag = fields["ref"].removeprefix("refs/tags/")
        if tag in state["refs"]:
            http_error(422, "Reference already exists")
        state["refs"][tag] = {"type": "tag" if fields["sha"] in state["tags"] else "commit", "sha": fields["sha"]}
        print(json.dumps({"ref": fields["ref"]}))
    elif route == f"GET {base}releases":
        for release in state["releases"]:
            print(json.dumps([release["tag_name"], release["draft"]]))
    else:
        http_error(500, f"the stub has no route {route}")
elif args[:2] == ["release", "create"]:
    tag = args[2]
    options = args[3:]
    value = lambda name: options[options.index(name) + 1]
    if "--verify-tag" not in options or tag not in state["refs"]:
        http_error(422, "tag missing")
    with open(value("--notes-file"), encoding="utf-8") as notes:
        state["releases"].append({"tag_name": tag, "draft": False, "title": value("--title"),
                                  "repo": value("--repo"), "notes": notes.read(), "options": options})
    print(f"https://example.invalid/releases/tag/{tag}")
else:
    http_error(500, "the stub has no such command")
save()
"""

CHANGELOG = """# Changelog

## [Unreleased]

## [1.2.3] - 2026-01-02

### Added

- A thing with `code` and a second line that is
  indented.

## [1.2.2] - 2026-01-01

### Fixed

- Older.
"""

NOTES = """### Added

- A thing with `code` and a second line that is
  indented.
"""


class Rig:
    def __init__(self, tmp: Path) -> None:
        self.tmp = tmp
        self.repo = tmp / "repo"
        self.repo.mkdir()
        bin_dir = tmp / "bin"
        bin_dir.mkdir()
        gh = bin_dir / "gh"
        gh.write_text(f"#!{sys.executable}\n{GH_STUB}")
        gh.chmod(0o755)
        self.state_file = tmp / "gh.json"
        self.state = {"calls": [], "refs": {}, "tags": {}, "releases": [], "errors": {}}
        self.env = {"PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "HOME": str(tmp),
                    "GH_STATE": str(self.state_file), "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1",
                    "GITHUB_REPOSITORY": "o/r", "GITHUB_REF": "refs/heads/main"}
        self.git("init", "-q", "-b", "main")
        self.write("pyproject.toml", '[project]\nversion = "1.2.3"\n')
        self.write("src/main.mojo", 'comptime VERSION = "1.2.3"\n')
        self.write("uv.lock", '[[package]]\nname = "mojo-dllm"\nversion = "1.2.3"\nsource = { virtual = "." }\n')
        self.write("CHANGELOG.md", CHANGELOG)
        self.write(".github/workflows/ci.yml", "name: CI\n")
        self.release_commit = self.commit("Release 1.2.3")
        # main has moved on: the release workflow is newer than the commit it releases.
        self.write(".github/workflows/release.yml", "name: release\n")
        self.commit("Add the release workflow")

    def git(self, *args: str) -> str:
        identity = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]
        return subprocess.run(["git", *identity, *args], cwd=self.repo, env=self.env, capture_output=True,
                              text=True, check=True).stdout.strip()

    def write(self, name: str, text: str) -> None:
        path = self.repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def commit(self, subject: str) -> str:
        """Commit everything on the current branch and, on main, move origin/main to it."""
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", subject)
        head = self.git("rev-parse", "HEAD")
        if self.git("branch", "--show-current") == "main":
            self.git("update-ref", "refs/remotes/origin/main", head)
        return head

    def run(self, command: str, version: str = "1.2.3", sha: str | None = None,
            **env: str) -> subprocess.CompletedProcess[str]:
        self.state_file.write_text(json.dumps(self.state))
        full = {**self.env, "RELEASE_VERSION": version,
                "RELEASE_SHA": self.release_commit if sha is None else sha, **env}
        result = subprocess.run([sys.executable, str(SCRIPT), command, "--root", str(self.repo)], env=full,
                                capture_output=True, text=True, timeout=60)
        self.state = json.loads(self.state_file.read_text())
        return result

    def writes(self) -> list[list[str]]:
        """The gh calls that change something."""
        return [c for c in self.state["calls"] if "POST" in c or c[0] == "release"]

    def annotated_tag(self, tag: str, commit: str) -> None:
        sha = "f" * 40
        self.state["tags"][sha] = {"tag": tag, "message": "m", "object": {"type": "commit", "sha": commit}}
        self.state["refs"][tag] = {"type": "tag", "sha": sha}


@pytest.fixture
def rig(tmp_path: Path) -> Rig:
    return Rig(tmp_path)


def refused(result: subprocess.CompletedProcess[str], rig: Rig, *words: str, status: int = 1) -> None:
    assert result.returncode == status, result.stdout + result.stderr
    for word in words:
        assert word in result.stderr, result.stderr
    assert rig.writes() == []


# the good path ------------------------------------------------------------------------------------------------

def test_check_accepts_a_release_commit_older_than_the_workflow_and_writes_nothing(rig: Rig) -> None:
    result = rig.run("check")
    assert result.returncode == 0, result.stderr
    assert "v1.2.3" in result.stdout and "create the annotated tag and the release" in result.stdout
    assert rig.writes() == []


def test_publish_creates_an_annotated_tag_and_a_release_with_the_changelog_section(rig: Rig) -> None:
    result = rig.run("publish")
    assert result.returncode == 0, result.stderr
    ref = rig.state["refs"]["v1.2.3"]
    assert ref["type"] == "tag", "the ref must point at a tag object, not at the commit"
    assert rig.state["tags"][ref["sha"]] == {"tag": "v1.2.3", "message": "mojo-dllm 1.2.3",
                                             "object": {"type": "commit", "sha": rig.release_commit}}
    [release] = rig.state["releases"]
    assert (release["tag_name"], release["title"], release["repo"]) == ("v1.2.3", "mojo-dllm 1.2.3", "o/r")
    assert release["notes"] == NOTES
    assert release["options"] == ["--repo", "o/r", "--verify-tag", "--title", "mojo-dllm 1.2.3", "--notes-file",
                                  release["options"][-1]], "no asset and no flag that would change an existing release"


def test_the_files_are_read_from_the_commit_and_not_from_the_checkout(rig: Rig) -> None:
    rig.write("CHANGELOG.md", "# Changelog\n\n## [1.2.3]\n\n- not the released text\n")
    rig.write("pyproject.toml", '[project]\nversion = "9.9.9"\n')
    result = rig.run("publish")
    assert result.returncode == 0, result.stderr
    assert rig.state["releases"][0]["notes"] == NOTES


def test_a_second_run_changes_nothing(rig: Rig) -> None:
    assert rig.run("publish").returncode == 0
    before = rig.writes()
    result = rig.run("publish")
    assert result.returncode == 0, result.stderr
    assert "already released" in result.stdout
    assert rig.writes() == before and len(rig.state["releases"]) == 1


def test_a_run_that_stopped_after_the_tag_creates_only_the_release(rig: Rig) -> None:
    rig.annotated_tag("v1.2.3", rig.release_commit)
    result = rig.run("publish")
    assert result.returncode == 0, result.stderr
    assert [c[:2] for c in rig.writes()] == [["release", "create"]]


def test_an_existing_tag_is_enough_even_when_main_has_changed_a_workflow(rig: Rig) -> None:
    """The token limit is on creating the tag. A tag a maintainer pushed by hand only needs its release."""
    rig.write(".github/workflows/ci.yml", "name: CI\n# bumped\n")
    rig.commit("Bump an action")
    rig.annotated_tag("v1.2.3", rig.release_commit)
    result = rig.run("publish")
    assert result.returncode == 0, result.stderr
    assert [c[:2] for c in rig.writes()] == [["release", "create"]]


# what is never overwritten -------------------------------------------------------------------------------------

@pytest.mark.parametrize("command", ["check", "publish"])
def test_a_tag_on_another_commit_is_left_alone(rig: Rig, command: str) -> None:
    rig.annotated_tag("v1.2.3", "a" * 40)
    refused(rig.run(command), rig, "v1.2.3", "a" * 40)


def test_a_lightweight_tag_is_left_alone(rig: Rig) -> None:
    rig.state["refs"]["v1.2.3"] = {"type": "commit", "sha": rig.release_commit}
    refused(rig.run("publish"), rig, "not annotated")


def test_an_annotated_tag_of_another_tag_is_left_alone(rig: Rig) -> None:
    rig.state["tags"]["e" * 40] = {"tag": "v1.2.3", "message": "m",
                                   "object": {"type": "tag", "sha": rig.release_commit}}
    rig.state["refs"]["v1.2.3"] = {"type": "tag", "sha": "e" * 40}
    refused(rig.run("publish"), rig, "not a commit")


@pytest.mark.parametrize("releases", [[True], [True, True], [False, True]])
def test_a_draft_release_of_the_tag_stops_the_run(rig: Rig, releases: list[bool]) -> None:
    rig.annotated_tag("v1.2.3", rig.release_commit)
    rig.state["releases"] = [{"tag_name": "v1.2.3", "draft": draft} for draft in releases]
    refused(rig.run("publish"), rig, "release for v1.2.3 already exists")


def test_a_release_whose_tag_is_missing_stops_the_run(rig: Rig) -> None:
    rig.state["releases"] = [{"tag_name": "v1.2.3", "draft": False}]
    refused(rig.run("publish"), rig, "release for v1.2.3 already exists")


def test_a_release_of_another_version_is_not_in_the_way(rig: Rig) -> None:
    rig.state["releases"] = [{"tag_name": "v1.2.2", "draft": False}]
    assert rig.run("publish").returncode == 0
    assert [r["tag_name"] for r in rig.state["releases"]] == ["v1.2.2", "v1.2.3"]


@pytest.mark.parametrize("route", ["GET repos/o/r/git/ref/tags/", "GET repos/o/r/releases"])
def test_an_api_error_is_not_read_as_absent(rig: Rig, route: str) -> None:
    rig.state["errors"][route] = 500
    refused(rig.run("publish"), rig, "HTTP 500")


def test_a_refused_tag_ref_stops_before_the_release(rig: Rig) -> None:
    rig.state["errors"]["POST repos/o/r/git/refs"] = 403
    result = rig.run("publish")
    assert result.returncode == 1, result.stdout
    assert "HTTP 403" in result.stderr and "by hand" in result.stderr
    assert rig.state["releases"] == [] and not any(c[0] == "release" for c in rig.state["calls"])


# what is refused before anything is read from GitHub -----------------------------------------------------------

@pytest.mark.parametrize("version", ["v1.2.3", "1.2", "1.2.3-rc1", "1.2.3\n", " 1.2.3", "1.2.3; echo x", "",
                                     "$(echo 1.2.3)"])
def test_a_version_that_is_not_three_numbers_is_refused(rig: Rig, version: str) -> None:
    refused(rig.run("publish", version=version), rig, "version", status=2)
    assert rig.state["calls"] == []


@pytest.mark.parametrize("sha", ["", "HEAD", "main", "a" * 39, "a" * 41, "A" * 40, "a" * 40 + "\n",
                                 "--output=/tmp/x"])
def test_a_sha_that_is_not_forty_hex_digits_is_refused(rig: Rig, sha: str) -> None:
    refused(rig.run("publish", sha=sha), rig, "40", status=2)
    assert rig.state["calls"] == []


def test_the_workflow_must_be_started_from_main(rig: Rig) -> None:
    refused(rig.run("publish", GITHUB_REF="refs/heads/other"), rig, "start the workflow from main", status=2)


# which commit can be released ----------------------------------------------------------------------------------

def test_an_unknown_commit_is_refused(rig: Rig) -> None:
    refused(rig.run("publish", sha="b" * 40), rig, "not a commit")


def test_a_tag_object_is_not_a_commit(rig: Rig) -> None:
    rig.git("tag", "-a", "x", "-m", "x", rig.release_commit)
    refused(rig.run("publish", sha=rig.git("rev-parse", "x")), rig, "not a commit")


def test_a_commit_that_is_not_on_main_is_refused(rig: Rig) -> None:
    rig.git("checkout", "-q", "-b", "side", rig.release_commit)
    side = rig.commit("Not merged")
    refused(rig.run("publish", sha=side), rig, "not on main")


def test_a_commit_that_reached_main_only_inside_a_merge_is_refused(rig: Rig) -> None:
    """main never pointed at it, so CI never ran on it as main."""
    rig.git("checkout", "-q", "-b", "side", rig.release_commit)
    side = rig.commit("On a branch")
    rig.git("checkout", "-q", "main")
    rig.git("merge", "-q", "--no-ff", "-m", "Merge side", "side")
    rig.git("update-ref", "refs/remotes/origin/main", "HEAD")
    refused(rig.run("publish", sha=side), rig, "not on main")


# what the tree at the commit must say --------------------------------------------------------------------------

def release_at(rig: Rig, name: str, text: str) -> str:
    """A later commit of main with one file changed."""
    rig.write(name, text)
    return rig.commit(f"Change {name}")


@pytest.mark.parametrize(("name", "text"), [
    ("pyproject.toml", '[project]\nversion = "1.2.4"\n'),
    ("src/main.mojo", 'comptime VERSION = "1.2.4"\n'),
    ("uv.lock", '[[package]]\nname = "mojo-dllm"\nversion = "1.2.4"\nsource = { virtual = "." }\n'),
])
def test_one_version_number_out_of_step_is_refused(rig: Rig, name: str, text: str) -> None:
    sha = release_at(rig, name, text)
    refused(rig.run("publish", sha=sha), rig, "version mismatch")


def test_a_version_other_than_the_one_in_the_tree_is_refused(rig: Rig) -> None:
    refused(rig.run("publish", version="1.2.2"), rig, "does not match version 1.2.3")


def test_a_changelog_without_the_section_is_refused(rig: Rig) -> None:
    sha = release_at(rig, "CHANGELOG.md", "# Changelog\n\n## [Unreleased]\n\n## [1.2.2]\n\n- Older.\n")
    refused(rig.run("publish", sha=sha), rig, "no section for 1.2.3")


def test_an_empty_changelog_section_is_refused(rig: Rig) -> None:
    sha = release_at(rig, "CHANGELOG.md", "# Changelog\n\n## [1.2.3]\n  \n\n## [1.2.2]\n\n- Older.\n")
    refused(rig.run("publish", sha=sha), rig, "section for 1.2.3 is empty")


def test_a_commit_with_unreleased_changes_is_refused(rig: Rig) -> None:
    """Its tree holds work that the version's notes do not list."""
    sha = release_at(rig, "CHANGELOG.md", CHANGELOG.replace("## [Unreleased]\n", "## [Unreleased]\n\n- Later.\n"))
    refused(rig.run("publish", sha=sha), rig, "[Unreleased]")


@pytest.mark.parametrize("path", [".github/workflows/ci.yml", ".github/workflows/release.yml"])
def test_a_commit_whose_workflows_differ_from_main_is_refused_before_the_gates(rig: Rig, path: str) -> None:
    """GitHub refuses the workflow's token a tag on a commit that changes or adds a workflow file relative to
    main. Both cases: a file that main changed later, and one that main has deleted."""
    if path.endswith("release.yml"):
        sha = rig.git("rev-parse", "HEAD")
        rig.git("rm", "-q", path)
    else:
        sha = rig.release_commit
        rig.write(path, "name: CI\n# bumped\n")
    rig.commit("Move main on")
    refused(rig.run("check", sha=sha), rig, "workflow", path)


# the workflow -------------------------------------------------------------------------------------------------

def workflow_text() -> str:
    return WORKFLOW.read_text(encoding="utf-8")


def blocks(text: str, key: str, indent: int) -> dict[str, str]:
    """The entries of the mapping under the line `key:` at `indent` spaces: {name: the entry's text}."""
    head = f"{' ' * indent}{key}:"
    lines = text.splitlines()
    start = lines.index(head) + 1
    entries: dict[str, str] = {}
    name = None
    for line in lines[start:]:
        stripped = line.lstrip()
        if not stripped or stripped.startswith("#"):
            continue
        depth = len(line) - len(stripped)
        if depth <= indent:
            break
        if depth == indent + 2:
            name = stripped.split(":", 1)[0]
            entries[name] = ""
        entries[name] += line + "\n"
    return entries


def run_blocks(text: str) -> list[str]:
    """The shell text of every `run:` in a piece of a workflow."""
    found: list[str] = []
    lines = text.splitlines()
    for number, line in enumerate(lines):
        match = re.match(r"^(\s*)(- )?run:\s*(.*)$", line)
        if not match:
            continue
        depth = len(match[1]) + len(match[2] or "")
        value = match[3]
        if value not in ("|", ">"):
            found.append(value)
            continue
        body = []
        for following in lines[number + 1:]:
            if following.strip() and len(following) - len(following.lstrip()) <= depth:
                break
            body.append(following.strip())
        found.append("\n".join(body).strip())
    return found


def jobs() -> dict[str, str]:
    return blocks(workflow_text(), "jobs", 0)


def test_the_release_is_started_by_hand_and_by_nothing_else() -> None:
    triggers = blocks(workflow_text(), "on", 0)
    assert set(triggers) == {"workflow_dispatch"}
    inputs = blocks(workflow_text(), "inputs", 4)
    assert set(inputs) == {"version", "sha"}
    assert all("required: true" in entry and "type: string" in entry for entry in inputs.values())


def test_only_the_publish_job_can_write() -> None:
    text = workflow_text()
    assert "\npermissions:\n  contents: read\n" in text
    assert re.findall(r"^\s*([\w-]+): write\b", text, re.MULTILINE) == ["contents"]
    assert "write-all" not in text
    assert "    permissions:\n      contents: write\n" in jobs()["publish"]


def test_no_expression_reaches_a_shell() -> None:
    """An input written into a `run:` block is a script injection. They go through `env:` or `with:` only."""
    commands = run_blocks(workflow_text())
    assert len(commands) >= 5
    assert [c for c in commands if "${{" in c] == []
    uses = [line.strip() for line in workflow_text().splitlines() if "inputs." in line]
    allowed = re.compile(r"(RELEASE_VERSION|RELEASE_SHA|ref): \$\{\{ inputs\.(version|sha) \}\}")
    assert uses and all(allowed.fullmatch(line) for line in uses), uses


def test_the_tag_waits_for_the_check_and_the_gates() -> None:
    all_jobs = jobs()
    assert list(all_jobs) == ["check", "gates", "publish"]
    assert "    needs: check\n" in all_jobs["gates"]
    assert "    needs: [check, gates]\n" in all_jobs["publish"]
    for name, job in all_jobs.items():
        assert not re.search(r"^    if:", job, re.MULTILINE), f"{name} could run after a failed job"
        assert "continue-on-error" not in job
        assert "    timeout-minutes: " in job
    assert run_blocks(all_jobs["check"]) == ["python3 scripts/release.py check"]


def test_the_gates_run_ci_local_at_the_released_commit_and_cannot_hide_a_failure() -> None:
    gates = jobs()["gates"]
    assert "ref: ${{ inputs.sha }}\n" in gates
    [command] = [c for c in run_blocks(gates) if "ci-local.sh" in c]
    lines = command.splitlines()
    assert lines[0] == "set -o pipefail", "without pipefail, `| tee` returns tee's status and a failed gate passes"
    assert lines[1].startswith("bash scripts/ci-local.sh 2>&1 | tee ")
    assert "--fast" not in command and "--only" not in command and "|| true" not in command
    assert "no GPU" in gates and "were not run" in gates


def test_the_job_that_can_write_runs_nothing_from_the_released_commit() -> None:
    publish = jobs()["publish"]
    assert "ref:" not in publish
    assert run_blocks(publish) == ["python3 scripts/release.py publish"]
    assert [u.split("@")[0] for u in re.findall(r"uses: (\S+)", publish)] == ["actions/checkout"]
    for job in jobs().values():
        assert job.count("persist-credentials: false") == job.count("actions/checkout@")


def test_the_actions_and_tool_versions_are_the_ones_ci_uses() -> None:
    """ci.yml's pins are checked against their tags by the action-pin gate; a release must build the same way."""
    text, ci = workflow_text(), CI.read_text(encoding="utf-8")
    pins = re.findall(r"uses: (.*)$", text, re.MULTILINE)
    assert pins and all(f"uses: {pin}\n" in ci for pin in pins), pins
    for pattern in (r'\n\s+version: "([^"]+)"', r'node-version: "([^"]+)"', r"markdownlint-cli2@(\S+)",
                    r'MDBOOK_VERSION: "([^"]+)"', r'MDBOOK_SHA256: "([^"]+)"'):
        ours, theirs = re.findall(pattern, text), re.findall(pattern, ci)
        assert ours and set(ours) <= set(theirs), pattern


def test_two_releases_never_run_at_once() -> None:
    assert "\nconcurrency:\n  group: release\n  cancel-in-progress: false\n" in workflow_text()
