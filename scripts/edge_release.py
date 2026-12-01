"""Fingerprint and verify a local CrowdGuard edge release for rollback."""

import argparse
from hashlib import file_digest
from importlib import metadata
import json
from os import fstat
from pathlib import Path, PureWindowsPath
import platform
import re
from stat import S_ISREG
import subprocess


ROOT = Path(__file__).resolve().parents[1]
FORMAT_VERSION = 1
LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
SHA256 = re.compile(r"[0-9a-f]{64}")
GIT_REVISION = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")


def git_info():
    def git(*args):
        try:
            result = subprocess.run(["git", "--no-optional-locks", *args], cwd=ROOT,
                                    capture_output=True, text=True, timeout=10, check=True)
        except (OSError, subprocess.SubprocessError) as exc:
            raise ValueError("Use a CrowdGuard Git checkout with Git available") from exc
        return result.stdout.strip()

    if Path(git("rev-parse", "--show-toplevel")).resolve() != ROOT:
        raise ValueError("Run the release tool from its CrowdGuard checkout")
    revision = git("rev-parse", "--verify", "HEAD")
    if not GIT_REVISION.fullmatch(revision):
        raise ValueError("Git did not report a full revision")
    clean = not git("status", "--porcelain", "--untracked-files=normal")
    return {"revision": revision, "worktree_clean": clean}


def runtime_versions():
    packages = {"llama-cpp-python"}
    for name in ("requirements-deploy.txt", "requirements.txt"):
        for line in (ROOT / name).read_text(encoding="utf-8").splitlines():
            if match := re.match(r"^([A-Za-z0-9][A-Za-z0-9_.-]*)==", line):
                packages.add(match.group(1))

    dependencies = {}
    for name in sorted(packages):
        try:
            dependencies[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            dependencies[name] = None
    return {
        "interpreter": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "system": platform.system(),
            "architecture": platform.machine(),
        },
        "dependencies": dependencies,
    }


def _file_identity(info):
    return (info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns)


def fingerprint(path):
    listed = path.stat()
    if not S_ISREG(listed.st_mode):
        raise ValueError("expected a regular file")
    with path.open("rb") as stream:
        before = fstat(stream.fileno())
        if _file_identity(before) != _file_identity(listed):
            raise ValueError("file changed before hashing")
        digest = file_digest(stream, "sha256").hexdigest()
        after = fstat(stream.fileno())
        if _file_identity(before) != _file_identity(after) or _file_identity(after) != _file_identity(path.stat()):
            raise ValueError("file changed while hashing")
    return {"size_bytes": before.st_size, "sha256": digest}


def collect_files(root, specs, *, allow_missing):
    if not specs:
        return {}
    root = root.resolve()
    files = {}
    for spec in specs:
        label, _, relative = spec.partition("=")
        if not LABEL.fullmatch(label) or not relative:
            raise ValueError("Use LABEL=RELATIVE_PATH with a short alphanumeric label")
        if label in files:
            raise ValueError(f"Duplicate input label {label}")
        relative_path = Path(relative)
        windows_path = PureWindowsPath(relative)
        if relative_path.is_absolute() or windows_path.drive or windows_path.root or ":" in relative:
            raise ValueError(f"Input {label} requires a local path relative to its declared root")
        path = (root / relative_path).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Input {label} is outside its declared root")
        try:
            files[label] = fingerprint(path)
        except FileNotFoundError as exc:
            if not allow_missing:
                raise ValueError(f"Input file {label} is missing") from exc
            files[label] = None
        except OSError as exc:
            raise ValueError(f"Could not read input file {label}") from exc
        except ValueError as exc:
            raise ValueError(f"Input {label} {exc}") from exc
    return files


def capture_release(config_root, configs, model_root, models, *, allow_missing=False):
    return {
        "format_version": FORMAT_VERSION,
        "code": git_info(),
        "runtime": runtime_versions(),
        "configs": collect_files(config_root, configs, allow_missing=allow_missing),
        "models": collect_files(model_root, models, allow_missing=allow_missing),
    }


def validate_manifest(manifest):
    if (not isinstance(manifest, dict) or set(manifest) != {"format_version", "code", "runtime", "configs", "models"}
            or type(manifest["format_version"]) is not int or manifest["format_version"] != FORMAT_VERSION):
        raise ValueError("expected a version 1 edge release manifest")
    code = manifest["code"]
    if (not isinstance(code, dict) or set(code) != {"revision", "worktree_clean"}
            or not isinstance(code["revision"], str) or not GIT_REVISION.fullmatch(code["revision"])
            or type(code["worktree_clean"]) is not bool):
        raise ValueError("invalid Git revision metadata in release manifest")
    runtime = manifest["runtime"]
    if not isinstance(runtime, dict) or set(runtime) != {"interpreter", "dependencies"}:
        raise ValueError("invalid runtime metadata in release manifest")
    for name, values in runtime.items():
        if not isinstance(values, dict) or not all(
            LABEL.fullmatch(key) and (isinstance(value, str) or (name == "dependencies" and value is None))
            for key, value in values.items()
        ):
            raise ValueError("invalid runtime entries in release manifest")
    for category in ("configs", "models"):
        files = manifest[category]
        if not isinstance(files, dict) or not all(
            LABEL.fullmatch(label) and isinstance(info, dict) and set(info) == {"size_bytes", "sha256"}
            and type(info["size_bytes"]) is int and info["size_bytes"] >= 0
            and isinstance(info["sha256"], str) and SHA256.fullmatch(info["sha256"])
            for label, info in files.items()
        ):
            raise ValueError(f"invalid {category} fingerprints in release manifest")


def verify_release(expected, actual):
    validate_manifest(expected)
    differences = []
    if expected["code"]["revision"] != actual["code"]["revision"]:
        differences.append({"field": "code.revision", "reason": "changed"})
    if not (expected["code"]["worktree_clean"] and actual["code"]["worktree_clean"]):
        differences.append({"field": "code.worktree_clean", "reason": "release or restore has local changes"})

    sections = [(f"runtime.{key}", expected["runtime"][key], actual["runtime"][key])
                for key in ("interpreter", "dependencies")]
    sections.extend((key, expected[key], actual[key]) for key in ("configs", "models"))
    for section, saved, current in sections:
        for label in sorted(saved.keys() | current.keys()):
            if label not in saved:
                reason = "unexpected entry"
            elif label not in current:
                reason = "missing entry"
            elif current[label] == saved[label]:
                continue
            elif section in ("configs", "models") and current[label] is None:
                reason = "file missing"
            else:
                reason = "changed"
            differences.append({"field": f"{section}.{label}", "reason": reason})
    return {"status": "mismatch" if differences else "match", "differences": differences}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("capture", help="write a fingerprint for the installed release")
    capture.add_argument("--out", required=True, type=Path, help="new release JSON file")
    verify = commands.add_parser("verify", help="compare the installed release with a saved fingerprint")
    verify.add_argument("--manifest", required=True, type=Path, help="saved release JSON file")
    for command in (capture, verify):
        command.add_argument("--config-root", type=Path, default=Path.cwd(),
                             help="base directory for configuration paths")
        command.add_argument("--model-root", type=Path, default=ROOT / "weights",
                             help="base directory for model paths")
        command.add_argument("--config", action="append", default=[], metavar="LABEL=PATH",
                             help="configuration or calibration file")
        command.add_argument("--model", action="append", default=[], metavar="LABEL=PATH",
                             help="model checkpoint file")
    args = parser.parse_args()
    try:
        checking = args.command == "verify"
        actual = capture_release(args.config_root, args.config, args.model_root, args.model, allow_missing=checking)
        if checking:
            expected = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
            result = verify_release(expected, actual)
        else:
            with args.out.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(json.dumps(actual, indent=2, sort_keys=True) + "\n")
            if not actual["code"]["worktree_clean"]:
                print("Saved release metadata. Local code changes prevent verification of this snapshot.")
            else:
                print("Saved release fingerprint.")
            return
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Edge release check failed. {exc}\n")
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["status"] == "match" else 1)


if __name__ == "__main__":
    main()
