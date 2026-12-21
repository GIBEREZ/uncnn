#!/usr/bin/env python3
"""Build the model-free uncnn source ZIP. Only --tag needs Git."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
# 只复制清单中的文件。即使开发目录中存在本地 SDK、权重或编译产物，也不会打包。
FILES = (
    "uncnn.uplugin",
    "Resources/Icon128.png",
    "Source/ThirdParty/ncnnLibrary/LICENSE.txt",
    "Source/ThirdParty/ncnnLibrary/ncnnLibrary.Build.cs",
    "Source/UncnnRuntime/UncnnRuntime.Build.cs",
    "Source/UncnnRuntime/Private/UncnnRuntimeModule.cpp",
    "Source/UncnnRuntime/Public/UncnnRuntimeModule.h",
)
DOCS = ("README.md", "README.zh.md")


def core_source(text):
    """Drop only explicitly delimited model blocks, never unrelated DLL guards."""
    markers = {"#region UncnnModels": "#endregion", "#if WITH_UNCNN_AUDIO2FACE3D": "#endif"}
    lines = []
    end = None
    for line in text.splitlines():
        directive = line.strip()
        if end:
            if directive == end:
                end = None
            elif directive.startswith(("#if", "#else", "#elif", "#region")):
                raise ValueError("Unexpected nested model block: " + directive)
        elif directive in markers:
            end = markers[directive]
        elif not directive and (not lines or lines[-1].strip() in ("", "{")):
            continue
        else:
            lines.append(line)
    if end:
        raise ValueError("Unterminated model block")
    result = re.sub(r"\n\n+(?= *\})", "\n", "\n".join(lines)) + "\n"
    if re.search(r"piper|audio2face|UncnnSettings|UncnnModels|WITH_UNCNN_|[/\\]Business[/\\]", result, re.I):
        raise ValueError("Unexpected model dependency in core source")
    return result


def collect():
    files = {}
    for name in FILES + DOCS:
        path = ROOT / ("Tools/Core" if name in DOCS else "") / name
        if path.is_symlink() or not path.resolve().is_relative_to(ROOT):
            raise ValueError(f"Invalid input: {path}")
        if path.suffix == ".png":
            files[name] = path.read_bytes()
        else:
            text = path.read_text(encoding="utf-8-sig")
            if name.startswith("Source/UncnnRuntime/"):
                text = core_source(text)
            files[name] = text.encode("utf-8")

    plugin = json.loads(files["uncnn.uplugin"])
    if [m["Name"] for m in plugin["Modules"]] != ["UncnnRuntime"]:
        raise ValueError("Check the runtime module list before packaging")
    version = plugin["VersionName"]
    if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)*", version):
        raise ValueError("Expected a numeric VersionName, e.g. 1.0")
    plugin["Description"] = "Core ncnn integration for UE5. Requires an external Win64 ncnn package."
    plugin["CanContainContent"] = False
    files["uncnn.uplugin"] = (json.dumps(plugin, indent=4, ensure_ascii=False) + "\n").encode()
    return version, files


def package(output, version, files):
    output.mkdir(parents=True, exist_ok=True)
    target = output / f"uncnn-core-{version}.zip"
    # 固定文件顺序、权限和时间戳，避免将本机时间或文件属性写入压缩包。
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        archive = Path(tmp) / target.name
        with zipfile.ZipFile(archive, "w") as z:
            for name, data in sorted(files.items()):
                entry = zipfile.ZipInfo("uncnn/" + name)
                entry.create_system = 3
                entry.external_attr = 0o100644 << 16
                z.writestr(entry, data, compress_type=zipfile.ZIP_DEFLATED)
        with zipfile.ZipFile(archive) as z:
            if z.namelist() != ["uncnn/" + name for name in sorted(files)] or z.testzip():
                raise ValueError("Archive validation failed")
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        archive.replace(target)
    checksum = target.with_suffix(".zip.sha256")
    checksum.write_bytes(f"{digest}  {target.name}\n".encode("ascii"))
    print(f"{target} ({len(files)} files)\n{checksum}\nSHA256 {digest}")


def tag_snapshot(version, files):
    """Tag a standalone tree so GitHub's source archives are also model-free."""
    tag = f"core-v{version}"
    with tempfile.TemporaryDirectory() as tmp:
        # 使用隔离索引和无父提交快照，不切换分支、不修改用户索引，不自动推送。
        env = dict(os.environ, GIT_INDEX_FILE=str(Path(tmp) / "index"))

        def git(*args, data=None):
            return subprocess.run(["git", *args], cwd=ROOT, env=env, input=data,
                                  stdout=subprocess.PIPE, check=True).stdout.decode().strip()

        if git("tag", "--list", tag):
            raise ValueError(f"Tag {tag} already exists")
        index = []
        for name, content in sorted(files.items()):
            blob = git("hash-object", "-w", "--stdin", data=content)
            index.append(f"100644 {blob}\t{name}\n")
        git("update-index", "--index-info", data="".join(index).encode())
        tree = git("write-tree")
        commit = git("commit-tree", tree, "-m", f"Package uncnn Core {version}",
                     "-m", "Source revision " + git("rev-parse", "HEAD"))
        git("tag", tag, commit)
        print(f"Local tag {tag} -> {commit}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dist", help="output directory")
    parser.add_argument("--tag", action="store_true", help="also create a local core-vVERSION snapshot tag")
    args = parser.parse_args()
    if args.tag and subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT):
        parser.error("Commit changes before creating a release tag")
    version, files = collect()
    package(args.output, version, files)
    if args.tag:
        tag_snapshot(version, files)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError, zipfile.BadZipFile) as error:
        raise SystemExit(f"Packaging failed: {error}")
