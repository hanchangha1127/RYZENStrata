"""Prepare the selected Windows Qwen4 runtime and its GGUFs on the model SSD."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import NamedTuple
import zipfile

from strata_control import acquisition, atomic, transfer, winproc


class Asset(NamedTuple):
    url: str
    size: int
    sha256: str

    @property
    def name(self) -> str:
        return self.url.rsplit("/", 1)[1]


TAG = "qwen4-35b-v0.1.2"
MTP_TAG = "qwen4-35b-v0.2.0"
DMTP_TAG = "qwen4-35b-dmtp-v0.1.0"
TARGET = ("https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/"
          "85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_M/")
DRAFTER = ("https://huggingface.co/magnitudedev/Qwen4-35B-A3B-GGUF/resolve/"
           "8cc98e98b3d032819822cb24e6f1c3053e81af16/")
PACKAGE = Asset(
    f"https://github.com/hanchangha1127/RYZENStrata/releases/download/{TAG}/qwen4-strata-windows-x64-gfx1151-v0.1.2.zip",
    145342890, "a58a2b43a775d45d3f73678f44b903ad04380a0a901e617518dde0c28c480366",
)
MTP_PACKAGE = Asset(
    f"https://github.com/hanchangha1127/RYZENStrata/releases/download/{MTP_TAG}/qwen4-strata-mtp-windows-x64-gfx1151-v0.2.0.zip",
    144497807, "f0e84be3a2c085341116f3ed6e8e5e90276f52da1d75fa10d8b070ff314e77e2",
)
TARGET_SHARDS = (
    Asset(TARGET + "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
          23664328800, "e726deb276e49404c7f4c9f9b095755f658504fc7a2debd81c23f50be45f7d76"),
    Asset(TARGET + "Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
          11520258240, "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"),
)
DMTP_PACKAGE = Asset(
    f"https://github.com/hanchangha1127/RYZENStrata/releases/download/{DMTP_TAG}/qwen4-strata-dmtp-windows-x64-gfx1151.zip",
    144590780, "8b7942642082e954b446cebc45aa86dbbfe62b9f9c2f42fe8dc02344cd8ca52a",
)
DMTP_CHECKPOINT = "https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp/resolve/dfa64aaed366e4e7082ab7959e0b1bd47c29d3fe/"
DMTP_FILES = (
    Asset(DMTP_CHECKPOINT + "model.safetensors", 717727840, "63b3df9128975077d50b8242fa595bb0608e8fea17b44f04013b424acfbe4c6a"),
    Asset(DMTP_CHECKPOINT + "config.json", 5154, "2c94bf59925f95942182737c0875e79b4a50ddf47cdbf02ad842a7db7e57eaaa"),
)
MODELS = (
    *TARGET_SHARDS,
    Asset(DRAFTER + "Qwen4-35B-A3B-DFlash2-BF16.gguf",
          790364160, "3e70eb0111259b934391ebe70ce2dbb4a9c59426ced9c1a03dd022c5e6f4729f"),
)
MIX33_TAG = "qwen4-abliterated-v0.1.1"
MIX33_PACKAGE = Asset(
    f"https://github.com/hanchangha1127/RYZENStrata/releases/download/{MIX33_TAG}/qwen4-abliterated-windows-x64-gfx1151-v0.1.1.zip",
    144495771, "0d0fd4c57109f7cc024837c98e3bebd4cb96c4ceeef77abed621e16ededf0ef0",
)
MIX33_PUBLISHER = "https://huggingface.co/orcarouter/Qwen4-35B-A3B-abliterated-GGUF"
MIX33_GGUF = Asset(
    MIX33_PUBLISHER + "/blob/main/Qwen4-35B-A3B-abliterated-Mix-33G.gguf",
    33102024960, "3f21677a16d5177a5901701cd7f86680972b84541fdc41d906e1d90dd3538811",
)
CACHE = ".qwen4-setup"
# Files eligible for replacement must match a version previously published for that model.
PREVIOUS_PACKAGE_FILES = {
    TAG: {
        "Start-Qwen4-Strata.bat": {"dbe62cd2a9fb255fc133b6d87fe9282e93bc07ef4887e4be6640cdb4526bace0"},
        "README.md": {"9214915304e8a3f7261ed3179f5e24e8c430b0adf6cdd1ce419e96863e99a375"},
    },
    MTP_TAG: {
        "Start-Qwen4-Strata.bat": {"dbe62cd2a9fb255fc133b6d87fe9282e93bc07ef4887e4be6640cdb4526bace0"},
        "README.md": {"9214915304e8a3f7261ed3179f5e24e8c430b0adf6cdd1ce419e96863e99a375",
                      "6fe00bcb8f0c70f5368602ccd6fba8241cee0fa5014106fd8eb544fd1cc930a0"},
        "strata-native/start.py": {"f5ead79ef4fed7744ad0b836b1b4f67b40e8e48ed858cd4998f5d7557de61fca"},
        "strata-native/desktop.py": {"3071907d0ceca2579fab219181a7155d06ee4b8580e913cdbbc9517677e65eba"},
        "strata-native/server.template.json": {"b01429e56cf4a4d752e26ecafe9d766b5f93f38789703f2500c59133a874ef26"},
        "strata-native/prepare_assets.py": {"e7bad8710ac7ae80386965ad4a2e85de6cdccc0ebdd4e4aee389bb014bbb4686"},
        "strata-native/terminal/strata_control/ryzen_policy.py": {"831cd924ebed481b01d5fb05f8196f3e9e47f7e0d781288cf29b4b264e26395c"},
    },
    MIX33_TAG: {
        "Start-Qwen4-Abliterated.bat": {"dbe62cd2a9fb255fc133b6d87fe9282e93bc07ef4887e4be6640cdb4526bace0"},
        "README.md": {"6ccbc9ed55005e23e1ae66a7186f941ab16dcf4e0ed1508b6538296257bc3619"},
    },
}

# DMTP shares the embedded-MTP target assets. Upgrades may replace only these
# known bytes from the shipped v0.2.0 files (or their listed predecessors).
PREVIOUS_PACKAGE_FILES[DMTP_TAG] = {
    key: set(values) for key, values in PREVIOUS_PACKAGE_FILES[MTP_TAG].items()
}
for _name, _sha in {
    "README.md": "4d978b5bd1f2e9c2f25c5f5901b2e40b6822316635bf8ccd31928d2b4dbb98ba",
    "strata-native/start.py": "6f1204f62f85143c2f182dc4cf0cdc445166abec14d25273b7ab22f26783c8ad",
    "strata-native/server.template.json": "77684b79f90cedcb9b0a56c706b1f74c8d9b232bf968a5617a6586c9412f52e5",
    "strata-native/terminal/serve/server.py": "117e7decb99e98f99cde9ab9f831345aa876516fe2cd718a435058cd025e582a",
    "strata-native/terminal/serve/server_parts/core.py": "285cd9f8991d8debd2527b2c5fdf4c7ac2140ab9cc0c0099b495931ea9b2c097",
    "strata-native/terminal/strata_control/ryzen_policy.py": "eff738303f07cacd2c72bbf5bf606c4513beeab75abd384fe2397f94f09dd835",
}.items():
    PREVIOUS_PACKAGE_FILES[DMTP_TAG].setdefault(_name, set()).add(_sha)

# Allow an explicit switch back to native MTP from unmodified DMTP files.
for _name, _sha in {
    "README.md": "776cdae7f64fc365beff5ec8187d69bb5e757bf240ab71118bcbd09b76aa010e",
    "strata-native/start.py": "77efc630b5bc81698baff6eee07dbd578e13f43990475cca6e01d18505a8f7ab",
    "strata-native/server.template.json": "d20568985df367cd312ef250fb5de1d5d7e63f640c4fce2c9dff03a323e587bb",
    "strata-native/terminal/serve/server.py": "a1e31043095be98972bd04d62a32182fbff17fdbd92c3d9593a241402bb70909",
    "strata-native/terminal/serve/server_parts/core.py": "66647250f16a9c5a9016d414e205ae90619290e24be90785a5dec22491160007",
    "strata-native/terminal/strata_control/ryzen_policy.py": "f98b680f5936d0029efcdfa48ce5388c070d09b58c2da20fe097021f26e29884",
}.items():
    PREVIOUS_PACKAGE_FILES[MTP_TAG].setdefault(_name, set()).add(_sha)


def _mix33_hint(data_dir: Path) -> str:
    return (f"Place your original {MIX33_GGUF.name} in {data_dir}, or pass its folder with --data-dir. "
            f"Model access and download: {MIX33_PUBLISHER}")


def standard_drafting(data_dir: Path, requested: str | None) -> str:
    """Reuse the installed standard profile's mode. A fresh installation defaults to DFlash2."""
    if requested in ("mtp", "dmtp"):
        return requested
    try:
        template = json.loads((data_dir / "strata-native" / "server.template.json").read_bytes())
    except (OSError, ValueError):
        return "dflash2"
    if (isinstance(template, dict) and template.get("model_name") == "qwen4-35b-a3b-ud-q4_k_m"
            and template.get("drafting") in ("mtp", "dmtp")):
        if requested == "dflash2":
            raise SystemExit("This directory contains the embedded-MTP assets. Use a separate --data-dir for DFlash2.")
        return template["drafting"]
    return "dflash2"


def _assets(mix33: bool, mtp: bool, dmtp: bool = False):
    if mix33:
        return MIX33_TAG, MIX33_PACKAGE, ()
    if dmtp:
        return DMTP_TAG, DMTP_PACKAGE, TARGET_SHARDS
    if mtp:
        return MTP_TAG, MTP_PACKAGE, TARGET_SHARDS
    return TAG, PACKAGE, MODELS


def plan(data_dir: Path, *, mix33: bool = False, mtp: bool = False, dmtp: bool = False) -> None:
    tag, package, models = _assets(mix33, mtp, dmtp)
    print(f"Qwen4 Windows HIP release: {tag}\nModel and launcher directory: {data_dir}")
    if mix33:
        print("Mix-33G: embedded MTP, Q8 KV, GPU flash attention and direct SSD N-gram reads.")
        if (data_dir / MIX33_GGUF.name).is_file():
            print(f"  verify local GGUF: {MIX33_GGUF.name} ({MIX33_GGUF.size / 1e9:.2f} GB)")
        else:
            print("  " + _mix33_hint(data_dir))
    elif dmtp:
        print("UD-Q4_K_M: embedded MTP first candidate and Piggy12 DMTP continuations on gfx1151. Requires ROCm PyTorch.")
        for asset in DMTP_FILES:
            print(f"  verify or download: strata-native/dmtp/{asset.name} ({asset.size:,} bytes)")
    elif mtp:
        print("UD-Q4_K_M: embedded MTP from block 40, Q8 KV, GPU attention and direct SSD N-gram reads.")
    for asset in (package, *models):
        paths = [data_dir / asset.name]
        if asset == package:
            paths.append(data_dir / CACHE / asset.name)
        status = "verify existing file" if any(p.is_file() for p in paths) else "download"
        print(f"  {status}: {asset.name} ({asset.size / 1e9:.2f} GB)")


def _local(folder: Path, name: str) -> Path:
    path = folder / name
    if not path.is_relative_to(folder) or path.resolve() != path:
        raise ValueError(f"Expected an ordinary path inside {folder}: {name}")
    return path


def _fingerprint(asset: Asset, path: Path) -> list[str | int]:
    info = path.stat()
    return [asset.sha256, info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns]


def _obtain(asset: Asset, target: Path, cache: Path, *, remember: bool = False,
            missing_hint: str = "", selector: str = "qwen4-35b-a3b") -> None:
    """Use the transfer module's verified partials and cache model verification across starts."""
    receipt = _local(cache, asset.sha256 + ".verified.json")
    if target.exists():
        if not target.is_file() or target.stat().st_size != asset.size:
            raise ValueError(f"Expected a {asset.size}-byte file at {target}. Move the existing entry aside before retrying.")
        fingerprint = _fingerprint(asset, target)
        if remember and receipt.is_file():
            try:
                if json.loads(receipt.read_text(encoding="utf-8")) == fingerprint:
                    return
            except ValueError:
                pass
        print(f"Verifying {target.name}", flush=True)
        if transfer.sha256_file(target) != asset.sha256:
            raise ValueError(f"Existing file failed its pinned SHA-256 check: {target}. Move it aside before retrying.")
        if _fingerprint(asset, target) != fingerprint:
            raise ValueError(f"File changed during verification: {target}. Retry setup.")
    else:
        if missing_hint:
            raise ValueError(missing_hint)
        partial = _local(cache, asset.sha256 + ".part")
        acquisition.require(asset.name, f"py -3 tools/agent_setup.py --model {selector}")
        print(f"Downloading {target.name} ({asset.size / 1e9:.2f} GB)", flush=True)
        transfer.download(asset.url, partial, size=asset.size, sha256=asset.sha256,
                          what=asset.name, say=lambda line: print(line, flush=True))
        # Windows rename fails if a different process has created the destination.
        partial.rename(target)
        fingerprint = _fingerprint(asset, target)
    if remember:
        _local(cache, receipt.name + ".tmp")
        atomic.write_text(receipt, json.dumps(fingerprint))


def _install_package(archive: Path, data_dir: Path, cache: Path, tag: str = TAG) -> None:
    """Preflight every path, then publish each new or verified replacement file atomically."""
    changes = []
    previous = PREVIOUS_PACKAGE_FILES.get(tag, {})
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            if member.is_dir():
                continue
            # A model directory may also be a checkout with its own README.md.
            name = "Qwen4-README.md" if member.filename == "README.md" else member.filename
            path = _local(data_dir, name)
            if not path.exists():
                changes.append((member, path, None))
                continue
            if path.is_file() and path.stat().st_size == member.file_size:
                with bundle.open(member) as source, path.open("rb") as existing:
                    if all(chunk == existing.read(len(chunk))
                           for chunk in iter(lambda: source.read(1 << 20), b"")):
                        continue
            allowed = previous.get(member.filename)
            if allowed and path.is_file():
                old_digest = transfer.sha256_file(path)
                if old_digest in allowed:
                    changes.append((member, path, old_digest))
                    continue
            raise ValueError(f"Existing file differs from {tag}: {path}. Move it aside before retrying.")
        if not changes:
            return
        # The Start batch file calls the new desktop helper, so publish it last.
        changes.sort(key=lambda change: change[1].name.startswith("Start-"))
        with tempfile.TemporaryDirectory(dir=cache) as stage:
            temp = Path(stage) / "member"
            for member, path, old_digest in changes:
                path.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(member) as source, temp.open("xb") as dest:
                    shutil.copyfileobj(source, dest, length=1 << 20)
                if old_digest is None:
                    temp.rename(path)
                elif path.is_file() and transfer.sha256_file(path) == old_digest:
                    temp.replace(path)
                else:
                    raise ValueError(f"File changed while upgrading: {path}. Retry after checking its contents.")


def install(data_dir: Path, *, mix33: bool = False, mtp: bool = False, dmtp: bool = False) -> None:
    data_dir = data_dir.resolve()
    tag, package, models = _assets(mix33, mtp, dmtp)
    try:
        if mix33 and not _local(data_dir, MIX33_GGUF.name).is_file():
            raise ValueError(_mix33_hint(data_dir))
        cache = _local(data_dir, CACHE)
        cache.mkdir(parents=True, exist_ok=True)
        with _local(cache, "setup.lock").open("a+b") as lock:
            if not winproc.try_lock(lock.fileno(), exclusive=True):
                raise SystemExit(f"Another Qwen4 setup is running for {data_dir}.")
            if mix33:
                _obtain(MIX33_GGUF, _local(data_dir, MIX33_GGUF.name), cache, remember=True,
                        missing_hint=_mix33_hint(data_dir))
            archive = _local(data_dir, package.name)
            if not archive.is_file():
                archive = _local(cache, package.name)
            selector = "qwen4-35b-a3b-abliterated-mix-33g" if mix33 else "qwen4-35b-a3b"
            if dmtp:
                from qwen4_dmtp_setup import prepare_python

                selector += " --drafting dmtp"
                runtime = _local(data_dir, "strata-native")
                worker = _local(runtime, "dmtp")
                worker.mkdir(parents=True, exist_ok=True)
                prepare_python(runtime)
                for asset in DMTP_FILES:
                    destination = _local(worker, asset.name)
                    tested = data_dir / "DMTP-test" / "draft" / asset.name
                    if (not destination.exists() and tested.is_file() and tested.stat().st_size == asset.size
                            and transfer.sha256_file(tested) == asset.sha256):
                        try:
                            os.link(tested, destination)
                        except OSError:
                            pass  # An SSD without hard links still supports the pinned download.
                    _obtain(asset, destination, cache, remember=True, selector=selector)
            elif mtp:
                selector += " --drafting mtp"
            _obtain(package, archive, cache, selector=selector)
            _install_package(archive, data_dir, cache, tag)
            if mix33:
                return
            for asset in models:
                _obtain(asset, _local(data_dir, asset.name), cache, remember=True, selector=selector)
    except (OSError, ValueError, acquisition.AcquisitionRefused, transfer.TransferError, zipfile.BadZipFile) as error:
        raise SystemExit(f"Could not set up Qwen4 in {data_dir}: {error}") from None
