"""Exercise the Qwen4 installer with a tiny local release and GGUF stand-in."""

import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path
from unittest.mock import Mock

import pytest


@pytest.fixture
def profile(monkeypatch):
    tools = Path(__file__).resolve().parents[3] / "tools"
    monkeypatch.syspath_prepend(str(tools))
    import qwen4_setup

    return qwen4_setup


@pytest.fixture
def local_release(profile, tmp_path, monkeypatch):
    source = tmp_path / "publisher"
    source.mkdir()
    package = source / "release.zip"
    with zipfile.ZipFile(package, "w") as archive:
        archive.writestr("README.md", b"profile documentation")
        archive.writestr("strata-native/start.py", b"release launcher")
    model = source / "target.gguf"
    model.write_bytes(b"example model")

    def asset(path):
        return profile.Asset(path.resolve().as_posix(), path.stat().st_size,
                             hashlib.sha256(path.read_bytes()).hexdigest())

    monkeypatch.setattr(profile, "PACKAGE", asset(package))
    monkeypatch.setattr(profile, "MODELS", (asset(model),))
    monkeypatch.setattr(profile.winproc, "try_lock", lambda fd, exclusive: True)
    return model


def test_cli_plan_leaves_model_directory_absent(profile, monkeypatch, tmp_path, capsys):
    import agent_setup
    from strata_control import ryzen_policy

    models = tmp_path / "models"
    monkeypatch.setattr(agent_setup, "WINDOWS", True)
    monkeypatch.setattr(agent_setup.platform, "machine", lambda: "AMD64")
    monkeypatch.setattr(agent_setup, "is_ssd", lambda folder: True)
    monkeypatch.setattr(ryzen_policy, "host_hardware_problem", lambda: None)
    monkeypatch.setattr(profile, "install", lambda *_: pytest.fail("plan attempted installation"))
    monkeypatch.setattr(agent_setup, "start_qwen4", lambda *_: pytest.fail("plan attempted launch"))
    monkeypatch.setattr(sys, "argv", ["agent_setup.py", "--model", "qwen4-35b-a3b",
                                     "--plan", "--data-dir", str(models)])
    agent_setup.main()
    summary = capsys.readouterr().out
    assert "1048576" in summary
    for artifact in (profile.PACKAGE, *profile.MODELS):
        assert artifact.name in summary
    assert not models.exists()


def test_installer_reuses_local_gguf_and_preserves_user_readme(profile, local_release, tmp_path):
    models = tmp_path / "models"
    models.mkdir()
    readme = models / "README.md"
    readme.write_bytes(b"my model notes")
    existing = models / local_release.name
    local_release.rename(existing)
    original_mtime = existing.stat().st_mtime_ns

    profile.install(models)
    profile.install(models)

    assert readme.read_bytes() == b"my model notes"
    assert (models / "Qwen4-README.md").read_bytes() == b"profile documentation"
    assert (models / "strata-native/start.py").read_bytes() == b"release launcher"
    assert existing.read_bytes() == b"example model"
    assert existing.stat().st_mtime_ns == original_mtime


def test_rejects_modified_launcher_before_extracting_other_files(profile, local_release, tmp_path):
    models = tmp_path / "models"
    launcher = models / "strata-native" / "start.py"
    launcher.parent.mkdir(parents=True)
    launcher.write_bytes(b"custom launcher!")

    with pytest.raises(SystemExit, match="start.py"):
        profile.install(models)

    assert launcher.read_bytes() == b"custom launcher!"
    assert not (models / "Qwen4-README.md").exists()
    assert not (models / local_release.name).exists()


def test_retry_after_same_size_hash_mismatch(profile, local_release, tmp_path):
    models = tmp_path / "models"
    models.mkdir()
    wrong = models / local_release.name
    wrong.write_bytes(b"x" * local_release.stat().st_size)
    with pytest.raises(SystemExit, match="SHA-256"):
        profile.install(models)
    assert wrong.read_bytes() == b"x" * local_release.stat().st_size

    wrong.rename(models / "my-original.gguf")
    profile.install(models)
    assert wrong.read_bytes() == local_release.read_bytes()
    assert (models / "my-original.gguf").read_bytes() == b"x" * local_release.stat().st_size


def model_listing(context):
    return {"data": [{"id": "qwen4-35b-a3b-ud-q4_k_m", "context_length": context,
                      "status": {"value": "loaded"}}]}


@pytest.fixture
def launcher(profile, monkeypatch, tmp_path):
    import agent_setup

    client = Mock()
    monkeypatch.setattr(agent_setup.urllib.request, "build_opener", lambda *_: client)
    spawn = Mock()
    monkeypatch.setattr(agent_setup.subprocess, "Popen", spawn)
    monkeypatch.setattr(agent_setup.subprocess, "CREATE_NO_WINDOW", 0, raising=False)
    (tmp_path / "strata-native").mkdir()

    def replies(*documents):
        client.open.side_effect = [io.BytesIO(json.dumps(document).encode()) for document in documents]

    return agent_setup, client, spawn, replies


def test_busy_matching_server_receives_no_chat_or_launch(launcher, tmp_path):
    setup, client, spawn, replies = launcher
    base = "http://127.0.0.1:9123"
    replies(model_listing(1048576), {"busy": True})

    setup.start_qwen4(tmp_path, 9123, 1048576)

    assert [call.args[0] for call in client.open.call_args_list] == [base + "/v1/models", base + "/status"]
    spawn.assert_not_called()


def test_fresh_launch_checks_one_chat_completion(launcher, tmp_path):
    setup, client, spawn, replies = launcher
    base = "http://127.0.0.1:9123"
    replies({"data": []}, model_listing(262144), {"choices": [{"message": {"content": "OK"}}]})
    spawn.return_value.poll.return_value = None

    setup.start_qwen4(tmp_path, 9123, 262144)

    spawn.assert_called_once()
    assert spawn.call_args.args[0][-4:] == ["--port", "9123", "--context", "256k"]
    first, second, completion = [call.args[0] for call in client.open.call_args_list]
    assert first == second == base + "/v1/models"
    assert completion.full_url == base + "/v1/chat/completions"
    assert completion.get_method() == "POST"
    assert json.loads(completion.data)["model"] == setup.QWEN4_MODEL


def test_wrong_context_cannot_satisfy_launch_check(launcher, tmp_path):
    setup, client, spawn, replies = launcher
    replies(model_listing(262144), model_listing(262144))
    spawn.return_value.poll.return_value = 0

    with pytest.raises(SystemExit, match="requested model and context"):
        setup.start_qwen4(tmp_path, 9123, 1048576)

    assert [call.args[0] for call in client.open.call_args_list] == ["http://127.0.0.1:9123/v1/models"] * 2


def test_standard_mtp_reuses_only_its_target_shards_and_selects_its_own_runtime(
        profile, local_release, tmp_path, monkeypatch, capsys):
    folder = tmp_path / "model"
    monkeypatch.setattr(profile, "MTP_PACKAGE", profile.PACKAGE)
    monkeypatch.setattr(profile, "TARGET_SHARDS", profile.MODELS)
    # A DFlash2 download would try to read an unavailable external file.
    monkeypatch.setattr(profile, "MODELS", (*profile.MODELS, profile.Asset("missing/DFlash2.gguf", 100, "")))
    profile.plan(folder, mtp=True)
    plan = capsys.readouterr().out
    assert "embedded MTP" in plan and "DFlash2.gguf" not in plan
    assert not folder.exists()
    profile.install(folder, mtp=True)
    assert (folder / local_release.name).read_bytes() == local_release.read_bytes()
    assert not (folder / "DFlash2.gguf").exists()


def test_standard_drafting_is_sticky_for_the_same_model_only(profile, tmp_path):
    assert profile.standard_drafting(tmp_path, None) == "dflash2"
    assert profile.standard_drafting(tmp_path, "mtp") == "mtp"
    path = tmp_path / "strata-native" / "server.template.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"model_name": "other", "drafting": "mtp"}))
    assert profile.standard_drafting(tmp_path, None) == "dflash2"
    path.write_text(json.dumps({"model_name": "qwen4-35b-a3b-ud-q4_k_m", "drafting": "mtp"}))
    assert profile.standard_drafting(tmp_path, None) == "mtp"
    with pytest.raises(SystemExit, match="separate --data-dir"):
        profile.standard_drafting(tmp_path, "dflash2")


def test_standard_mtp_refuses_to_reuse_live_dflash2(launcher, tmp_path):
    setup, client, spawn, replies = launcher
    replies(model_listing(1048576), {"engine": {"drafting": "dflash2"}})
    with pytest.raises(SystemExit, match="requested mtp"):
        setup.start_qwen4(tmp_path, 9123, 1048576, setup.QWEN4_MODEL, "mtp")
    assert [call.args[0] for call in client.open.call_args_list] == [
        "http://127.0.0.1:9123/v1/models", "http://127.0.0.1:9123/metrics"]
    spawn.assert_not_called()


def test_dmtp_uses_pinned_worker_weights_and_preserves_profile_choice(profile, local_release, tmp_path, monkeypatch):
    import qwen4_dmtp_setup

    models = tmp_path / "dmtp-model"
    original = models / "DMTP-test" / "draft" / "model.safetensors"
    original.parent.mkdir(parents=True)
    original.write_bytes(b"test model weights")
    asset = profile.Asset("https://example.invalid/model.safetensors", original.stat().st_size,
                          hashlib.sha256(original.read_bytes()).hexdigest())
    monkeypatch.setattr(profile, "DMTP_FILES", (asset,))
    monkeypatch.setattr(profile, "DMTP_PACKAGE", profile.PACKAGE)
    monkeypatch.setattr(profile, "TARGET_SHARDS", profile.MODELS)
    monkeypatch.setattr(qwen4_dmtp_setup, "prepare_python", lambda runtime: None)
    assert profile.standard_drafting(models, "dmtp") == "dmtp"
    profile.install(models, dmtp=True)
    assert (models / "strata-native/dmtp/model.safetensors").read_bytes() == original.read_bytes()
    template = models / "strata-native/server.template.json"
    template.write_text(json.dumps({"model_name": "qwen4-35b-a3b-ud-q4_k_m", "drafting": "dmtp"}))
    profile.install(models, dmtp=True)
    assert profile.standard_drafting(models, None) == "dmtp"


def test_mix33_plan_and_missing_weight_do_not_acquire(profile, monkeypatch, tmp_path, capsys):
    import agent_setup
    from strata_control import ryzen_policy

    models = tmp_path / "mix33"
    monkeypatch.setattr(agent_setup, "WINDOWS", True)
    monkeypatch.setattr(agent_setup.platform, "machine", lambda: "AMD64")
    monkeypatch.setattr(ryzen_policy, "host_hardware_problem", lambda: None)
    monkeypatch.setattr(agent_setup, "is_ssd", lambda _: True)
    monkeypatch.setattr(profile.transfer, "download", lambda *a, **kw: pytest.fail("unexpected download"))
    argv = ["agent_setup.py", "--model", agent_setup.MIX33_MODEL, "--data-dir", str(models)]
    monkeypatch.setattr(sys, "argv", [*argv, "--plan"])
    agent_setup.main()
    plan = capsys.readouterr().out
    assert "1048576" in plan and "embedded MTP" in plan
    assert profile.MIX33_GGUF.name in plan and profile.MIX33_PACKAGE.name in plan
    assert "DFlash2" not in plan and not models.exists()
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit, match=profile.MIX33_PUBLISHER):
        agent_setup.main()
    assert not models.exists()


def test_mix33_verifies_supplied_gguf_before_runtime_and_preserves_logs(profile, local_release, tmp_path, monkeypatch):
    models = tmp_path / "mix33"
    logs = models / "strata-native" / "logs"
    logs.mkdir(parents=True)
    log = logs / "server.log"
    log.write_bytes(b"user history")
    monkeypatch.setattr(profile, "MIX33_PACKAGE", profile.PACKAGE)
    monkeypatch.setattr(profile, "MIX33_GGUF", profile.MODELS[0])
    local_model = models / local_release.name
    local_model.write_bytes(b"x" * profile.MIX33_GGUF.size)
    with pytest.raises(SystemExit, match="SHA-256"):
        profile.install(models, mix33=True)
    assert not (models / "strata-native" / "start.py").exists()
    assert not (models / profile.CACHE / profile.MIX33_PACKAGE.name).exists()

    local_model.write_bytes(local_release.read_bytes())
    local_release.unlink()  # The installer must complete with only the user-supplied weights available.
    profile.install(models, mix33=True)
    profile.install(models, mix33=True)
    assert (models / "strata-native" / "start.py").read_bytes() == b"release launcher"
    assert log.read_bytes() == b"user history"


def test_mix33_chat_check_requires_selected_model_and_context(launcher, tmp_path):
    setup, client, spawn, replies = launcher
    wrong_model = model_listing(1048576)
    wanted = model_listing(1048576)
    wanted["data"][0]["id"] = setup.MIX33_MODEL
    replies(wrong_model, wanted, {"choices": [{"message": {"content": "OK"}}]})
    spawn.return_value.poll.return_value = None
    setup.start_qwen4(tmp_path, 9123, 1048576, setup.MIX33_MODEL)
    spawn.assert_called_once()
    body = json.loads(client.open.call_args_list[-1].args[0].data)
    assert body["model"] == setup.MIX33_MODEL and body["reasoning_effort"] == "none"


@pytest.mark.parametrize("mix33", [False, True], ids=["qwen4", "mix33"])
def test_upgrades_only_the_published_launcher_and_profile_readme(profile, tmp_path, mix33):
    folder = tmp_path / "model"
    folder.mkdir()
    cache = folder / profile.CACHE
    cache.mkdir()
    archive = tmp_path / "updated.zip"
    name = "Start-Qwen4-Abliterated.bat" if mix33 else "Start-Qwen4-Strata.bat"
    tag = profile.MIX33_TAG if mix33 else profile.TAG
    # The v0.1.0 Windows asset used the same exact batch-file bytes for both profiles.
    old_batch = (
        '@echo off\r\nsetlocal\r\ncd /d "%~dp0" || exit /b 1\r\nset "PYTHONUTF8=1"\r\n'
        'py -3 "strata-native\\start.py" %*\r\nset "result=%ERRORLEVEL%"\r\n'
        'if not "%result%"=="0" pause\r\nexit /b %result%\r\n'
    ).encode("ascii")
    (folder / name).write_bytes(old_batch)
    (folder / "README.md").write_bytes(b"personal notes")
    (folder / "Qwen4-README.md").write_bytes(b"customized documentation")
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr(name, b"new Start")
        z.writestr("strata-native/desktop.py", b"desktop helper")
        z.writestr("README.md", b"new profile documentation")

    with pytest.raises(ValueError, match="Qwen4-README"):
        profile._install_package(archive, folder, cache, tag)
    assert (folder / name).read_bytes() == old_batch
    assert not (folder / "strata-native").exists()
    assert (folder / "Qwen4-README.md").read_bytes() == b"customized documentation"

    (folder / "Qwen4-README.md").rename(folder / "my-docs.md")
    profile._install_package(archive, folder, cache, tag)
    profile._install_package(archive, folder, cache, tag)
    assert (folder / name).read_bytes() == b"new Start"
    assert (folder / "strata-native/desktop.py").read_bytes() == b"desktop helper"
    assert (folder / "README.md").read_bytes() == b"personal notes"
    assert (folder / "Qwen4-README.md").read_bytes() == b"new profile documentation"
