import sys
import types
from unittest.mock import MagicMock, patch

import pytest


def _fake_module(name: str, **attrs) -> types.ModuleType:
    m = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(m, k, v)
    return m


def test_genomic_benchmarks_download_calls_pkg(tmp_path, monkeypatch):
    from evaluators.genomic_benchmarks import download as mod

    fake_dl = MagicMock()
    fake_pkg = _fake_module("genomic_benchmarks")
    fake_loc2seq = _fake_module("genomic_benchmarks.loc2seq", download_dataset=fake_dl)
    monkeypatch.setitem(sys.modules, "genomic_benchmarks", fake_pkg)
    monkeypatch.setitem(sys.modules, "genomic_benchmarks.loc2seq", fake_loc2seq)
    mod.download(tmp_path)
    assert fake_dl.call_count == len(mod.DATASETS)


def test_genomic_benchmarks_download_missing_pkg_raises(tmp_path, monkeypatch):
    from evaluators.genomic_benchmarks import download as mod

    monkeypatch.setitem(sys.modules, "genomic_benchmarks", None)
    monkeypatch.setitem(sys.modules, "genomic_benchmarks.loc2seq", None)
    with pytest.raises(RuntimeError, match="genomic-benchmarks"):
        mod.download(tmp_path)


def test_dart_eval_download_skips_repo_clone_if_present(tmp_path, monkeypatch):
    from evaluators.dart_eval import download as mod

    repo = tmp_path / "repo"
    repo.mkdir()
    (tmp_path / ".synapse.synced").write_text("done\n")  # short-circuit synapse too
    monkeypatch.setenv("SYNAPSE_AUTH_TOKEN", "fake")
    with patch("evaluators.dart_eval.download.subprocess.run") as run:
        out = mod.download(tmp_path)
    run.assert_not_called()
    assert out == tmp_path


_SYN_FOLDER = "org.sagebionetworks.repo.model.Folder"
_SYN_FILE = "org.sagebionetworks.repo.model.FileEntity"


def _fake_synapse(monkeypatch, tree: dict[str, list[dict]]):
    """Install a fake `synapseclient` whose `getChildren` walks `tree`."""
    fake_syn = MagicMock()
    fake_syn.getChildren.side_effect = lambda parent, includeTypes=None: iter(tree.get(parent, []))
    fake_synmod = _fake_module("synapseclient")
    fake_synmod.Synapse = MagicMock(return_value=fake_syn)
    monkeypatch.setitem(sys.modules, "synapseclient", fake_synmod)
    return fake_syn


def test_dart_eval_download_clones_and_syncs_source_only(tmp_path, monkeypatch):
    from evaluators.dart_eval import download as mod

    monkeypatch.setenv("SYNAPSE_AUTH_TOKEN", "fake")
    tree = {
        mod.SYNAPSE_PROJECT: [
            {"name": "refs", "id": "syn_refs", "type": _SYN_FOLDER},
            {"name": "task_1_ccre", "id": "syn_t1", "type": _SYN_FOLDER},
            {"name": "task_3_peak_classification", "id": "syn_t3", "type": _SYN_FOLDER},
            {"name": "supervised_model_outputs", "id": "syn_sup", "type": _SYN_FOLDER},  # junk
        ],
        "syn_refs": [{"name": "GRCh38.fasta", "id": "syn_fa", "type": _SYN_FILE}],
        "syn_t1": [
            {"name": "input_data", "id": "syn_in1", "type": _SYN_FOLDER},
            {"name": "embeddings", "id": "syn_emb1", "type": _SYN_FOLDER},  # baseline artefacts
            {"name": "data.h5", "id": "syn_h5", "type": _SYN_FILE},  # loose packaged file
        ],
        "syn_in1": [{"name": "ENCFF420VPZ.bed", "id": "syn_bed", "type": _SYN_FILE}],
        "syn_emb1": [{"name": "dnabert2.h5", "id": "syn_dnabert", "type": _SYN_FILE}],
        "syn_t3": [
            {"name": "input_data", "id": "syn_in3", "type": _SYN_FOLDER},
            {"name": "processed_inputs", "id": "syn_proc3", "type": _SYN_FOLDER},  # homer crap
            {"name": "clustering", "id": "syn_clust3", "type": _SYN_FOLDER},
        ],
        "syn_in3": [{"name": "atac.bed", "id": "syn_atac", "type": _SYN_FILE}],
        "syn_proc3": [{"name": "homer", "id": "syn_homer", "type": _SYN_FOLDER}],
        "syn_homer": [{"name": "known90.motif", "id": "syn_motif", "type": _SYN_FILE}],
    }
    fake_syn = _fake_synapse(monkeypatch, tree)
    with patch("evaluators.dart_eval.download.subprocess.run") as run:
        out = mod.download(tmp_path)
    run.assert_called_once()
    assert run.call_args.args[0][:3] == ["git", "clone", "--depth"]
    fake_syn.login.assert_called_once_with(authToken="fake")
    got = {c.args[0] for c in fake_syn.get.call_args_list}
    assert got == {"syn_fa", "syn_bed", "syn_h5", "syn_atac"}  # refs + task_*/input_data + loose
    assert {"syn_dnabert", "syn_motif"}.isdisjoint(got)  # embeddings + processed/homer skipped
    walked = {c.args[0] for c in fake_syn.getChildren.call_args_list}
    assert {"syn_emb1", "syn_proc3", "syn_homer", "syn_sup"}.isdisjoint(walked)  # never recursed
    assert (tmp_path / ".synapse.synced").exists()
    assert not (tmp_path / ".synapse.synced.full").exists()
    assert out == tmp_path


def test_dart_eval_download_full_mirrors_everything(tmp_path, monkeypatch):
    from evaluators.dart_eval import download as mod

    monkeypatch.setenv("SYNAPSE_AUTH_TOKEN", "fake")
    fake_syn = _fake_synapse(monkeypatch, {})
    fake_sync = MagicMock()
    monkeypatch.setitem(
        sys.modules, "synapseutils", _fake_module("synapseutils", syncFromSynapse=fake_sync)
    )
    with patch("evaluators.dart_eval.download.subprocess.run"):
        mod.download(tmp_path, full=True)
    fake_sync.assert_called_once()
    fake_syn.getChildren.assert_not_called()
    assert (tmp_path / ".synapse.synced.full").exists()


def test_dart_eval_download_missing_synapse_token_raises(tmp_path, monkeypatch):
    from evaluators.dart_eval import download as mod

    (tmp_path / "repo").mkdir()  # short-circuit clone
    monkeypatch.delenv("SYNAPSE_AUTH_TOKEN", raising=False)
    # Block .env files from being loaded by load_env().
    monkeypatch.setattr(mod, "load_env", lambda: None)
    with pytest.raises(RuntimeError, match="SYNAPSE_AUTH_TOKEN"):
        mod.download(tmp_path)


def test_dart_eval_skip_synced_when_marker_present(tmp_path, monkeypatch):
    from evaluators.dart_eval import download as mod

    (tmp_path / "repo").mkdir()
    (tmp_path / ".synapse.synced").write_text("done\n")
    monkeypatch.setenv("SYNAPSE_AUTH_TOKEN", "fake")
    out = mod.download(tmp_path)
    assert out == tmp_path


_BEND_SHARE = "f6hdp1zTzh"


def _bend_html(*entries: tuple[str, str]) -> str:
    parts = []
    for kind, name in entries:
        if kind == "file":
            parts.append(
                f'<a class="leftpad fileicon ext_" title="open" '
                f'href="/share_redirect/{_BEND_SHARE}/{name}">{name}</a>'
            )
        else:
            parts.append(
                f'<a class="leftpad directoryicon " title="{name}  - Workgroup sub directory" '
                f'href="ls.py?share_id={_BEND_SHARE}&current_dir={name}&flags=f">{name}</a>'
            )
    return "<html>" + "\n".join(parts) + "</html>"


_BEND_LISTINGS = {
    ".": _bend_html(("file", "LICENSE"), ("dir", "data"), ("dir", "pretrained_models")),
    "data": _bend_html(
        ("file", "data/gene_finding.bed"),
        ("file", "data/emb.tar.gz"),
        ("dir", "data/genomes"),
    ),
    "data/genomes": _bend_html(("file", "data/genomes/GRCh38.fa")),
    "pretrained_models": _bend_html(("file", "pretrained_models/convnet/pytorch_model.bin")),
}
_BEND_FILES = {
    "LICENSE": b"LICENSE",
    "data/gene_finding.bed": b"bed-rows",
    "data/genomes/GRCh38.fa": b">chr1\nACGT",
    "data/emb.tar.gz": b"EMB-BUNDLE",
    "pretrained_models/convnet/pytorch_model.bin": b"WEIGHTS",
}


class _FakeGet:
    def __init__(self, text: str) -> None:
        self.text = text

    def raise_for_status(self) -> None:
        pass


class _FakeStream:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def raise_for_status(self) -> None:
        pass

    def iter_bytes(self, n: int):
        for i in range(0, len(self._body), n):
            yield self._body[i : i + n]

    def __enter__(self) -> "_FakeStream":
        return self

    def __exit__(self, *_a: object) -> None:
        pass


def _bend_fake_http(monkeypatch) -> list[str]:
    requested: list[str] = []

    def _get(url, *_a, **_k):
        requested.append(url)
        for current_dir, body in _BEND_LISTINGS.items():
            if f"current_dir={current_dir}&" in url:
                return _FakeGet(body)
        raise AssertionError(f"unexpected listing url: {url}")

    def _stream(_method, url, *_a, **_k):
        requested.append(url)
        for rel, body in _BEND_FILES.items():
            if url.endswith(f"/share_redirect/{_BEND_SHARE}/{rel}"):
                return _FakeStream(body)
        raise AssertionError(f"unexpected download url: {url}")

    monkeypatch.setattr("evaluators.bend.download.httpx.get", _get)
    monkeypatch.setattr("evaluators.bend.download.httpx.stream", _stream)
    return requested


def test_bend_download_skips_if_present(tmp_path):
    from evaluators.bend import download as mod

    (tmp_path / "repo").mkdir()
    (tmp_path / ".bend_data.synced").write_text("done\n")
    with (
        patch("evaluators.bend.download.httpx.get") as get,
        patch("evaluators.bend.download.subprocess.run") as run,
    ):
        assert mod.download(tmp_path) == tmp_path
    get.assert_not_called()
    run.assert_not_called()


def test_bend_download_source_only(tmp_path, monkeypatch):
    from evaluators.bend import download as mod

    requested = _bend_fake_http(monkeypatch)
    with patch("evaluators.bend.download.subprocess.run") as run:
        out = mod.download(tmp_path)
    run.assert_called_once()
    assert run.call_args.args[0][:3] == ["git", "clone", "--depth"]
    assert (tmp_path / "LICENSE").read_bytes() == b"LICENSE"
    assert (tmp_path / "data" / "gene_finding.bed").read_bytes() == b"bed-rows"
    assert (tmp_path / "data" / "genomes" / "GRCh38.fa").exists()
    assert not (tmp_path / "data" / "emb.tar.gz").exists()  # embedding bundle skipped
    assert not (tmp_path / "pretrained_models").exists()  # baseline checkpoints skipped
    assert not any("pretrained_models" in u for u in requested)  # never even listed
    assert not list(tmp_path.rglob("*.partial"))
    assert (tmp_path / ".bend_data.synced").exists()
    assert not (tmp_path / ".bend_data.synced.full").exists()
    assert out == tmp_path


def test_bend_download_full_pulls_everything(tmp_path, monkeypatch):
    from evaluators.bend import download as mod

    _bend_fake_http(monkeypatch)
    with patch("evaluators.bend.download.subprocess.run"):
        mod.download(tmp_path, full=True)
    assert (tmp_path / "data" / "emb.tar.gz").read_bytes() == b"EMB-BUNDLE"
    assert (
        tmp_path / "pretrained_models" / "convnet" / "pytorch_model.bin"
    ).read_bytes() == b"WEIGHTS"
    assert (tmp_path / ".bend_data.synced.full").exists()


def test_bend_download_resumes_existing_files(tmp_path, monkeypatch):
    from evaluators.bend import download as mod

    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "gene_finding.bed").write_bytes(b"already-here")
    requested = _bend_fake_http(monkeypatch)
    with patch("evaluators.bend.download.subprocess.run"):
        mod.download(tmp_path)
    assert (
        tmp_path / "data" / "gene_finding.bed"
    ).read_bytes() == b"already-here"  # not re-fetched
    assert not any(u.endswith("data/gene_finding.bed") for u in requested)


def test_nt_benchmarks_download_calls_load_dataset(tmp_path, monkeypatch):
    from evaluators.nt_benchmarks import download as mod

    fake_load = MagicMock()
    fake_pkg = _fake_module("datasets", load_dataset=fake_load)
    monkeypatch.setitem(sys.modules, "datasets", fake_pkg)
    mod.download(tmp_path)
    fake_load.assert_called_once()
    assert (tmp_path / ".downloaded.revised").exists()


def test_nt_benchmarks_download_skips_when_marker_present(tmp_path, monkeypatch):
    from evaluators.nt_benchmarks import download as mod

    (tmp_path / ".downloaded.revised").write_text("done\n")
    fake_load = MagicMock()
    fake_pkg = _fake_module("datasets", load_dataset=fake_load)
    monkeypatch.setitem(sys.modules, "datasets", fake_pkg)
    mod.download(tmp_path)
    fake_load.assert_not_called()


def test_nt_benchmarks_download_force_redownloads(tmp_path, monkeypatch):
    from evaluators.nt_benchmarks import download as mod

    (tmp_path / ".downloaded.revised").write_text("done\n")
    fake_load = MagicMock()
    fake_pkg = _fake_module("datasets", load_dataset=fake_load)
    monkeypatch.setitem(sys.modules, "datasets", fake_pkg)
    mod.download(tmp_path, force=True)
    fake_load.assert_called_once()


def test_nt_benchmarks_download_missing_pkg_raises(tmp_path, monkeypatch):
    from evaluators.nt_benchmarks import download as mod

    monkeypatch.setitem(sys.modules, "datasets", None)
    with pytest.raises(RuntimeError, match="datasets"):
        mod.download(tmp_path)
