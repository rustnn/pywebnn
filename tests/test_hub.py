from pathlib import Path
from urllib.error import HTTPError

import pytest
from webnn import Hub


def test_safetensors_cache(tmp_path, monkeypatch):
    hub = Hub(tmp_path)
    model = "org/model"
    cache = tmp_path / "org--model"
    cache.mkdir()
    for name in ("model.webnn", "model.weights", "manifest.json"):
        (cache / name).write_bytes(b"old")
    assert hub.list_cached_models() == []
    requests = []

    def download(url, path):
        requests.append(url.split("/")[-1])
        Path(path).write_bytes(b"new")

    monkeypatch.setattr("webnn.hub.urlretrieve", download)
    files = hub.download_model(model)
    assert files == {
        "graph": str(cache / "model.webnn"),
        "weights": str(cache / "model.safetensors"),
    }
    assert hub.list_cached_models() == [model]
    assert hub.download_model(model) == files
    expected = ["model.webnn?download=true", "model.safetensors?download=true"]
    assert requests == expected
    hub.download_model(model, force=True)
    assert requests == expected * 2

    def missing_archive(url, path):
        if path.suffix == ".safetensors":
            raise HTTPError(url, 404, "missing archive", {}, None)
        path.write_bytes(b"partial")

    monkeypatch.setattr("webnn.hub.urlretrieve", missing_archive)
    with pytest.raises(RuntimeError, match="model.safetensors"):
        hub.download_model(model, force=True)
    assert all(Path(path).read_bytes() == b"new" for path in files.values())
