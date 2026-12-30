"""Resolve local or Hub WebNN models for the examples."""

from pathlib import Path

from webnn import Hub


def model_directory(model_id, force=False):
    directory = Path(model_id).expanduser()
    if directory.is_dir():
        return directory
    files = Hub().download_model(model_id, force=force)
    return Path(files["graph"]).parent


def max_shape(descriptor):
    return [d["maxSize"] if isinstance(d, dict) else d for d in descriptor["shape"]]
