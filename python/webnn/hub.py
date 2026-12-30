"""
Simple Hugging Face Hub client for WebNN models.

Downloads WebNN model files (graph and SafeTensors weights) from Hugging Face Hub.
"""

from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.request import urlretrieve


class Hub:
    """Simple client for downloading WebNN models from Hugging Face Hub."""

    def __init__(self, cache_dir=None):
        """
        Initialize Hub client.

        Args:
            cache_dir: Directory to cache downloaded models.
                      Defaults to ~/.cache/webnn
        """
        if cache_dir is None:
            cache_dir = Path.home() / ".cache" / "webnn"
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def download_model(self, model_id, force=False):
        """
        Download a WebNN model from Hugging Face Hub.

        Args:
            model_id: Model identifier (e.g., "owner/model-webnn")
            force: Force re-download even if files exist

        Returns:
            dict with paths to downloaded files:
                - "graph": Path to .webnn file
                - "weights": Path to model.safetensors

        Raises:
            ValueError: If model_id format is invalid
            RuntimeError: If download fails
        """
        if "/" not in model_id:
            raise ValueError(
                f"Invalid model_id format: {model_id}. "
                "Expected format: 'username/model-name'"
            )

        # Create model cache directory
        model_cache = self.cache_dir / model_id.replace("/", "--")
        model_cache.mkdir(parents=True, exist_ok=True)

        files = {
            "graph": model_cache / "model.webnn",
            "weights": model_cache / "model.safetensors",
        }
        # Refresh both files together when upgrading a legacy or incomplete cache.
        if force or not all(path.is_file() for path in files.values()):
            base_url = f"https://huggingface.co/{model_id}/resolve/main"
            with TemporaryDirectory(dir=model_cache) as tmp:
                for path in files.values():
                    url = f"{base_url}/{path.name}?download=true"
                    try:
                        urlretrieve(url, Path(tmp) / path.name)
                    except HTTPError as exc:
                        raise RuntimeError(
                            f"Failed to download {path.name} from {url}: {exc}"
                        ) from exc
                for path in files.values():
                    (Path(tmp) / path.name).replace(path)

        return {key: str(path) for key, path in files.items()}

    def list_cached_models(self):
        """
        List all cached models.

        Returns:
            List of model IDs (e.g., ["owner/model-webnn"])
        """
        if not self.cache_dir.exists():
            return []

        models = []
        for model_dir in self.cache_dir.iterdir():
            if all(
                (model_dir / name).is_file()
                for name in ("model.webnn", "model.safetensors")
            ):
                # Convert back from "username--model" to "username/model"
                model_id = model_dir.name.replace("--", "/")
                models.append(model_id)

        return sorted(models)

    def clear_cache(self, model_id=None):
        """
        Clear cached model files.

        Args:
            model_id: Specific model to clear (clears all if None)
        """
        if model_id is None:
            # Clear entire cache
            import shutil

            if self.cache_dir.exists():
                shutil.rmtree(self.cache_dir)
                print(f"Cleared cache: {self.cache_dir}")
        else:
            # Clear specific model
            model_cache = self.cache_dir / model_id.replace("/", "--")
            if model_cache.exists():
                import shutil

                shutil.rmtree(model_cache)
                print(f"Cleared cache for: {model_id}")
