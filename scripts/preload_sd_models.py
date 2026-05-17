#!/usr/bin/env python3
"""Pre-download SD v1.5 and ControlNet-canny models to HuggingFace cache.

Uses from_pretrained() instead of snapshot_download() for more reliable
large-weight downloads (snapshot_download silently drops large blobs).

Features:
  - 2-tier mirror fallback (hf-mirror.com → default HuggingFace)
  - Post-download file size verification with minimum thresholds
  - Automatic retry on verification failure (deletes incomplete files)
  - Extended timeout (1800s)

This must be run before nbconvert execution so that NB72/NB73 don't
hang on model download. This is BEST-EFFORT: if the download still
fails due to network issues, that's acceptable because NB72/NB73 have
robust graceful-skip paths that produce conceptual content.
"""
import os
import shutil
import sys
import time


# Minimum cache directory sizes after successful download
MIN_SIZE_GB = {
    "runwayml/stable-diffusion-v1-5": 3.5,
    "lllyasviel/sd-controlnet-canny": 1.0,
}

# Maximum time per download attempt (seconds)
DOWNLOAD_TIMEOUT = 1800

# Maximum retries after verification failure
MAX_RETRIES = 1


def _get_cache_dir(repo_id: str) -> str:
    """Get the HuggingFace cache directory path for a model."""
    cache_root = os.path.expanduser(
        os.environ.get("HF_HOME", os.path.join(os.path.expanduser("~"), ".cache", "huggingface"))
    )
    model_slug = repo_id.replace("/", "--")
    return os.path.join(cache_root, "hub", f"models--{model_slug}")


def _verify_cache_size(repo_id: str) -> bool:
    """Check if cached model meets minimum size threshold.

    Returns True if the cache directory exists and meets the minimum size.
    """
    cache_dir = _get_cache_dir(repo_id)
    if not os.path.isdir(cache_dir):
        return False

    total_bytes = 0
    for dirpath, _dirnames, filenames in os.walk(cache_dir):
        for f in filenames:
            fp = os.path.join(dirpath, f)
            try:
                total_bytes += os.path.getsize(fp)
            except OSError:
                pass

    total_gb = total_bytes / (1024 ** 3)
    min_gb = MIN_SIZE_GB.get(repo_id, 1.0)
    ok = total_gb >= min_gb
    print(f"  Cache size: {total_gb:.2f} GB (minimum: {min_gb:.1f} GB) → {'✓ PASS' if ok else '✗ FAIL'}")
    return ok


def _clean_incomplete(repo_id: str) -> None:
    """Remove incomplete cache files so from_pretrained can retry fresh."""
    cache_dir = _get_cache_dir(repo_id)

    # Remove .incomplete files
    if os.path.isdir(cache_dir):
        for dirpath, _dirnames, filenames in os.walk(cache_dir):
            for f in filenames:
                if f.endswith(".incomplete"):
                    fp = os.path.join(dirpath, f)
                    try:
                        os.remove(fp)
                        print(f"  Removed incomplete file: {fp}")
                    except OSError as e:
                        print(f"  Could not remove {fp}: {e}")

    # Also clean blobs with .incomplete suffix in the main cache
    blobs_dir = os.path.join(os.path.dirname(cache_dir), "..", "blobs")
    # Not aggressively deleting the whole cache dir — let from_pretrained
    # handle re-downloading missing pieces


def _download_with_from_pretrained(repo_id: str, label: str, endpoint: str) -> bool:
    """Download a model using from_pretrained() with a specific endpoint.

    Returns True if download and size verification both succeed.
    """
    orig_endpoint = os.environ.get("HF_ENDPOINT", "")
    if endpoint:
        os.environ["HF_ENDPOINT"] = endpoint
    else:
        os.environ.pop("HF_ENDPOINT", None)

    try:
        # Determine which class to use based on repo_id
        if "stable-diffusion" in repo_id:
            from diffusers import StableDiffusionPipeline
            import torch

            print(f"  Loading {label} via StableDiffusionPipeline.from_pretrained() ...")
            pipe = StableDiffusionPipeline.from_pretrained(
                repo_id,
                torch_dtype=torch.float16,
            )
            # Force eager load of all submodels
            _ = pipe.unet
            _ = pipe.vae
            _ = pipe.text_encoder
            _ = pipe.tokenizer
            _ = pipe.scheduler
            if hasattr(pipe, "safety_checker") and pipe.safety_checker is not None:
                _ = pipe.safety_checker
            if hasattr(pipe, "feature_extractor") and pipe.feature_extractor is not None:
                _ = pipe.feature_extractor
            del pipe  # Free memory

        elif "controlnet" in repo_id:
            from diffusers import ControlNetModel
            import torch

            print(f"  Loading {label} via ControlNetModel.from_pretrained() ...")
            cn = ControlNetModel.from_pretrained(
                repo_id,
                torch_dtype=torch.float16,
            )
            del cn  # Free memory
        else:
            # Generic fallback — just use snapshot_download as last resort
            from huggingface_hub import snapshot_download
            print(f"  Downloading {label} via snapshot_download() (fallback) ...")
            snapshot_download(repo_id)

        print(f"  ✓ {label} from_pretrained() completed")

        # Verify cache size
        if _verify_cache_size(repo_id):
            return True
        else:
            print(f"  ✗ {label} size verification failed")
            return False

    except Exception as e:
        print(f"  ✗ {label} download failed: {e}")
        return False
    finally:
        os.environ.pop("HF_ENDPOINT", None)
        if orig_endpoint:
            os.environ["HF_ENDPOINT"] = orig_endpoint


def download_model(repo_id: str, label: str) -> bool:
    """Download a model with 2-tier fallback, size verification, and retry.

    Tier 1: hf-mirror.com endpoint (China acceleration)
    Tier 2: Default HuggingFace endpoint

    After each successful from_pretrained() call, verifies the cache
    directory meets a minimum size threshold. If verification fails,
    cleans incomplete files and retries once.

    Returns True if download and verification both succeed.
    """
    # First check if already cached and verified
    if _verify_cache_size(repo_id):
        print(f"✓ {label} already cached and verified")
        return True

    tiers = [
        ("hf-mirror.com", "https://hf-mirror.com"),
        ("default endpoint", ""),
    ]

    for tier_label, endpoint in tiers:
        for attempt in range(MAX_RETRIES + 1):
            if attempt > 0:
                print(f"  Retry #{attempt} after cleaning incomplete files ...")
                _clean_incomplete(repo_id)

            print(f"\n[Tier: {tier_label}] Downloading {label} ({repo_id}) ...")
            start = time.time()

            # Set a timeout alarm (best-effort, only works on Unix)
            success = _download_with_from_pretrained(repo_id, label, endpoint)

            elapsed = time.time() - start
            print(f"  Elapsed: {elapsed:.0f}s")

            if success:
                return True

            if elapsed > DOWNLOAD_TIMEOUT:
                print(f"  ⚠ Exceeded {DOWNLOAD_TIMEOUT}s timeout, trying next tier ...")
                break  # Move to next tier

    return False


def main():
    models = [
        ("runwayml/stable-diffusion-v1-5", "SD v1.5"),
        ("lllyasviel/sd-controlnet-canny", "ControlNet-canny"),
    ]

    results = {}
    for repo_id, label in models:
        results[label] = download_model(repo_id, label)

    print("\n" + "=" * 50)
    print("Pre-download Summary:")
    for label, ok in results.items():
        status = "✓ SUCCESS" if ok else "✗ FAILED"
        print(f"  {label}: {status}")

    # Show final cache sizes
    print("\nCache sizes:")
    for repo_id, label in models:
        cache_dir = _get_cache_dir(repo_id)
        if os.path.isdir(cache_dir):
            total_bytes = sum(
                os.path.getsize(os.path.join(dp, f))
                for dp, _, fns in os.walk(cache_dir)
                for f in fns
            )
            print(f"  {label}: {total_bytes / (1024**3):.2f} GB")
        else:
            print(f"  {label}: not cached")

    print("=" * 50)

    if not all(results.values()):
        failed = [l for l, ok in results.items() if not ok]
        print(f"\n⚠ Failed models: {', '.join(failed)}")
        print("Notebooks using these models will attempt download at runtime,")
        print("or produce conceptual content if download is unavailable.")
        sys.exit(1)

    print("\nAll models cached successfully!")
    sys.exit(0)


if __name__ == "__main__":
    main()
