import torch


def resolve_device(device="auto"):
    """
    Select and validate a PyTorch device.

    Supported devices:
        auto
        cpu
        mps
        cuda
        cuda:0
        cuda:1
        ...
    """

    device = device.strip().lower()

    # Automatically select the best available device
    if device == "auto":
        if torch.cuda.is_available():
            return "cuda:0"

        if torch.backends.mps.is_available():
            return "mps"

        return "cpu"

    # CPU
    if device == "cpu":
        return "cpu"

    # Apple Silicon GPU
    if device == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError(
                "MPS is not available on this machine."
            )

        return "mps"

    # NVIDIA GPU
    if device == "cuda" or device.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is not available on this machine."
            )

        cuda_device = torch.device(device)

        index = (
            cuda_device.index
            if cuda_device.index is not None
            else 0
        )

        if index >= torch.cuda.device_count():
            raise ValueError(
                f"Invalid CUDA device index: {index}"
            )

        return f"cuda:{index}"

    raise ValueError(
        f"Unsupported device: {device}. "
        "Use auto, cpu, mps, cuda or cuda:N."
    )


def synchronize_device(device):
    """
    Synchronize asynchronous GPU operations.
    """

    device = torch.device(device)

    if device.type == "cuda":
        torch.cuda.synchronize(device)

    elif device.type == "mps":
        torch.mps.synchronize()


def clear_device_cache(device):
    """
    Release unused GPU cache.
    """

    device = torch.device(device)

    if device.type == "cuda":
        with torch.cuda.device(device):
            torch.cuda.empty_cache()

    elif device.type == "mps":
        torch.mps.empty_cache()