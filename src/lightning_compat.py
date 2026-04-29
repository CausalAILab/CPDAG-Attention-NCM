import torch as T


def configure_trainer_gpu_by_index(trainer_kwargs, gpu):
    """Configure Lightning Trainer kwargs for a specific GPU index."""
    if gpu is None:
        return trainer_kwargs

    if not T.cuda.is_available():
        raise RuntimeError(f"GPU {gpu} was requested, but CUDA is not available.")

    trainer_kwargs["accelerator"] = "gpu"
    trainer_kwargs["devices"] = [int(gpu)]
    return trainer_kwargs


def configure_trainer_gpu_by_count(trainer_kwargs, gpu):
    """Configure Lightning Trainer kwargs for a GPU count or CPU fallback."""
    if gpu is None:
        return trainer_kwargs

    gpu = int(gpu)
    if gpu <= 0:
        trainer_kwargs["accelerator"] = "cpu"
        trainer_kwargs["devices"] = 1
        return trainer_kwargs

    if not T.cuda.is_available():
        raise RuntimeError(f"{gpu} GPU(s) requested, but CUDA is not available.")

    trainer_kwargs["accelerator"] = "gpu"
    trainer_kwargs["devices"] = gpu
    return trainer_kwargs
