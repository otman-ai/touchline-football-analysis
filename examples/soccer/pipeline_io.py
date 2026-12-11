"""Bounded decode prefetch and batched inference for long videos."""

from concurrent.futures import ThreadPoolExecutor
from itertools import islice


def batches(frames, size):
    """Only retain one batch in the decoder and one in the consumer."""
    iterator = iter(frames)

    def read():
        return list(islice(iterator, size))

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="video-decode") as pool:
        pending = pool.submit(read)
        while True:
            batch = pending.result()
            if not batch:
                break
            pending = pool.submit(read)
            yield batch


def predict_batch(model, frames, imgsz, half=False):
    """Reduce batches on CUDA OOM while preserving input order."""
    import torch

    try:
        return model(frames, imgsz=imgsz, half=half, verbose=False)
    except torch.cuda.OutOfMemoryError:
        if len(frames) == 1:
            raise
        torch.cuda.empty_cache()
    middle = len(frames) // 2
    return predict_batch(model, frames[:middle], imgsz, half) + predict_batch(
        model, frames[middle:], imgsz, half
    )
