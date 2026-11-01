"""Bounded CUDA encoding, extracted from the DGX MedSigLIP worker.

Only the caller chooses files and persists vectors. This module never downloads
weights, writes to NAS, starts a service, or updates a vector database.
"""

import json
from itertools import islice
from pathlib import Path

import numpy as np
from PIL import Image

BATCH_SIZES = (1, 2, 4, 8, 16)
DIMENSION = 1152
REVISION = "9cea28a1a1195f665105faa6e8544c112fd960a4"


def batch_signature(batch_size=2, *, revision=REVISION):
    """Record the numerical protocol, including padding and checkpoint revision.

    The revision identifies the supplied local checkpoint, not a download request.
    The caller must verify the checkpoint against its trusted download manifest.
    """
    if type(batch_size) is not int or batch_size not in BATCH_SIZES:
        raise ValueError("batch_size must be one of 1, 2, 4, 8, 16")
    if not isinstance(revision, str) or not revision.strip():
        raise ValueError("An explicit checkpoint revision is required")
    return json.dumps({
        "model": "google/medsiglip-448", "revision": revision,
        "modality": "image", "dimension": DIMENSION, "dtype": "bfloat16",
        "device": "cuda", "batch_size": batch_size,
        "last_batch": "repeat_last_then_discard",
        "preprocess": "RGB; checkpoint AutoImageProcessor(use_fast=False); Transformers/PIL",
        "pooling": "SiglipVisionModel.pooler_output", "normalize": "FP32 L2",
    }, sort_keys=True)


class GPUEncoder:
    """One reusable model, sequential forwards, no CPU fallback.

    Run in a cgroup-v2 container with a finite host memory cap <=16 GiB.
    The CUDA allocator budget is an additional limit, not an OOM guarantee or a
    reservation against other GPU processes. Leave host/GPU headroom separately.
    """

    def __init__(self, model_dir, batch_size=2, *, revision=REVISION):
        self.signature = batch_signature(batch_size, revision=revision)
        self.batch_size = batch_size
        model_dir = Path(model_dir)
        if not model_dir.is_dir():
            raise ValueError("model_dir must be an existing local checkpoint directory")
        cap_file = Path("/sys/fs/cgroup/memory.max")
        if not cap_file.is_file():
            raise RuntimeError("A cgroup-v2 memory limit is required")
        cap = cap_file.read_text().strip()
        if cap == "max" or not 0 < int(cap) <= 16 * 1024**3:
            raise RuntimeError("Set a positive container memory cap <=16 GiB")

        import torch
        from transformers import AutoImageProcessor, SiglipVisionModel

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; refusing silent CPU fallback")
        torch.set_num_threads(4)
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(.05, 3 * 1024**3 / total))
        self.torch = torch
        self.processor = AutoImageProcessor.from_pretrained(
            model_dir, local_files_only=True, use_fast=False,
        )
        self.model, loading = SiglipVisionModel.from_pretrained(
            model_dir, local_files_only=True, dtype=torch.bfloat16,
            output_loading_info=True,
        )
        if any(loading.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")):
            raise RuntimeError("Incomplete vision checkpoint")
        self.model.eval().to("cuda")

    def prepare_batch(self, inputs):
        """Decode paths/streams to RGB; repeat the tail to keep tensor shape fixed."""
        if not 1 <= len(inputs) <= self.batch_size:
            raise ValueError("Input count must be between 1 and configured batch_size")
        images = []
        for source in inputs:
            with Image.open(source) as image:
                images.append(image.convert("RGB"))
        count = len(images)
        images.extend([images[-1]] * (self.batch_size - count))
        pixels = self.processor(images=images, return_tensors="pt")["pixel_values"]
        return pixels, count

    def encode_prepared(self, prepared):
        pixels, count = prepared
        if tuple(pixels.shape) != (self.batch_size, 3, 448, 448):
            raise ValueError("Expected a batch of 448x448 RGB tensors")
        if type(count) is not int or not 1 <= count <= self.batch_size:
            raise ValueError("Invalid unpadded image count")
        pixels = pixels.to("cuda", dtype=self.torch.bfloat16)
        with self.torch.inference_mode():
            vectors = self.model(pixel_values=pixels).pooler_output.float()
            if vectors.shape != (self.batch_size, DIMENSION):
                raise ValueError("Unexpected embedding shape")
            norms = vectors.norm(dim=-1, keepdim=True)
            if not self.torch.isfinite(vectors).all() or (norms <= 1e-12).any():
                raise ValueError("Nonfinite or zero embeddings")
            result = (vectors / norms).cpu().numpy()[:count]
        self.torch.cuda.synchronize()
        if not np.allclose(np.linalg.norm(result, axis=1), 1, atol=1e-4):
            raise ValueError("GPU normalization failed")
        return result

    def encode_batch(self, inputs):
        return self.encode_prepared(self.prepare_batch(inputs))


def encode_batches(encoder, inputs):
    """Yield ordered vector batches without loading the whole input iterator.

    A short final batch produces exactly as many rows as real inputs. Exceptions
    propagate; the caller must not mark a failed batch as persisted.
    """
    batch_signature(encoder.batch_size)
    iterator = iter(inputs)
    while batch := list(islice(iterator, encoder.batch_size)):
        yield encoder.encode_batch(batch)
