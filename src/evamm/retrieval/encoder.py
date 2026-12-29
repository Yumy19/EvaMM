"""Local Qwen3-VL encoding for documents, queries and sampled frames."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from .config import (
    EMBEDDING_DIM,
    EMBEDDING_INSTRUCTION,
    RETRIEVAL_BATCH_SIZE,
)


class LocalQwenVLEmbedder:
    def __init__(
        self,
        model_name_or_path,
        *,
        instruction=EMBEDDING_INSTRUCTION,
        dimensions=EMBEDDING_DIM,
        device="cuda:0",
        max_length=8192,
        max_pixels=262144,
        batch_size=RETRIEVAL_BATCH_SIZE,
        image_max_side=None,
    ):
        import torch
        from transformers import AutoProcessor, Qwen3VLModel

        self.torch = torch
        self.model_name_or_path = str(model_name_or_path)
        self.instruction = instruction
        self.dimensions = dimensions
        self.max_length = max_length
        self.max_pixels = None if image_max_side is not None else max_pixels
        self.image_max_side = image_max_side
        if image_max_side is not None and image_max_side < 32:
            raise ValueError("image_max_side must be at least 32")
        self.batch_size = batch_size
        self.processor = AutoProcessor.from_pretrained(model_name_or_path, padding_side="right")
        self.model, loading = Qwen3VLModel.from_pretrained(
            model_name_or_path,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            output_loading_info=True,
        )
        if loading["missing_keys"] or loading["unexpected_keys"] or loading["mismatched_keys"]:
            raise ValueError(f"VL embedding checkpoint did not load exactly: {loading}")
        if not 0 < dimensions <= self.model.config.text_config.hidden_size:
            raise ValueError("dimensions exceed the checkpoint embedding size")
        self.model.to(device).eval()

    def _encode(self, items, *, batch_size=None):
        if batch_size is None:
            batch_size = self.batch_size
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        result = []
        for offset in range(0, len(items), batch_size):
            batch = items[offset : offset + batch_size]
            conversations = []
            images = []
            for item in batch:
                content = []
                if "image" in item:
                    picture = item["image"].convert("RGB")
                    if self.image_max_side is not None:
                        from PIL import Image

                        factor = (
                            self.processor.image_processor.patch_size
                            * self.processor.image_processor.merge_size
                        )
                        picture.thumbnail(
                            (self.image_max_side, self.image_max_side), Image.Resampling.LANCZOS
                        )
                        # The vision patch grid requires both sides to be multiples of factor.
                        limit = self.image_max_side // factor * factor
                        shape = tuple(
                            min(limit, max(factor, round(side / factor) * factor))
                            for side in picture.size
                        )
                        picture = picture.resize(shape, Image.Resampling.LANCZOS)
                    images.append(picture)
                    content.append({"type": "image"})
                if "text" in item:
                    content.append({"type": "text", "text": item["text"]})
                conversations.append(
                    [
                        {
                            "role": "system",
                            "content": [
                                {
                                    "type": "text",
                                    "text": item.get("instruction", "Represent the user's input."),
                                }
                            ],
                        },
                        {"role": "user", "content": content},
                    ]
                )
            texts = self.processor.apply_chat_template(
                conversations, tokenize=False, add_generation_prompt=True
            )
            inputs = self.processor(
                text=texts,
                images=images or None,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
                images_kwargs=(
                    {"do_resize": False}
                    if self.image_max_side is not None
                    else {"size": {"shortest_edge": 4096, "longest_edge": self.max_pixels}}
                ),
            )
            if images:
                grid = inputs["image_grid_thw"]
                patch_size = self.processor.image_processor.patch_size
                if self.image_max_side is not None and (
                    grid[:, 1:].max() * patch_size > self.image_max_side
                ):
                    raise ValueError("processor exceeded the configured longest image side")
                if (
                    self.max_pixels is not None
                    and (grid[:, 1] * grid[:, 2] * patch_size**2 > self.max_pixels).any()
                ):
                    raise ValueError("processor exceeded the configured image pixel limit")
            inputs = inputs.to(self.model.device)
            with self.torch.inference_mode():
                output = self.model(**inputs, use_cache=False).last_hidden_state
                mask = inputs["attention_mask"]
                last = mask.shape[1] - mask.flip(1).argmax(1) - 1
                vector = output[
                    self.torch.arange(len(batch), device=output.device), last, : self.dimensions
                ].float()
                vector = self.torch.nn.functional.normalize(vector, dim=-1)
            result.append(vector.cpu().numpy())
            del output, inputs, vector
        values = (
            np.concatenate(result) if result else np.empty((0, self.dimensions), dtype=np.float32)
        )
        if not np.isfinite(values).all() or (
            len(values) and not np.allclose(np.linalg.norm(values, axis=1), 1, atol=1e-4)
        ):
            raise ValueError("invalid VL embedding vectors")
        return values

    def encode_documents(self, texts, *, batch_size=None):
        return self._encode([{"text": text} for text in texts], batch_size=batch_size).tolist()

    def encode_queries(self, texts, *, batch_size=None, instruction=None):
        return self._encode(
            [{"text": text, "instruction": instruction or self.instruction} for text in texts],
            batch_size=batch_size,
        ).tolist()

    def encode_images(self, images, *, batch_size=None):
        return self._encode([{"image": image} for image in images], batch_size=batch_size)

    def encode_text(self, text):
        return self._encode(
            [{"text": text, "instruction": "Retrieve images that match the query."}]
        )[0]

    def signature(self):
        model = Path(self.model_name_or_path)
        revision = getattr(self.model.config, "_commit_hash", None)
        if not model.is_dir():
            from huggingface_hub import try_to_load_from_cache

            cached_config = try_to_load_from_cache(
                self.model_name_or_path,
                "config.json",
                revision=revision,
            )
            if isinstance(cached_config, str):
                model = Path(cached_config).parent
        return {
            **({"image_max_side": self.image_max_side} if self.image_max_side is not None else {}),
            "model_id": self.model_name_or_path,
            "backend": "qwen3_vl_frame_index",
            "dimensions": self.dimensions,
            "max_pixels": self.max_pixels,
            "max_length": self.max_length,
            "pooling": "last_token",
            "normalized": True,
            "resolved_revision": revision,
            "model_config": self.model.config.to_dict(),
            "processor_class": type(self.processor).__name__,
            "weight_files": [
                {"name": p.name, "size": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns}
                for p in sorted(model.glob("*.safetensors"))
            ],
            "configs": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (
                    model / name
                    for name in (
                        "config.json",
                        "preprocessor_config.json",
                        "chat_template.jinja",
                        "tokenizer.json",
                        "tokenizer_config.json",
                    )
                )
                if p.is_file()
            },
        }
