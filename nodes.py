"""ComfyUI custom nodes for OpenAI GPT Image Flare (gpt-image-2.6-flare, gpt-image-2.5-flare, etc.).

Supports both:
  - openai_direct: OpenAI Images API (/v1/images/generations & /v1/images/edits) via OPENAI_API_KEY
  - comfy_router:  Comfy Router (https://api.comfy.org/v2/models/openai/{model}) via COMFY_API_KEY
"""

from __future__ import annotations

import base64
import io
import json
import os
import uuid
from typing import Any

import numpy as np
import requests
import torch
from PIL import Image

OPENAI_BASE_URL = "https://api.openai.com/v1"
COMFY_ROUTER_OPENAI_BASE = "https://api.comfy.org/v2/models/openai"

FLARE_MODELS = [
    "gpt-image-2.6-flare",
    "gpt-image-2.6-sunburst",
    "gpt-image-2.5-flare",
    "gpt-image-2.5-sunburst",
    "gpt-image-1.5",
    "gpt-image-1",
]

SIZE_PRESETS = [
    "auto",
    "1024x1024",
    "1024x1536",
    "1536x1024",
    "2048x2048",
    "2048x1152",
    "1152x2048",
    "3840x2160",
    "2160x3840",
    "Custom",
]

QUALITIES = ["low", "medium", "high", "xhigh", "max"]
COMPLEXITIES = ["low", "medium", "high"]
BACKGROUNDS = ["auto", "opaque", "transparent"]
MAX_REF_IMAGES = 16


def _resolve_api_key(provider: str, api_key: str) -> str:
    key = (api_key or "").strip()
    if key:
        return key
    if provider == "openai_direct":
        val = os.environ.get("OPENAI_API_KEY", "").strip()
        if val:
            return val
        raise ValueError(
            "OpenAI API key not provided. Pass `api_key` or set OPENAI_API_KEY."
        )
    if provider == "comfy_router":
        val = os.environ.get("COMFY_API_KEY", "").strip()
        if val:
            return val
        raise ValueError(
            "Comfy Router API key not provided. Pass `api_key` or set COMFY_API_KEY."
        )
    raise ValueError(f"Unsupported provider: {provider}")


def _resolve_size(size: str, custom_width: int, custom_height: int) -> str:
    if size != "Custom":
        return size
    w = max(480, min(3840, int(custom_width)))
    h = max(480, min(3840, int(custom_height)))
    if w % 16 != 0 or h % 16 != 0:
        raise ValueError(f"Custom size must be a multiple of 16; got {w}x{h}.")
    return f"{w}x{h}"


def _tensor_to_png_bytes(image_tensor: torch.Tensor) -> bytes:
    arr = image_tensor.detach().cpu().clamp(0.0, 1.0).numpy()
    if arr.ndim == 4:
        arr = arr[0]
    channels = arr.shape[-1]
    if channels == 4:
        arr_u8 = (arr * 255.0).round().astype(np.uint8)
        img = Image.fromarray(arr_u8, mode="RGBA")
    else:
        arr_u8 = (arr[..., :3] * 255.0).round().astype(np.uint8)
        img = Image.fromarray(arr_u8, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _bytes_to_data_url(png_bytes: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")


def _mask_to_rgba_png_bytes(mask: torch.Tensor) -> bytes:
    """Convert ComfyUI MASK [B, H, W] (1=edit) to OpenAI RGBA mask PNG (alpha=0 where edited)."""
    m = mask.detach().cpu().clamp(0.0, 1.0).numpy()
    if m.ndim == 3:
        m = m[0]
    h, w = m.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[..., 3] = ((1.0 - m) * 255.0).round().astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
    return buf.getvalue()


def _markup_to_rgba_png_bytes(markup: torch.Tensor, markup_alpha: torch.Tensor) -> bytes:
    if markup.shape[1:3] != markup_alpha.shape[-2:]:
        raise ValueError(
            f"markup ({tuple(markup.shape[1:3])}) and markup_alpha ({tuple(markup_alpha.shape[-2:])}) must match."
        )
    rgb = markup[0, ..., :3].detach().cpu().clamp(0.0, 1.0).numpy()
    a = markup_alpha.reshape(-1, *markup_alpha.shape[-2:])[0].detach().cpu().clamp(0.0, 1.0).numpy()
    rgba = np.concatenate([rgb, a[..., None]], axis=-1)
    buf = io.BytesIO()
    Image.fromarray((rgba * 255.0).round().astype(np.uint8), mode="RGBA").save(buf, format="PNG")
    return buf.getvalue()


def _decode_response_images(data_items: list[dict[str, Any]]) -> torch.Tensor:
    tensors: list[torch.Tensor] = []
    for item in data_items:
        raw: bytes | None = None
        if item.get("b64_json"):
            raw = base64.b64decode(item["b64_json"])
        elif item.get("url"):
            dl = requests.get(item["url"], timeout=120)
            dl.raise_for_status()
            raw = dl.content
        if raw is None:
            continue
        img = Image.open(io.BytesIO(raw))
        if img.mode not in ("RGB", "RGBA"):
            img = img.convert("RGB")
        arr = np.asarray(img, dtype=np.float32) / 255.0
        tensors.append(torch.from_numpy(arr).unsqueeze(0))

    if not tensors:
        raise RuntimeError("API response contained no images.")

    # Align channel counts if mixed RGB/RGBA
    max_c = max(t.shape[-1] for t in tensors)
    aligned = []
    for t in tensors:
        if t.shape[-1] < max_c:
            alpha = torch.ones((*t.shape[:-1], 1), dtype=t.dtype)
            t = torch.cat([t, alpha], dim=-1)
        aligned.append(t)
    return torch.cat(aligned, dim=0)


def _run_openai_direct(
    model: str,
    prompt: str,
    size: str,
    quality: str,
    complexity: str,
    background: str,
    n: int,
    ref_pngs: list[bytes],
    mask_png: bytes | None,
    markup_png: bytes | None,
    api_key: str,
    base_url: str,
    timeout_sec: int,
) -> dict[str, Any]:
    root = base_url.rstrip("/")
    headers = {"Authorization": f"Bearer {api_key}"}

    if not ref_pngs:
        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "size": size,
            "quality": quality,
            "background": background,
            "n": n,
        }
        if model.startswith("gpt-image-2.6"):
            payload["complexity"] = complexity
        resp = requests.post(
            f"{root}/images/generations",
            headers={**headers, "Content-Type": "application/json"},
            json=payload,
            timeout=timeout_sec,
        )
    else:
        form_data: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "size": size,
            "quality": quality,
            "background": background,
            "n": str(n),
        }
        if model.startswith("gpt-image-2.6"):
            form_data["complexity"] = complexity
        files: list[tuple[str, tuple[str, io.BytesIO, str]]] = [
            ("image[]" if len(ref_pngs) > 1 else "image", (f"image_{i}.png", io.BytesIO(b), "image/png"))
            for i, b in enumerate(ref_pngs)
        ]
        if mask_png is not None:
            files.append(("mask", ("mask.png", io.BytesIO(mask_png), "image/png")))
        if markup_png is not None:
            files.append(("markup", ("markup.png", io.BytesIO(markup_png), "image/png")))
        resp = requests.post(
            f"{root}/images/edits",
            headers=headers,
            data=form_data,
            files=files,
            timeout=timeout_sec,
        )

    if not resp.ok:
        raise RuntimeError(
            f"OpenAI Images API error ({resp.status_code}): {resp.text[:800]}"
        )
    return resp.json()


def _run_comfy_router(
    model: str,
    prompt: str,
    size: str,
    quality: str,
    complexity: str,
    background: str,
    n: int,
    ref_pngs: list[bytes],
    mask_png: bytes | None,
    markup_png: bytes | None,
    api_key: str,
    base_url: str,
    model_provider: str,
    timeout_sec: int,
) -> dict[str, Any]:
    root = base_url.rstrip("/")
    url = f"{root}/{model}"
    if model_provider and model_provider != "default":
        url = f"{url}?model_provider={model_provider}"

    payload: dict[str, Any] = {
        "prompt": prompt,
        "size": size,
        "quality": quality,
        "background": background,
        "n": n,
    }
    if model.startswith("gpt-image-2.6"):
        payload["complexity"] = complexity
    if ref_pngs:
        payload["image"] = [_bytes_to_data_url(b) for b in ref_pngs]
    if mask_png is not None:
        payload["mask"] = _bytes_to_data_url(mask_png)
    if markup_png is not None:
        payload["markup"] = _bytes_to_data_url(markup_png)

    headers = {
        "X-API-Key": api_key,
        "Idempotency-Key": str(uuid.uuid4()),
        "Content-Type": "application/json",
    }
    resp = requests.post(url, headers=headers, json=payload, timeout=timeout_sec)
    if not resp.ok:
        raise RuntimeError(
            f"Comfy Router ({model}) error ({resp.status_code}): {resp.text[:800]}"
        )
    return resp.json()


class GPTImageFlareImagePack:
    """Pack up to 8 IMAGE inputs into a single IMAGE batch for GPTImageFlareGenerate."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"image_1": ("IMAGE",)},
            "optional": {f"image_{i}": ("IMAGE",) for i in range(2, 9)},
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "pack"
    CATEGORY = "OpenAI/GPT Image Flare"

    def pack(self, image_1: torch.Tensor, **kwargs: Any) -> tuple[torch.Tensor]:
        tensors = [image_1] + [
            kwargs[f"image_{i}"] for i in range(2, 9) if kwargs.get(f"image_{i}") is not None
        ]
        target_h, target_w = int(tensors[0].shape[1]), int(tensors[0].shape[2])
        aligned = []
        for t in tensors:
            if t.shape[1] != target_h or t.shape[2] != target_w:
                t_nchw = t[..., :3].permute(0, 3, 1, 2)
                t_nchw = torch.nn.functional.interpolate(
                    t_nchw, size=(target_h, target_w), mode="bilinear", align_corners=False
                )
                aligned.append(t_nchw.permute(0, 2, 3, 1))
            else:
                aligned.append(t[..., :3])
        return (torch.cat(aligned, dim=0),)


class GPTImageFlareGenerate:
    """Generate or multi-reference edit images using OpenAI GPT Image 2.6/2.5 Flare (direct BYOK or Comfy Router)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": (FLARE_MODELS, {"default": "gpt-image-2.6-flare"}),
                "provider": (["openai_direct", "comfy_router"], {"default": "openai_direct"}),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "size": (SIZE_PRESETS, {"default": "auto"}),
                "custom_width": ("INT", {"default": 1600, "min": 480, "max": 3840, "step": 16}),
                "custom_height": ("INT", {"default": 896, "min": 480, "max": 3840, "step": 16}),
                "quality": (QUALITIES, {"default": "high"}),
                "complexity": (COMPLEXITIES, {"default": "high"}),
                "background": (BACKGROUNDS, {"default": "auto"}),
                "n": ("INT", {"default": 1, "min": 1, "max": 4, "step": 1}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 2147483647}),
            },
            "optional": {
                "api_key": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Optional API key override. Defaults to OPENAI_API_KEY (openai_direct) or COMFY_API_KEY (comfy_router).",
                    },
                ),
                "base_url": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Optional custom base URL override (e.g. OpenAI-compatible gateway).",
                    },
                ),
                "model_provider": (
                    ["default", "minimax"],
                    {
                        "default": "default",
                        "tooltip": "Comfy Router serving provider override (ignored for openai_direct).",
                    },
                ),
                "image_1": ("IMAGE",),
                "image_2": ("IMAGE",),
                "image_3": ("IMAGE",),
                "image_4": ("IMAGE",),
                "image_5": ("IMAGE",),
                "image_6": ("IMAGE",),
                "image_7": ("IMAGE",),
                "image_8": ("IMAGE",),
                "mask": ("MASK",),
                "markup": ("IMAGE",),
                "markup_alpha": ("MASK",),
                "timeout_sec": ("INT", {"default": 300, "min": 30, "max": 900}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "info_json")
    FUNCTION = "generate"
    CATEGORY = "OpenAI/GPT Image Flare"

    def generate(
        self,
        model: str,
        provider: str,
        prompt: str,
        size: str,
        custom_width: int,
        custom_height: int,
        quality: str,
        complexity: str,
        background: str,
        n: int,
        seed: int,
        api_key: str = "",
        base_url: str = "",
        model_provider: str = "default",
        image_1: torch.Tensor | None = None,
        image_2: torch.Tensor | None = None,
        image_3: torch.Tensor | None = None,
        image_4: torch.Tensor | None = None,
        image_5: torch.Tensor | None = None,
        image_6: torch.Tensor | None = None,
        image_7: torch.Tensor | None = None,
        image_8: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        markup: torch.Tensor | None = None,
        markup_alpha: torch.Tensor | None = None,
        timeout_sec: int = 300,
    ) -> tuple[torch.Tensor, str]:
        del seed  # cache-busting input for ComfyUI graph execution
        clean_prompt = prompt.strip()
        if not clean_prompt:
            raise ValueError("`prompt` must not be empty.")

        resolved_key = _resolve_api_key(provider, api_key)
        resolved_size = _resolve_size(size, custom_width, custom_height)
        resolved_base = (base_url or "").strip() or (
            OPENAI_BASE_URL if provider == "openai_direct" else COMFY_ROUTER_OPENAI_BASE
        )

        ref_pngs: list[bytes] = []
        for img_input in (image_1, image_2, image_3, image_4, image_5, image_6, image_7, image_8):
            if img_input is None:
                continue
            if img_input.ndim == 4:
                for b in range(int(img_input.shape[0])):
                    ref_pngs.append(_tensor_to_png_bytes(img_input[b]))
            else:
                ref_pngs.append(_tensor_to_png_bytes(img_input))
        if len(ref_pngs) > MAX_REF_IMAGES:
            raise ValueError(
                f"GPT Image Flare supports at most {MAX_REF_IMAGES} reference images; got {len(ref_pngs)}."
            )

        if (markup is None) != (markup_alpha is None):
            raise ValueError("Connect `markup` and `markup_alpha` together.")
        if markup is not None and not ref_pngs:
            raise ValueError("`markup` requires at least one reference image.")

        mask_png = _mask_to_rgba_png_bytes(mask) if mask is not None else None
        markup_png = (
            _markup_to_rgba_png_bytes(markup, markup_alpha)
            if markup is not None and markup_alpha is not None
            else None
        )

        if provider == "openai_direct":
            response = _run_openai_direct(
                model=model,
                prompt=clean_prompt,
                size=resolved_size,
                quality=quality,
                complexity=complexity,
                background=background,
                n=int(n),
                ref_pngs=ref_pngs,
                mask_png=mask_png,
                markup_png=markup_png,
                api_key=resolved_key,
                base_url=resolved_base,
                timeout_sec=int(timeout_sec),
            )
        else:
            response = _run_comfy_router(
                model=model,
                prompt=clean_prompt,
                size=resolved_size,
                quality=quality,
                complexity=complexity,
                background=background,
                n=int(n),
                ref_pngs=ref_pngs,
                mask_png=mask_png,
                markup_png=markup_png,
                api_key=resolved_key,
                base_url=resolved_base,
                model_provider=model_provider,
                timeout_sec=int(timeout_sec),
            )

        images = _decode_response_images(response.get("data") or [])
        meta = {k: v for k, v in response.items() if k != "data"}
        meta["num_images"] = int(images.shape[0])
        meta["model"] = model
        meta["provider"] = provider
        meta["size"] = resolved_size
        return (images, json.dumps(meta, indent=2))


NODE_CLASS_MAPPINGS = {
    "GPTImageFlareGenerate": GPTImageFlareGenerate,
    "GPTImageFlareImagePack": GPTImageFlareImagePack,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "GPTImageFlareGenerate": "OpenAI GPT Image Flare (2.6 / 2.5)",
    "GPTImageFlareImagePack": "OpenAI GPT Image Flare Image Pack",
}
