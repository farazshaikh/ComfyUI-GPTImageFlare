# ComfyUI-GPTImageFlare

Standalone ComfyUI custom nodes for **OpenAI GPT Image 2.6 / 2.5 Flare** (`gpt-image-2.6-flare`, `gpt-image-2.6-sunburst`, `gpt-image-2.5-flare`, `gpt-image-2.5-sunburst`, `gpt-image-1.5`, `gpt-image-1`) supporting text-to-image, up to **16 reference images** for character/scene-consistent multi-image editing, and optional `mask` / `markup` annotation editing.

Supports **both** backends out of the box (no Comfy.org Partner Proxy lock-in):
- **`openai_direct`** — OpenAI Images API (`/v1/images/generations` & `/v1/images/edits`, or any custom `base_url`) using `OPENAI_API_KEY`
- **`comfy_router`** — Comfy Router (`https://api.comfy.org/v2/models/openai/{model}`) using `COMFY_API_KEY`

## Nodes

### `GPTImageFlareGenerate` (*OpenAI GPT Image Flare (2.6 / 2.5)*)
- **Inputs:** `model`, `provider`, `prompt`, `size` (presets up to `3840x2160` or `Custom` multiple-of-16 dimensions), `quality` (`low`–`max`), `complexity` (`low`–`high` for 2.6), `background`, `n` (`1–4`), optional `image_1..image_8` (supports batched `IMAGE` tensors up to 16 total), optional `mask`, `markup` + `markup_alpha`.
- **Outputs:** `(image: IMAGE, info_json: STRING)`.

### `GPTImageFlareImagePack` (*OpenAI GPT Image Flare Image Pack*)
- Packs up to 8 `IMAGE` inputs into a single `IMAGE` batch to easily feed up to 16 reference images into `GPTImageFlareGenerate`.

## Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/farazshaikh/ComfyUI-GPTImageFlare.git
pip install -r ComfyUI-GPTImageFlare/requirements.txt
```

Set `OPENAI_API_KEY` for OpenAI Direct or `COMFY_API_KEY` for Comfy Router, or pass `api_key` directly on the node.
