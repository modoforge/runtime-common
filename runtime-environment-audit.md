# Runtime environment and image audit

Phase one covers 26 runtimes in the five consumer repositories. Each runtime's
`pyproject.toml` is the current source for Python, profiles, CUDA tags, profile
extras and PyTorch wheel selection. The ranges below are a review snapshot.

The image column records mappings from the application checkout's
`build/images/runtime-images.json`. Fourteen runtimes have mappings there.
Twelve have no entries. Candidate bases were checked against the local
`runtime-base-images` catalog and the new profile settings where a mapping
exists. Registry availability, image builds and inference still require
validation. The runtime configurations gain image entries as variants pass
that review.

An open Python range records the existing package contract. Wheel availability
for a particular Python, platform, or CUDA combination still depends on the
provider. The configured default gives installers a concrete Python minor.

| Runtime | Python / default | Profiles | CUDA tags / default | Historical base candidates | Findings |
| --- | --- | --- | --- | --- | --- |
| document-firered-ocr | `>=3.10,<3.14` / 3.12 | cuda | cu128 / cu128 | — | Torch 2.8.0 and TorchVision 0.23.0 on cu128. Select an OCR base and verify the provider. |
| document-mineru | `>=3.11,<3.14` / 3.12 | cpu, apple-silicon, cuda | cu129, cu130 / cu129 | — | CUDA selects the vLLM extra and a cu129 or cu130 wheel. The local hook checks wheel build tags. The image needs matching base, extra and wheel selection. |
| document-paddleocr-hpd | `>=3.10,<3.14` / 3.12 | cuda | cu128 / cu128 | — | Linux amd64. The image needs the customized HPD vLLM wheel used by the local hook. |
| document-paddleocr-structure | `>=3.10,<3.14` / 3.12 | cpu, cuda | cu126, cu129, cu130 / cu129 | — | Local and image hooks share the Paddle wheel selector. Select CPU and CUDA bases compatible with those wheels. |
| document-paddleocr-vl | `>=3.10,<3.14` / 3.12 | cpu, apple-silicon, cuda | cu126, cu129, cu130 / cu129 | — | Local and image hooks share the Paddle wheel selector. Apple Silicon is a local profile. |
| ocr-paddleocr | `>=3.10,<3.14` / 3.12 | cpu, cuda | cu126, cu129, cu130 / cu129 | — | Local and image hooks share the Paddle wheel selector. Select CPU and CUDA bases compatible with those wheels. |
| ocr-rapidocr | `>=3.10,<3.14` / 3.12 | cpu, apple-silicon | — | — | CPU and Apple Silicon local profiles. CPU source installation passed. Confirm its CPU image base and smoke test. |
| image-generation-flux | `>=3.12,<3.13` / 3.12 | cuda | cu126, cu128, cu130 / cu130 | — | Linux CUDA, Torch 2.13.0 and the inference extra. The local base catalog lacks Torch 2.13.0. |
| image-generation-minimax-h3 | `>=3.12,<3.13` / 3.12 | cuda | cu130 / cu130 | — | Linux CUDA, cu130 only. Needs Torch 2.13.0 and the inference extra. The local base catalog lacks Torch 2.13.0. |
| image-generation-moss-image | `>=3.12,<3.13` / 3.12 | cuda | cu130 / cu130 | — | Linux CUDA, cu130 only. Needs Torch 2.13.0 and the inference extra. Retain the comfy-kitchen import check. |
| image-generation-qwen-image | `>=3.12,<3.13` / 3.12 | cuda | cu126, cu128, cu130 / cu130 | — | Linux CUDA, Torch 2.13.0 and the inference extra. The local base catalog lacks Torch 2.13.0. |
| asr | `>=3.10,<3.14` / 3.12 | cpu, apple-silicon, cuda | cu126, cu128, cu129 / cu128 | `torch2.8.0-py3.10-cpu-ffmpeg6.1.6`<br>`torch2.8.0-py3.10-cu128-ffmpeg6.1.6` | The image hook prepares the compiler for CTC forced alignment. Verify build and inference on both bases. |
| asr-firered | `>=3.10,<3.11` / 3.10 | cuda | cu118 / cu118 | `torch2.1.0-py3.10-cu118` | Linux, Python 3.10 and Torch 2.1.0. The image needs the local hook’s two FireRed source checkouts and import paths. |
| asr-qwen | `>=3.10,<3.14` / 3.12 | cuda | cu126, cu128, cu129 / cu128 | `torch2.8.0-py3.10-cu128` | The PowerShell entrypoint now reads the same Python bounds, CUDA tags and Torch pins, and installs the shared source. A native Windows run remains to be verified. |
| separation | `>=3.10` / 3.12 | cpu, apple-silicon, cuda | cu126, cu128, cu129 / cu128 | `torch2.8.0-py3.10-cpu-ffmpeg6.1.6`<br>`torch2.8.0-py3.10-cu128-ffmpeg6.1.6` | Both paths need provider extras and dependency constraints. Verify actual provider imports on the CPU and CUDA media bases. |
| speech-enhancement | `>=3.10` / 3.12 | cpu, apple-silicon, cuda | cu124 / cu124 | `torch2.6.0-py3.11-cpu`<br>`torch2.6.0-py3.10-cu124` | CPU and CUDA candidates match the local Torch selection. Apple Silicon stays a separate local profile. |
| tts-chatterbox | `>=3.11,<3.14` / 3.12 | cpu, cuda | cu124, cu126 / cu124 | `torch2.6.0-py3.11-cpu-ffmpeg6.1.6`<br>`torch2.6.0-py3.10-cu124-ffmpeg6.1.6` | Unified Python to >=3.11,<3.14. The existing CUDA candidate uses Python 3.10, so it cannot build this runtime. The CPU candidate uses 3.11. |
| tts-cosyvoice | `>=3.10,<3.12` / 3.10 | cpu, cuda, apple-silicon, deepspeed | cu118, cu121 / cu121 | `torch2.3.1-py3.10-cpu-ffmpeg6.1.6`<br>`torch2.3.1-py3.10-cu121-ffmpeg6.1.6` | CUDA and DeepSpeed use the CUDA wheel group. DeepSpeed requires Linux and its extra. The historical image candidates cover CPU and CUDA. |
| tts-f5 | `>=3.10` / 3.12 | cpu, cuda | cu121, cu124 / cu124 | `torch2.5.1-py3.10-cpu-ffmpeg6.1.6`<br>`torch2.5.1-py3.10-cu124-ffmpeg6.1.6` | Both candidates select Torch 2.5.1. The image candidate covers the default cu124; cu121 is a local option. |
| tts-fishspeech | `>=3.10,<3.13` / 3.12 | cpu, cuda | cu126, cu128, cu129 / cu128 | `torch2.8.0-py3.10-cpu-ffmpeg6.1.6`<br>`torch2.8.0-py3.10-cu128-ffmpeg6.1.6` | Local installation applies uv dependency overrides and creates the upstream .project-root marker. Verify equivalent image preparation and provider imports. |
| tts-gpt-sovits | `>=3.10` / 3.12 | cpu, cuda, apple-silicon | cu121, cu124, cu128 / cu124 | `torch2.5.1-py3.10-cpu-ffmpeg6.1.6`<br>`torch2.5.1-py3.10-cu124-ffmpeg6.1.6` | The cu128 local profile selects Torch 2.7.0. Historical candidates use Torch 2.5.1. Check the pinned upstream source in the image. |
| tts-indextts | `>=3.10,<3.12` / 3.10 | cpu, cuda | cu126, cu128, cu129 / cu128 | `torch2.8.0-py3.10-cpu-ffmpeg6.1.6`<br>`torch2.8.0-py3.10-cu128-ffmpeg6.1.6` | Python >=3.10,<3.12 reflects upstream Numba restrictions. Verify the upstream Git dependency on both candidates. |
| tts-kokoro | `>=3.10,<3.13` / 3.12 | cpu, cuda, apple-silicon | cu124, cu126 / cu124 | `torch2.6.0-py3.11-cpu-ffmpeg6.1.6`<br>`torch2.6.0-py3.10-cu124-ffmpeg6.1.6` | CPU and default CUDA candidates select Torch 2.6.0. Apple Silicon stays a separate local profile. |
| tts-qwen | `>=3.10` / 3.12 | cpu, cuda | cu124, cu128 / cu124 | `torch2.6.0-py3.11-cpu-ffmpeg6.1.6`<br>`torch2.6.0-py3.10-cu124-ffmpeg6.1.6` (toolkit) | The CUDA candidate uses the toolkit template for flash-attn. The cu128 local selection uses Torch 2.7.0. |
| tts-voxcpm | `>=3.10,<3.13` / 3.12 | cpu, cuda | cu121, cu124, cu128 / cu124 | `torch2.6.0-py3.11-cpu-ffmpeg6.1.6`<br>`torch2.6.0-py3.10-cu124-ffmpeg6.1.6` | Torch and TorchCodec pins depend on the CUDA tag. The historical CUDA candidate covers the default cu124. |
| video-generation-minimax-h3 | `>=3.12,<3.13` / 3.12 | cuda | cu126, cu128, cu130 / cu130 | — | Linux CUDA, Torch 2.13.0 and the inference extra. The local base catalog lacks Torch 2.13.0. |
