# Third-party notices

This repository does not redistribute model weights or third-party binaries. Setup scripts download them from their
original publishers and verify checksums where the publisher provides one.

## Included in this repository

| Path | Origin | License |
|---|---|---|
| `opgta6/models/op_vendor/` (except `LICENSE.tinygrad` parts) | [openpilot](https://github.com/commaai/openpilot) by comma.ai | MIT, see `opgta6/models/op_vendor/LICENSE` |
| `opgta6/models/op_vendor/` (tinygrad-derived parts) | [tinygrad](https://github.com/tinygrad/tinygrad) | MIT, see `opgta6/models/op_vendor/LICENSE.tinygrad` |
| `opbridge/patches/` | patches against openpilot, opendbc and msgq | MIT (same as the patched files) |

## Fetched or built by the setup scripts

| Component | Used for | License |
|---|---|---|
| [chiaki-ng](https://github.com/chiaki-ng/chiaki-ng) v1.10.1 (libchiaki) | Remote Play protocol, statically linked into `rpbridge` | AGPL-3.0-only with an OpenSSL linking exception |
| [openpilot](https://github.com/commaai/openpilot) (pinned commit) | driving model runtime, planner, controls | MIT |
| openpilot driving models ([Hugging Face](https://huggingface.co/commaai/openpilot_driving_models)) | driving model weights | MIT |
| [tinygrad](https://github.com/tinygrad/tinygrad) (openpilot submodule) | model compiler/runtime | MIT |
| [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) | object detection, exported locally to Core ML by `tools/export_yolo_coreml.py` | AGPL-3.0 |
| FFmpeg, OpenSSL and other Homebrew packages | video decode, crypto for libchiaki | their respective licenses |
| Python packages in `uv.lock` (numpy, OpenCV, ONNX Runtime, coremltools, Pillow, …) | runtime | their respective licenses |

## Trademarks

Grand Theft Auto and Rockstar Games are trademarks of Take-Two Interactive Software, Inc. PlayStation, PS5 and PS
Remote Play are trademarks of Sony Interactive Entertainment Inc. openpilot and comma are trademarks of comma.ai, Inc.
They are used only to describe compatibility. This project is not affiliated with or endorsed by any of them.
