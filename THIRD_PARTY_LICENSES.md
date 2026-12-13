# Third-party licences

OptiMark's own code is Apache-2.0 (see `LICENSE`). Everything it ships or loads at run time is under a licence that
allows commercial use. **This table is an engineering summary, not legal advice: have the client's legal team review it
before a commercial rollout.**

## Models (in `models/`, listed with sha256 in `models/manifest.json`)

| Model | Used for | Licence | Source |
|---|---|---|---|
| RetinaFace ResNet-50 (exported to ONNX) | face + 5-point landmark detection (`gpu_accurate`) | MIT | https://github.com/biubug6/Pytorch_Retinaface (MIT, "Copyright (c) 2019") |
| YuNet `face_detection_yunet_2026may.onnx` | face detection (`cpu_fast`) | MIT | https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet |
| SFace `face_recognition_sface_2021dec.onnx` | 128-D face embeddings | Apache-2.0 | https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface |

The network definition used once to export RetinaFace (inside `scripts/assets.py`, dev-only, never shipped) is adapted from
Pytorch_Retinaface; its MIT notice:

> MIT License. Copyright (c) 2019. Permission is hereby granted, free of charge, to any person obtaining a copy of this
> software and associated documentation files (the "Software"), to deal in the Software without restriction, including
> without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the
> Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions: The above
> copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND.

**Training-data provenance.** The model weights are permissively licensed, but like virtually all public face models they were
trained on research datasets (e.g. WIDER FACE for detection). Ask legal to sign off on that before production.

## Deliberately NOT used (licence)
- Ultralytics YOLO (AGPL-3.0), InsightFace pretrained models (non-commercial), AdaFace (MSU non-commercial).
  The recogniser is selected by name in `config.yaml`, so a licensed alternative can be added later.

## Runtime libraries
| Package | Licence |
|---|---|
| onnxruntime-gpu | MIT |
| opencv-python-headless | Apache-2.0 (its wheels bundle FFmpeg under LGPL-2.1: keep the dynamic libraries unmodified) |
| numpy, scipy, pandas | BSD-3-Clause |
| SQLAlchemy, pydantic, PyYAML, typer, rich, openpyxl | MIT |
| streamlit | Apache-2.0 |
| nvidia-*-cu12 (CUDA runtime, cuBLAS, cuDNN, ...) | NVIDIA proprietary licences that permit redistribution of the runtime libraries with an application; review the NVIDIA CUDA / cuDNN EULAs for your distribution model |

## Test data (never shipped)
ChokePoint dataset (NICTA), Zenodo 815657: research use only, citation required: Y. Wong, S. Chen, S. Mau, C. Sanderson,
B.C. Lovell, "Patch-based Probabilistic Image Quality Assessment for Face Selection and Improved Video-based Face
Recognition", IEEE Biometrics Workshop, CVPR Workshops 2011. Used only for internal evaluation and the demo database.
