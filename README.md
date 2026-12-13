# OptiMark

Face-recognition attendance from recorded video. You give it a video from a classroom or office camera and a database of
enrolled people (photos, name, department). It marks who was present, flags uncertain matches for a person to check, and
keeps faces that are not in the database out of the attendance list.

This is a proof of concept. It runs on a single machine, works offline once set up, and uses only models and libraries
that allow commercial use.

## How it works

1. Frames are sampled from the video (8 per second by default).
2. Faces are detected (RetinaFace on GPU, YuNet on CPU) and aligned to a standard crop.
3. Blurry, tiny or turned-away faces are dropped. They are never used for matching.
4. Each person is tracked across frames, so one person walking through the scene is one track.
5. SFace turns the best faces of each track into embeddings, which are fused and compared with the enrolled people.
6. Each track ends as **present**, **review** (a person should confirm) or **unknown**.

Results go to a SQLite database and can be exported as CSV or Excel, with an evidence photo per person and an optional
annotated video.

## Setup

Needs Windows, conda, and (optionally) an NVIDIA GPU with a recent driver. Without a GPU it falls back to the CPU profile.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_env.ps1
conda activate optimark
python scripts/assets.py download-models
```

`retinaface_r50.onnx` is exported from the original PyTorch weights once, using a throwaway environment with torch
installed (`python scripts/assets.py export-retinaface`). Torch is not needed at runtime.

## Usage

Enroll people from a CSV (`external_id,name,department,email,phone`) and a folder of photos named after each ID:

```
people.csv
photos/
  E001/1.jpg 2.jpg 3.jpg
  E002/1.jpg 2.jpg
```

```powershell
optimark db init
optimark enroll bulk --csv people.csv --images-root photos
optimark run --video lecture.mp4 --session "Class A" --annotate
optimark report --session 1 --format xlsx
optimark ui          # web interface at http://127.0.0.1:8501
```

Settings (thresholds, sampling rate, profiles, database URL) are all in `config.yaml`. Any value can be overridden with an
environment variable such as `OPTIMARK__MATCH__T_ACCEPT=0.5`.

## Test data and results

`python scripts/assets.py prepare-chokepoint --enroll` downloads part of the public ChokePoint surveillance dataset
(research-only licence, used for testing here and never redistributed), builds test videos and enrolls 25 people.
`optimark eval` then calibrates the thresholds on two videos and reports on three held-out ones.

| Profile | Held-out recall | False present | Speed |
|---|---|---|---|
| GPU (RetinaFace + SFace) | 50 / 50 | 0 | 1.2x real time on an RTX 3050 Ti |
| CPU (YuNet + SFace) | 50 / 50 | 0 | about 4x real time |

That is 25 people and five videos, so treat it as a sanity check rather than proof of accuracy on your own cameras. Camera
placement matters most: the camera should face the people, with at least about 40 px between the eyes.

## Offline install on another machine

`scripts\build_bundle.ps1` packs the Python environment, models and config into one zip (about 2 GB). On the target
machine, unzip to a short path such as `C:\OptiMark`, run `install.bat`, then `run_ui.bat`. Nothing is downloaded at runtime.

## Layout

```
optimark/    core, vision, recognition, db, pipeline, evaluate, cli, ui
scripts/     assets.py (models, test data), setup_env.ps1, build_bundle.ps1
tests/       pytest suite
config.yaml  all settings
```

Run the tests with `pytest`.

## Licences

Code is Apache-2.0. Model and library licences are listed in `THIRD_PARTY_LICENSES.md`.
