# Does frozen metric depth improve the stated distance of VLM obstacle lists?

Code and results for the report *Does Frozen Metric Depth Improve the Stated Distance of VLM Obstacle Lists for
Assistive Navigation? A Controlled Study on SUN RGB-D*, BITS F459 Computer Vision, Term II, Team 04
(BITS Pilani, Dubai Campus): Mohan Sri Sai Varma, Shreya Raj, Diya Mehr, Diya Kishor.

A controlled study on SUN RGB-D. A vision-language model (VLM) lists the obstacles in front of a person as
class, distance in metres and clock direction, and the list is scored against distances measured from the
sensor's 3D boxes. The main question is whether adding distances from a frozen metric depth model to the
prompt makes the stated distances more accurate without making the list worse.

## Quick start: reproduce the main table (CPU only, no GPU, no dataset download)

```bash
pip install numpy scipy matplotlib pytest
python scripts/analyze.py
```

This reads the raw model answers shipped in `outputs/`, the perception cache in `cache/` and the ground truth in
`data/`, and rewrites `results/main_table.md`, `main_table.tex`, `hypotheses.tex`, `breakdowns_*.md`,
`sensitivity.md` and `report.json`. The bootstrap uses a fixed seed (10,000 resamples of scenes), so the numbers
are identical on every run; it takes a few minutes on a laptop. It also prints the validity check and the hypothesis decisions (H2 to H4 for each backbone).

To check: `git diff results/*.md results/*.tex` shows no differences after the command. (`report.json` stores full
floating-point precision, so on another machine or numpy version its last digit can differ; every printed number is the same.)

Other analyses from the shipped files (CPU):

```bash
python scripts/make_figures.py         # figs/fig_results.pdf (main results figure)
python scripts/06_extras_analyze.py    # post hoc: template on all 5,050 test frames, detector settings,
                                       # depth calibration, bias by range -> results/extras.md, figs/fig_extras.pdf
python scripts/07_c2cal_analyze.py     # post hoc: C2cal (supplied distances x 0.729) -> results/c2cal.md
python -m pytest tests                 # unit tests (see below)
```

## What is in this repository

```
vlmdist/    geometry, JSON parser, metrics, analysis (CPU) and SUN RGB-D loading, perception, VLM wrappers (GPU)
scripts/    numbered pipeline steps 00 to 07, analysis, figures, live demo
tests/      CPU checks, including a procedurally rendered scene with exact depth
data/       ground truth per frame (JSON), derived from the SUN RGB-D sensor 3D boxes; no images
cache/      frozen depth + detector output per frame (boxes and serialiser lines, JSON lines)
outputs/    raw VLM answers per backbone and condition (JSON lines: frame, text, latency, supplied lines)
results/    every table and number reported in the paper
figs/       the result figures in the paper
```

LoRA adapters (condition C3) are too large for git. Download `lora_adapters.zip` from this repository's
**Releases** page and unzip it so that `adapters/qwen/` and `adapters/smol/` exist.

## Conditions

| id | What the model receives |
|---|---|
| C0 | RGB image only |
| C1 | image plus class and clock direction of each detected object, no distances |
| C2 | C1 plus distances from frozen monocular metric depth (Depth Anything V2, metric indoor) |
| C3 | C2 with LoRA adapters (rank 16, language-model attention and MLP) |
| C4 | no VLM: the detector + depth lines printed as the answer (template) |
| C4s | C4 on sensor depth (error floor of the protocol) |
| C5 | C2 with distances from sensor depth (reference) |
| P | no VLM: detected classes with the class-median training distance |
| C2cal | post hoc: C2 with every supplied distance multiplied by 0.729 |

Backbones: `Qwen/Qwen2.5-VL-3B-Instruct` and `HuggingFaceTB/SmolVLM2-2.2B-Instruct`. Detector:
`IDEA-Research/grounding-dino-base`. Depth: `depth-anything/Depth-Anything-V2-Metric-Indoor-Base-hf`.

## Re-run everything from scratch (GPU)

Needs a CUDA GPU (we used one RTX 4500 Ada, 24 GB) and the SUN RGB-D dataset.

**Data.** SUN RGB-D (Song et al., CVPR 2015) from https://rgbd.cs.princeton.edu/ : the image data and the
toolbox, under one folder `$SUNRGB`:

```
$SUNRGB/SUNRGBD/                                   images and depth
$SUNRGB/SUNRGBDtoolbox/Metadata/SUNRGBDMeta3DBB_v2.mat
$SUNRGB/SUNRGBDtoolbox/traintestSUNRGBD/allsplit.mat
```

The dataset states no named licence; its README requires citing it and its components (NYU Depth v2, B3DO,
SUN3D). Images are not redistributed here. Ground truth is the horizontal distance along the camera-to-centre
ray to the front surface of each 3D box, for objects 0.5 to 6 m away inside the field of view.

**Commands used for the paper** (the VLM conditions use a seeded 1,000-frame subset of whole test scenes,
seed 0; LoRA uses 2,000 training frames):

```bash
pip install -r requirements.txt
python scripts/prefetch_models.py --backbone both       # download the detector, depth model and both VLMs once
python scripts/00_prepare.py --root $SUNRGB --check     # ground truth; must report 5285 train / 5050 test frames
                                                        # (rewrites data/*.json with image paths for your copy;
                                                        #  the shipped files store paths relative to $SUNRGB)
bash scripts/phase_a.sh      # perception caches + validation runs used to freeze the prompts
bash scripts/phase_b.sh 1000 # test runs C0, C1, C2, C5, LoRA training, C3, latency, analysis, figures
bash scripts/extras.sh       # post hoc template analyses (no VLM)
bash scripts/c2cal.sh 1000   # post hoc C2cal (uses the scale factor 0.7293 of the reported runs)
```

The phase scripts expect a virtual environment at `../venv`. Every GPU script also takes `--smoke` (5 frames)
and `--n N` (fixed random subset of whole scenes, the same for every condition), and all are resumable.
`bash scripts/smoke_all.sh` smoke-tests every stage. `scripts/check_val.py`, `check_detector.py` and
`diag_parse.py` are the read-only helpers used on validation frames while freezing the prompts and the detector prompt. Prompts are in `vlmdist/prompts.py` and were frozen on
the validation frames before any test frame was scored.

Versions used for the reported runs: Python 3.10.12, torch 2.14.1+cu126, transformers 4.57.6, peft 0.21.3,
accelerate 1.15.0, bitsandbytes 0.50.2, numpy 2.2.6, scipy 1.15.3, Pillow 12.3.0, matplotlib 3.10.9.

## Live demo (laptop, CPU)

Upload a photo in a local web page; the frozen detector and depth model find obstacles and SmolVLM2-2.2B writes
the list. Runs on CPU, about 2 to 3.5 minutes per photo.

```bash
pip install -r requirements.txt
python scripts/prefetch_models.py --backbone smol   # once, with internet: detector, depth model, SmolVLM2
python scripts/demo.py --bf16 --serve              # opens http://127.0.0.1:8000
```

On a CUDA GPU, `--adapter adapters/smol` (or `--backbone qwen --adapter adapters/qwen`) shows the LoRA-tuned model (C3),
after downloading the adapters from Releases; the adapters were trained on a 4-bit base, so they need CUDA.

On Windows, `demo_upload.bat` does the same (it activates `%VENV%` or `%USERPROFILE%\venv` if present).
The page offers the evaluated setting (standard) and a demo-only setting (clean: detector threshold 0.4, one
class per box, distances x 0.729). Results are saved under `demo_out/`.

Helpers for the supplementary material: `scripts/collect_info.py` (GPU, versions, training logs, examples into
`results/info.json`), `scripts/md_to_tex.py` (result tables to LaTeX), `scripts/make_supp_prompts.py` and
`scripts/make_supp_examples.py` (write into `paper/`).

## Tests (CPU, no data)

```bash
python -m pytest tests
```

They check the clock convention, ground-truth geometry, the serialiser on a procedurally rendered scene with
exact depth, that output derived from ground truth scores zero distance error and full recall (the protocol
validity check), Hungarian matching with angle wrap-around, the scene bootstrap, the JSON parser (including
truncated answers), and the full analysis path on fabricated runs.
