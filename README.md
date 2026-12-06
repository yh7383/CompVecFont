<div align="center">

# CompVecFont

### Component-aware Autoregressive Generation for Vector Fonts

**Accepted at AAAI 2027**

**Hao Yuan¹ · Cheng Xu² · Xing Chen¹ · Zhouhui Lian²**

¹ Fuzhou University &nbsp;&nbsp; ² Peking University<br>
Corresponding author: Xing Chen

[中文说明](README_zh-CN.md) · [Method](docs/METHOD.md) · [Installation](#installation) · [Quick start](#quick-start) · [Citation](#citation)

</div>

**CompVecFont generates editable Chinese vector glyphs from a content glyph image and a few style reference images.** It first predicts component-colored raster image tokens and then generates **Component-SVG** tokens, using the raster sequence as visual guidance for vector generation.

![CompVecFont overview: constructing Component-SVG data and generating raster and vector glyphs](assets/framework.png)

*Left: construction of component-structured vector data. Right: content and style conditioning followed by image-token and Component-SVG-token generation. Figure from the authors’ manuscript; the current code release implements the inference workflows described below.*

## What is Component-SVG?

A whole-glyph SVG stores closed contours without explicitly recording Chinese character composition. **Component-SVG associates semantic component labels with their corresponding vector contours.** When a contour spans touching components, decomposition may split curves and complete their boundaries to form closed component contours.

![Whole-glyph SVG compared with the Component-SVG representation](assets/component-svg.png)

This organization supports component-level inspection and editing while retaining vector paths and Bézier geometry. CompVecFont combines this representation with image-token guidance in a unified autoregressive model based on **Janus-Pro-1B**.

## Release status

This is the research code repository for **CompVecFont, accepted at AAAI 2027**. The current release focuses on two usable inference workflows:

| Part | Input | Output | Status |
| --- | --- | --- | --- |
| Font export | TTF / OTF / TTC and requested characters | Aligned glyph PNGs and SVG paths | Available; CPU |
| Component mask inference | Glyph images, segmentation weights, and templates | Component-ID masks and assignment manifest | Available; weights supplied separately |
| Component vector decomposition | Original glyph paths and saved masks | Component SVGs and normalized vector labels | Available |
| Raster–vector generation | Content PNGs, style PNGs, task checkpoint, and JSON configuration | Generated glyph images and editable component SVGs | Available; weights supplied separately |
| Full progressive training and paper evaluation suite | Training corpora and training configuration | Paper-scale models and benchmark results | Not included in this release |
| Checkpoints, font files, probability fields, and paper datasets | — | — | Not distributed in this repository |

The paper and supplementary-material URLs will be added when public links are available. This repository does not yet provide a paper download or DOI. The figure above describes the full research method; it is not a claim that every training stage or asset is already released.

## Two workflows

### 1. Font component decomposition

```text
TTF / OTF / TTC
    ├── aligned glyph PNG ── segmentation + template matching ── component masks
    └── original vector outlines + saved component masks ── component SVGs
```

The reconstruction reuses the original glyph curves through the released curve-assignment algorithm rather than simply tracing mask pixels. Masks are saved independently, so they can be inspected or edited before vector decomposition. Missing components and other failures are recorded explicitly.

### 2. Component-aware vector font generation

```text
Style font ── export ── reference PNG directory
Content font ── export ── content PNG directory
                           ↓
             checkpoint + generation/output configuration
                           ↓
               image tokens → Component-SVG tokens
                           ↓
                  glyph image + editable SVG
```

Generation needs **no target SVG, ground-truth glyph image in the requested style, or training JSONL**. The default interface selects ten same-directory style references with a fixed seed, excluding the target character by filename. See [method and implementation notes](docs/METHOD.md) for the paper/release distinction, including category-ID aggregation in the decomposition adapter.

## Installation

Tested runtime: **Linux, Python 3.12, PyTorch 2.6.0 + CUDA 12.4, torchvision 0.21.0**. Font export and path normalization can run on CPU. GPU inference requires separately supplied compatible checkpoints.

```bash
git clone https://github.com/yh7383/CompVecFont.git
cd CompVecFont

# Ubuntu / Debian: system libraries used by Cairo and OpenCV
sudo apt-get install libcairo2 libgl1 pkg-config
conda env create -f environment.yml
conda activate font-components

# Use a PyTorch build compatible with your NVIDIA driver.
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
bash install.sh
```

`install.sh` installs the pinned runtime dependencies and the project, then runs the lightweight tests. The Python package/CLI name remains `font-components` / `font_components`; the research project is **CompVecFont**.

For CPU-only export and normalization, the core package can be installed without the neural-model dependencies:

```bash
pip install -e .
python -m unittest discover -s tests -v
python -m font_components --help
```

The runtime and wheel installation were tested on the authors’ existing dependency environment; a completely fresh full GPU dependency installation has not been verified. See [validation details](docs/VALIDATION.md).

## Required checkpoints and assets

```text
models/                               # supplied by the user; excluded from Git
  segmentation.pt
  component-generator/
    config.json
    model.safetensors                 # or Hugging Face shards and their index
    tokenizer.json
    tokenizer_config.json
    processor_config.json
  siglip-config/
    config.json
    preprocessor_config.json
  prob_fields/                        # optional spatial probability maps
    字.npz
```

- The generation checkpoint must contain the task-trained content/style encoders, VQ modules, and language model. An unmodified official Janus checkpoint is not a substitute.
- Use the checkpoint’s saved **ByteLevel tokenizer**. Input encoding and output decoding are checked against `tokenizer.json`; no vocabulary resizing is performed.
- The SigLIP directory provides architecture and preprocessing configuration, not a second set of encoder weights. Saved machine-specific encoder paths are overridden at load time.
- The repository includes templates for **6,763 characters**. Probability fields are not bundled. Without them, segmentation uses geometric template matching; this may differ from the full auxiliary-asset pipeline.
- Font licenses and the intended use of each externally supplied asset remain applicable. See [source and license notes](docs/THIRD_PARTY.md).

## Quick start

Create `characters.txt` containing the desired UTF-8 characters, or provide a JSON list of single characters. For generation, export enough style characters to supply the requested reference count **after excluding each target**.

### Export content and style images

```bash
python -m font_components export-font \
  --font /path/to/content.ttf --characters characters.txt --output inputs/content
python -m font_components export-font \
  --font /path/to/style.ttf --characters characters.txt --output inputs/style
```

Each directory contains `images/<character>.png`, `svg/<character>.svg`, `glyphs.jsonl`, and an `export.json` report. TTC collections support `--font-index`. PNG and SVG share the same transform; the exporter preserves aspect ratio and uses a 512-pixel canvas with default 16-pixel padding.

### Predict masks and decompose vectors

```bash
CUDA_VISIBLE_DEVICES=0 python -m font_components segment \
  --input inputs/content/glyphs.jsonl --output outputs/masks \
  --model models/segmentation.pt --device cuda:0
# Optional: append --prob-fields models/prob_fields

python -m font_components vectorize \
  --masks outputs/masks/masks.jsonl --output outputs/components
```

Masks use white for foreground and black for background. The decomposition manifest `components.jsonl` stores raw `svg_paths`, ordered `norm_svg_paths`, and per-record errors. Keep mask paths relative to their manifest when moving a run.

### Generate raster and component SVG glyphs

Edit [`configs/generate.example.json`](configs/generate.example.json), setting the checkpoint, SigLIP configuration, content/style image directories, target character list, and output directory. **All relative paths resolve against the JSON file’s directory.**

```bash
CUDA_VISIBLE_DEVICES=0 python -m font_components generate \
  --config configs/generate.example.json
```

| Configuration | Purpose | Default |
| --- | --- | --- |
| `checkpoint` | Complete component-generation checkpoint | User supplied |
| `vision_processor` | SigLIP architecture/preprocessing directory | User supplied |
| `content_dir`, `style_dir`, `output_dir` | Image inputs and new output directory | User supplied |
| `characters` | Target characters | Explicit JSON list |
| `generation.references` | Number of reference images excluding the target | `10` |
| `generation.temperature`, `generation.top_k` | Image-token sampling | `0.7`, `5` |
| `generation.beam`, `generation.length_penalty` | SVG decoding | `1`, `0.7` |
| `generation.max_svg_tokens` | SVG generation limit | `3072` |
| `generation.seed` | Reference selection and sampling seed | `41` |
| `generation.dtype`, `generation.device` | Numerical precision and device | `float32`, `cuda:0` |

`beam=1` is greedy SVG decoding; length penalty does not change the selected sequence in this case. These are release defaults from local tests, not a claim of the paper’s final benchmark protocol.

```text
outputs/generated/
  resolved_config.json
  results.jsonl                       # references, seeds, component IDs, errors
  U8BCD/
    image.png                         # model-generated raster glyph
    tokens.txt                        # raw generated SVG token sequence
    components.svg                    # editable paths with data-component-id
    components.png                    # rendered component preview
```

New output directories are required to avoid overwriting results. The generator checks SVG syntax, closure, component tags, and EOS before rendering. Invalid outputs retain their raw token sequence and are reported in `results.jsonl`; passing these checks does not establish glyph identity or semantic correctness.

## Validation and reproducibility

The released interfaces were exercised independently of the original project directory:

- TTF quadratic-to-cubic conversion, missing-character reporting, curve ordering, and geometry-preservation tests pass.
- Two Noto TTC exports produced **13/13** requested glyphs each.
- Real mask inference succeeded for **13/13** glyphs; vector decomposition succeeded for **12/13** without optional probability fields. The missing component in “应” is reported as an error.
- Directory-only generation produced valid SVG outputs for “词” and “神”.
- Building/installing a wheel and using its CLI outside the source checkout passed; installed decomposition outputs matched source execution.

These are **software smoke tests**, not the paper’s benchmark results. The research corpora and full benchmark runner are not in this release. See [validation records](docs/VALIDATION.md), [representation details](docs/METHOD.md), and [troubleshooting](docs/TROUBLESHOOTING.md).

## Citation

If this work is useful to your research, please cite:

```bibtex
@inproceedings{yuan2027compvecfont,
  title     = {CompVecFont: Component-aware Autoregressive Generation for Vector Fonts},
  author    = {Yuan, Hao and Xu, Cheng and Chen, Xing and Lian, Zhouhui},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027},
  note      = {Accepted; publication metadata pending}
}
```

Download [`CITATION.bib`](CITATION.bib), or use GitHub’s citation menu backed by [`CITATION.cff`](CITATION.cff). Volume, pages, DOI, and paper URLs will be added after the publication metadata is available.

## Acknowledgments and licensing

We thank the developers of Janus, FontTools, CairoSVG, PyTorch, Transformers, and the segmentation dependencies used by this implementation. Janus copyright notices and the upstream [`LICENSE-CODE`](LICENSE-CODE) / [`LICENSE-MODEL`](LICENSE-MODEL) are preserved.

This work was supported by the National Natural Science Foundation of China (Grant Nos. 62372015 and 92582105), the Leading Projects in Key Research Fields of Language Funded by the National Language Commission, the Center For Chinese Font Design and Research, and the Fujian Provincial Artificial Intelligence Industry Development Technology Project (Grant No. 2025H0042).

The repository does **not** currently declare a single license covering every included component. Decomposition-source and template redistribution declarations still need to be completed by the authors. Do not interpret the upstream Janus MIT notice as a blanket license for all files. See [`docs/THIRD_PARTY.md`](docs/THIRD_PARTY.md).

For reproducible bug reports, use the instructions in [`CONTRIBUTING.md`](CONTRIBUTING.md). Please do not attach private fonts, proprietary datasets, access tokens, or model weights to public issues.
