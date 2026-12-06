# Troubleshooting

## Which files are missing after cloning?

Checkpoints, fonts, probability fields, and training datasets are not shipped. Cloning provides source, configuration examples, and character templates. See the model-directory layout in the [README](../README.md#required-checkpoints-and-assets). A plain Janus checkpoint lacks the task-specific trained weights and tokenizer.

## Why does the generation configuration point to the wrong location?

All relative paths in a generation JSON resolve relative to **that JSON file**, not the shell’s working directory. In `configs/generate.example.json`, `../models/...` therefore refers to the repository’s `models/` directory.

## The target has too few reference images

The default is ten reference PNGs. Each filename stem must be a character, and the target filename is excluded. Export at least eleven different characters including the target, or provide at least ten other characters. The interface samples unique paths with a fixed seed; fewer references should be used only if compatible with the checkpoint.

## A character is absent from the font or templates

Font export reports absent cmap entries and empty glyphs in `export.json`. Segmentation requires a template for the requested character; unavailable templates are reported in the mask manifest. A model’s ability to generate unseen characters does not mean that the decomposition adapter has a corresponding template.

## Tokenizer mismatch, split task token, or missing SVG token

Use `tokenizer.json`, `tokenizer_config.json`, and processor metadata saved with the task checkpoint. The release uses the saved `PreTrainedTokenizerFast` backend for both encoding and decoding. Do not silently add tokens, resize embeddings, or replace the tokenizer with an automatically reconstructed Llama/Metaspace tokenizer.

## The checkpoint contains old absolute encoder paths

Set `vision_processor` to a local directory containing the matching SigLIP architecture and preprocessor JSON files. The loader overrides the saved encoder paths at runtime and restores encoder parameters from the complete generation checkpoint. This avoids a second copy of SigLIP weights; it does not convert an incomplete checkpoint into a complete one.

## `Output directory exists`

Each command requires a new output directory. Use another run directory or move the previous run. This behavior prevents accidental overwriting; it is not a resume interface.

## Segmentation succeeds but vector decomposition fails

Inspect the record’s `error`, `expected_component_ids`, assignments, mask files, and original input image. A detector returning masks does not guarantee coverage of all expected components. Optional `--prob-fields` can change matching but does not guarantee recovery. The vectorizer reports incomplete category sets instead of silently assigning the whole glyph to one component.

## Invalid SVG or token limit reached

Inspect `tokens.txt` and `results.jsonl`. Missing EOS, incomplete commands, missing component tags, out-of-range coordinates, or unclosed contours are recorded as errors. The generated raster image and raw token text are retained where available. A larger token budget can help legitimate long outputs but does not repair repetition or malformed geometry. Do not remove validation to force a render.

## CUDA out of memory

Use a free GPU and run one generation process at a time. The default precision is FP32; BF16 is configurable but should be verified on the intended checkpoint/hardware. Lowering SVG beam width reduces cache memory. GPU numbering inside `CUDA_VISIBLE_DEVICES=4` starts at `cuda:0` for the exposed device.

## Missing Cairo or OpenCV shared libraries

Install the documented system libraries (`libcairo2`, `libgl1`, `pkg-config` on Ubuntu/Debian) before the Python environment. Keep PyTorch and torchvision versions compatible. Start with the core tests to distinguish font/path issues from neural-model dependencies.

## Where are the paper’s results and training commands?

The current release is an inference-focused implementation. Its two-character generation test and thirteen-character decomposition test establish software execution, not paper-level quantitative performance. Full training, released model downloads, and a benchmark runner are not present; see [METHOD.md](METHOD.md#4-progressive-training-described-in-the-paper).
