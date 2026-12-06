# Contributing

Please use GitHub issues for reproducible bugs in the released font-export, segmentation, decomposition, or generation interfaces.

Include:

- The command and relevant configuration fields, with private paths and credentials removed.
- Python, PyTorch, torchvision, Transformers, operating-system, and GPU versions.
- The checkpoint identifier or provenance and preprocessing configuration, without uploading model weights.
- The per-record `error` and a minimal public or synthetic example, when possible.
- Whether optional probability fields were used, the random seed, and reference-image count.

Never post API tokens, login information, private/commercial font files, or restricted datasets. A link to a legally available font and a small character list is preferable to uploading a font binary.

For code changes, preserve the existing interfaces, output-directory protection, tokenizer checks, and error reporting. Run:

```bash
python -m unittest discover -s tests -v
python -m compileall -q font_components janus vendor
```

Neural inference additionally needs compatible external checkpoints and runtime dependencies. State clearly which checks you actually ran. Lightweight tests are not a replacement for paper-scale evaluation.

Preserve upstream notices. Do not add a blanket license for files whose licensing has not been established; follow [THIRD_PARTY.md](docs/THIRD_PARTY.md).
