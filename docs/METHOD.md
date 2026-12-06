# CompVecFont: method and release scope

This page summarizes **CompVecFont: Component-aware Autoregressive Generation for Vector Fonts**, accepted at **AAAI 2027**, and explains how the current inference release relates to the research method. Author order: Hao Yuan, Cheng Xu, Xing Chen, Zhouhui Lian.

## 1. Component-SVG

A whole-glyph SVG is a collection of closed contours. A contour may cross several semantic components when strokes touch or overlap. Component-SVG instead associates each component instance with a category label and its own closed vector contours.

![Whole-glyph SVG and Component-SVG](../assets/component-svg.png)

Component construction may require splitting a contour and completing open boundaries. It is therefore more than attaching labels to unchanged whole-glyph contours. The component paths remain editable SVG geometry, including cubic Bézier curves.

### Released data and token formats

Decomposition writes a JSONL record containing `font_name`, `glyph_name`, `glyph_path`, `svg_paths`, `norm_svg_paths`, and `error`. The two component-path fields map category IDs to SVG path strings. Mask manifests additionally store boxes, assignments, relative mask paths, and expected component IDs.

A generated sequence uses component labels and dedicated drawing/coordinate tokens. This abbreviated example illustrates the syntax only; it is not a complete generated glyph:

```text
<generated SVG>
<component-36><component><M><100><100><L><200><100><L><200><200><Z></component>
<component-2><component><M><300><100><L><350><100><L><350><200><Z></component>
</generated SVG>
```

Supported geometry commands are `M`, `L`, `C`, and `Z`. Coordinates use integer values in `[0, 511]`. Component labels such as `<component-36>` retain their checkpoint tokenizer representation and are **not assumed to be atomic added tokens**. The command and coordinate tokens must match the saved vocabulary exactly.

### Ordering and geometry preservation

1. Make contour closure explicit with `Z`.
2. Apply the established training-coordinate conversion: `min(511, max(0, int(value)))`.
3. For each contour, choose the smallest `(x, y)` anchor as its start and cyclically rotate the drawing sequence. Preserve the traversal direction and Bézier control points.
4. Sort contours by their smallest x coordinate and then smallest y coordinate, including control points when computing these extrema.
5. Validate closure, ordering, idempotence, and directed-segment equivalence against the quantized input.

Quantization precedes ordering because distinct fractional x values can become equal after integer conversion. Implicit straight edges represented by `Z` are made explicit when necessary before changing a contour start, avoiding a geometry change.

### Component instances versus the current adapter

The paper formulates Component-SVG in terms of **component instances**. The released decomposition adapter stores masks and paths in dictionaries keyed by **category ID**, merging predicted masks with the same restored ID. Consequently, distinct occurrences of the same category are not separately addressable in its JSONL schema. The generator can emit ordered component entries, but this does not make the decomposition manifest instance-preserving.

Users needing occurrence-level editing should extend the mask and JSONL formats with separate instance IDs rather than infer them from category-ID dictionaries. The release does not claim that this adapter reproduces every instance-level detail of the paper’s data pipeline.

## 2. Constructing component vectors

The research pipeline first uses manual component skeleton annotations to build a seed set of Component-SVGs. Rasterized component contours supervise a mask predictor. Predicted masks and original font outlines then enable larger-scale SVG decomposition and filtering.

The current release starts from user-supplied fonts and a supplied segmentation checkpoint:

1. `export-font` converts font outlines into aligned PNG/SVG pairs. Quadratic font curves are converted to cubic Bézier curves, with a shared coordinate transform for raster and vector outputs.
2. `segment` obtains anonymous instance masks from the one-class YOLO checkpoint and restores category IDs using character-specific geometric templates. Optional probability fields contribute spatial matching evidence.
3. The masks, boxes, and assignments are saved independently. White pixels denote component foreground.
4. `vectorize` loads this manifest without rerunning the predictor. The original ray/mask assignment algorithm separates curves and uses box/nearest-point fallbacks where needed. Missing expected categories produce an explicit error.
5. Paths are normalized and exported as per-component SVG/PNG plus JSONL labels.

**Adapter distinction:** the manuscript describes category-labeled mask prediction at the method level. This release uses the existing one-class checkpoint interface plus template-based category restoration. It does not include segmentation training, seed annotation tooling, or the full corpus construction and filtering suite.

## 3. Unified raster–vector generation

![Data construction and unified raster-vector generation](../assets/framework.png)

The model conditions on a target content glyph image and several images from the desired font style. Content and style encoders map these conditions into the Transformer embedding space. The paper builds on Janus-Pro-1B and uses a VQ image tokenizer/decoder for the raster segment.

Generation follows this order:

```text
content conditions + style conditions → image tokens → Component-SVG tokens
```

Image tokens provide dense visual guidance before the model predicts commands, coordinates, component labels, and contour structure. The generated raster and vector outputs are separately inspectable.

### Inference implementation

- The content image and reference images use the supplied SigLIP preprocessing configuration.
- The style encoder processes the references, and the existing model aggregates their features by averaging.
- The prompt contains 196 content slots and 196 style slots; the raster segment contains 576 image tokens, decoded to a 384×384 image in this implementation.
- Image tokens use temperature/top-k sampling. The language-model cache is preserved, then the two suffix tags before the SVG segment are prefetched before SVG decoding.
- The SVG segment uses greedy decoding (`beam=1`) or beam search. It does not use image-sampling temperature.
- Only a blank image placeholder is passed through the legacy processor to construct the prompt slots. **No target image pixels or target SVG tokens are forwarded to condition generation.**
- The saved tokenizer backend, special token IDs, ordinary text encoding, and decoding are checked before inference.

The output SVG uses `data-component-id` attributes to retain component labels in editable paths. Its preview uses colors for inspection; those colors are not font outlines or a separate quality metric.

## 4. Progressive training described in the paper

The manuscript describes progressive training: glyph image generation, whole-glyph SVG generation on a component-covering character set, and subsequent component-image/Component-SVG generation, followed by larger-scale training. The paper describes expansion to 6,763 characters and approximately six million filtered Component-SVG samples.

Those counts describe the research corpus, **not data distributed by this repository**. Full progressive training, the style encoder’s contrastive pretraining, corpus reconstruction, and paper evaluation are not yet included. The earlier local seven-font fine-tuning experiments are also not a substitute for reproducing the paper-scale model.

## 5. Evaluation and limitations

The paper studies seen/unseen font and character conditions, including unseen-font seen-character and unseen-font unseen-character generation. Its evaluation considers rasterized glyph quality and structural/vector reliability.

This release provides software smoke tests, not the paper’s benchmark runner or final results tables. In particular:

- A syntactically valid, renderable SVG can still have wrong characters, component labels, topology, or local style.
- Connected components may be incorrectly separated; generated raster guidance can contain low-contrast artifacts.
- Template matching is limited by coverage and the supplied checkpoint. Probability fields are optional here, which can change assignments compared with the complete auxiliary-asset configuration.
- TTF tight-bbox export may differ from historical training-image normalization and affect style quality.
- Repeated category instances are merged by the decomposition adapter’s dictionaries.

For tested cases and environment boundaries, see [VALIDATION.md](VALIDATION.md). For practical failures and diagnosis, see [TROUBLESHOOTING.md](TROUBLESHOOTING.md).
