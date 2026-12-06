# Implementation Specification: Three-Class U-Net with Connected-Component Instance Reconstruction

**Experiment ID:** `unet_3class_cc_interior_baseline`\
**Purpose:** Establish a simple, reproducible baseline for cell instance
segmentation by learning cell interiors and inter-cell boundaries with
semantic segmentation, then reconstructing instances using
connected-component labeling.

------------------------------------------------------------------------

## 1. Objective and scope

Implement a classical U-Net that performs **three-class semantic
segmentation**:

1.  Background
2.  Cell interior
3.  Inter-cell boundary

At inference time, retain only pixels predicted as **cell interior** and
apply connected-component labeling (CCL). Each connected component
becomes one predicted cell instance.

This experiment deliberately tests the simplest boundary-removal
strategy. It is an **interior-only baseline**, not a complete cell-mask
reconstruction method.

### Explicitly out of scope

Do not implement any of the following in this experiment:

-   Watershed or marker-controlled watershed
-   Distance transforms or Voronoi assignment
-   Geodesic pixel assignment
-   Flow fields or centroid/direction prediction
-   Embeddings, affinities, instance slots, or clustering heads
-   Boundary-pixel reassignment
-   Instance-level refinement, merging, or splitting heuristics
-   Architectural attention modules or other U-Net modifications

Do not add these as fallback mechanisms. The purpose is to measure what
the three-class prediction plus connected components can achieve on its
own.

------------------------------------------------------------------------

## 2. Expected inputs and existing-project integration

Before implementation, inspect the existing repository and reuse its
established:

-   Dataset loading and train/validation/test split
-   Image preprocessing and normalization
-   Classical U-Net implementation, if one already exists
-   Training loop, checkpointing, logging, and reproducibility utilities
-   Evaluation conventions and metric implementations

Do not silently change the dataset split, image resolution,
preprocessing, or training budget relative to the project's existing
U-Net baseline.

### Dataset assumptions

The target dataset is LIVECell-style brightfield microscopy with
instance-labelled masks.

-   Each image is a single-channel brightfield image, unless the
    existing loader explicitly uses another representation.
-   Each ground-truth mask is an integer label map of shape `(H, W)`.
-   `0` denotes background.
-   Each positive integer denotes one cell instance.
-   Masks may be stored as 16-bit PNGs. Preserve their integer labels
    when loading; do not convert them to 8-bit.
-   The number of instances is variable between images.

Do not treat the mask as a binary image and do not normalize or rescale
its instance IDs.

If the repository's actual data format differs, adapt the loader while
preserving the semantics above and document the change.

------------------------------------------------------------------------

## 3. Ground-truth semantic target generation

Convert each instance-labelled mask `M` into a three-class semantic
target `T`.

Use the following class IDs consistently:

  ------------------------------------------------------------------------
                      Class ID Name                  Meaning
  ---------------------------- --------------------- ---------------------
                           `0` Background            Pixel belongs to no
                                                     cell

                           `1` Interior              Pixel belongs to a
                                                     cell and is not part
                                                     of an inter-instance
                                                     boundary band

                           `2` Boundary              Pixel belongs to a
                                                     cell and is adjacent
                                                     to a different cell
                                                     instance
  ------------------------------------------------------------------------

### 3.1 Boundary definition

The boundary class must represent **interfaces between distinct cells**,
not the outer contour of each cell against background.

For each foreground pixel `p` with instance ID `M[p] = i > 0`:

-   Mark `p` as boundary if at least one pixel in its 8-neighbourhood
    has a different positive instance ID `j`, where `j != i`.
-   Otherwise mark `p` as interior.

Do not mark a pixel as boundary merely because one or more neighbours
are background (`0`).

This creates a one-pixel, instance-side boundary band along contacts
between different labelled cells. Both sides of a shared interface are
marked as boundary.

Use an 8-neighbourhood for this target-generation rule. Implement it
without changing the original instance map. It must work with 16-bit
labels and arbitrary positive instance IDs.

### 3.2 Configurable boundary thickness

Implement `boundary_radius` as a configuration parameter, with default
value `1` pixel.

-   `1` means the one-pixel interface band defined above.
-   Values greater than `1` may expand the interface band inward within
    each of the two touching instances.
-   Expansion must never cross into background or into a third instance.
-   Do not expand boundaries along the external cell-background contour.

The default experiment must use `boundary_radius: 1`. Any other radius
is a separate ablation and must be recorded in the experiment
configuration.

If a robust, instance-constrained expansion is not already available,
implement radius `1` first and reject unsupported values rather than
silently applying an incorrect global dilation.

### 3.3 Target-generation requirements

-   Return an integer semantic mask of shape `(H, W)` with values only
    in `{0, 1, 2}`.
-   Preserve the original mask.
-   Handle empty masks and images containing only one instance.
-   Handle touching instances, including diagonal contacts.
-   Add unit tests for these cases.
-   Optionally save visual overlays for a few samples to verify that the
    boundary class appears only between touching instances.

**Important:** Do not derive the boundary class from the outer contour
of the union foreground mask. That would label external cell contours
and would not implement the intended target.

------------------------------------------------------------------------

## 4. Model architecture

Use a **classical U-Net** with the same encoder/decoder depth, channel
widths, convolution blocks, normalization, and upsampling strategy as
the project's existing classical U-Net baseline.

Only change the final segmentation head:

-   Input: existing U-Net decoder feature map
-   Output channels: `3`
-   Output tensor shape: `(B, 3, H, W)`

The model must return raw logits. Apply softmax only when probabilities
are needed for inference, visualization, or probability-based metrics.

Do not add auxiliary heads, attention, residual pathways, pretrained
encoders, or other architectural changes.

If no classical U-Net exists in the repository, implement a conventional
symmetric U-Net and document its exact channel widths, depth,
normalization, and upsampling choices in the experiment
README/configuration.

------------------------------------------------------------------------

## 5. Training

### 5.1 Labels and loss

Train with the three-class semantic target from Section 3.

Use a weighted combination of multiclass cross-entropy and multiclass
soft Dice:

\[ `\mathcal{L}`{=tex} =
`\lambda`{=tex}*{`\mathrm{CE}`{=tex}}`\mathcal{L}`{=tex}*{`\mathrm{CE}`{=tex}} +
`\lambda`{=tex}*{`\mathrm{Dice}`{=tex}}`\mathcal{L}`{=tex}*{`\mathrm{Dice}`{=tex}}
\]

Default weights:

``` yaml
loss:
  cross_entropy_weight: 1.0
  dice_weight: 1.0
  class_weights: [1.0, 1.0, 1.0]
```

Use class-index targets for cross-entropy. Implement Dice over the three
semantic classes using softmax probabilities and one-hot targets.
Exclude no class by default; background, interior, and boundary all
contribute.

The class weights must be configurable because boundary pixels are
expected to be less frequent. Do not silently choose aggressive weights.
First run the equal-weight baseline above, log the class pixel
frequencies, and then evaluate boundary reweighting as a separately
identified ablation if needed.

Handle images with no boundary pixels without producing NaN values.

### 5.2 Training protocol

-   Reuse the existing project's optimizer, scheduler, batch size, epoch
    count, early stopping, mixed-precision, and augmentation settings
    wherever possible.
-   Keep the same data split and training budget as the comparable
    binary U-Net baseline.
-   Ensure geometric augmentations are applied identically to the image
    and semantic target.
-   Use nearest-neighbour interpolation for categorical masks during
    resizing and geometric transformations.
-   Never apply image-intensity normalization or interpolation to class
    IDs.
-   Seed all relevant random number generators using the project's
    established seed.
-   Save the best checkpoint according to validation **instance-level**
    performance if the evaluation pipeline supports it. If training-time
    instance evaluation is too expensive, use validation semantic loss
    for checkpoint selection and clearly report that choice. Do not
    select checkpoints using test metrics.

### 5.3 Logging

Log at minimum:

-   Training and validation total loss
-   Cross-entropy and Dice loss separately
-   Per-class pixel frequency in the training targets
-   Per-class semantic Dice/IoU on validation data
-   Boundary precision, recall, and F1 on validation data
-   Validation instance metrics after connected-component reconstruction
-   Learning rate, epoch time, and total training time
-   Peak GPU memory, if already supported by the project

------------------------------------------------------------------------

## 6. Inference and instance reconstruction

The reconstruction algorithm must be deterministic and must not use
ground-truth masks.

For each image:

1.  Run the model to obtain logits of shape `(3, H, W)`.

2.  Apply softmax along the class dimension to obtain class
    probabilities.

3.  Assign each pixel the class with the highest probability using
    `argmax`.

4.  Construct a binary interior mask:

    ``` python
    interior_mask = (predicted_class == INTERIOR)
    ```

5.  Run connected-component labeling on `interior_mask`.

6.  Return the component label map as the predicted instance
    segmentation.

### 6.1 Connected-component connectivity

Use **8-connectivity** as the default for the baseline. Make
connectivity configurable (`4` or `8`) so it can be tested as a separate
post-processing ablation. The default result must use 8-connectivity.

Do not perform any boundary-pixel reassignment. Pixels predicted as
background or boundary remain unassigned (`0`) in the final instance
map.

Do not fill holes, dilate components, erode components, merge nearby
components, split large components, or remove small components by
default.

If a minimum component area filter is implemented for diagnostic
purposes, its default must be disabled (`min_component_area: 0`) and its
use must be explicitly recorded.

### 6.2 Output requirements

-   Output an integer instance map of shape `(H, W)`.
-   `0` means unassigned pixel (including predicted background and
    boundary).
-   Positive integers are unique predicted component IDs within that
    image.
-   Ensure IDs are consecutive or otherwise valid for the project's
    evaluation code.
-   Preserve the original image dimensions.
-   Do not confuse semantic class IDs with final instance IDs.

------------------------------------------------------------------------

## 7. Evaluation

Evaluate semantic prediction quality and reconstructed instance quality
separately. Good semantic scores do not imply good instance
segmentation.

### 7.1 Semantic metrics

Report on validation and test sets:

-   Per-class Dice
-   Per-class IoU
-   Per-class precision and recall
-   Macro-averaged semantic Dice/IoU
-   Boundary precision, recall, and F1

For boundary metrics, compare predicted boundary pixels (`class 2`) with
the generated ground-truth boundary target. State whether the metric
uses exact pixel overlap or a tolerance-based boundary match. Use exact
pixel overlap as the primary result unless the existing project has an
established boundary metric.

### 7.2 Instance metrics

Run the connected-component reconstruction on predictions and compare
the resulting instance maps with the original ground-truth instance
maps.

Report the metrics already used by the project, including where
available:

-   Object-level precision, recall, and F1
-   AP@50
-   AP@50--95
-   Aggregated Jaccard Index (AJI or AJI+; state which implementation is
    used)
-   Panoptic Quality (PQ)

Use the project's established matching thresholds and metric
implementations for fair comparison with prior experiments. Document any
deviations.

**Critical:** Do not evaluate reconstructed instances against the
three-class semantic target. Instance metrics must use the original
instance-labelled ground truth.

### 7.3 Pixel coverage diagnostic

Because this baseline intentionally leaves boundary pixels unassigned,
additionally report:

\[ `\text{Coverage}`{=tex} =
`\frac{\#\{\text{pixels assigned to a predicted instance}\}}`{=tex}
{#{`\text{ground-truth foreground pixels}`{=tex}}} \]

Also report the fraction of ground-truth foreground pixels left
unassigned. This helps quantify the cost of the interior-only design.

If useful, report coverage separately for ground-truth interior and
ground-truth boundary pixels.

### 7.4 Baseline comparison

Compare against the existing binary U-Net baseline using:

-   Identical train/validation/test split
-   Identical input preprocessing
-   Identical backbone capacity
-   Identical or clearly matched training budget
-   Identical instance evaluation code

Report parameter count, FLOPs/MACs if supported, inference time, and
peak memory using the same measurement procedure as the existing
experiments.

------------------------------------------------------------------------

## 8. Required visualizations

Save representative validation and test examples showing:

1.  Original brightfield image
2.  Original instance-labelled ground truth
3.  Generated three-class semantic target
4.  Predicted semantic class map
5.  Predicted interior-only binary mask
6.  Final connected-component instance map
7.  Overlay of final instances on the original image

Include examples of:

-   Isolated cells
-   Two touching cells
-   Dense groups of touching cells
-   Cells with irregular shapes
-   Cases where the predicted boundary is incomplete
-   Cases where a cell is fragmented into multiple connected components

Use consistent colors for semantic classes and distinct colors for
instance IDs. Include image identifiers in saved filenames or
accompanying metadata.

------------------------------------------------------------------------

## 9. Tests and acceptance criteria

Add automated tests for:

### Target generation

-   Empty instance map produces all-background semantic target.
-   Single-instance mask produces interior and background only; it must
    not produce an inter-instance boundary.
-   Two adjacent instances produce a boundary band on both sides of
    their interface.
-   Background-facing external contours are not marked as boundary.
-   Diagonal contacts are handled according to the specified
    8-neighbourhood rule.
-   16-bit instance IDs are preserved and do not overflow.

### Reconstruction

-   An empty interior mask produces an all-zero instance map.
-   One connected interior region produces one instance.
-   Two disconnected interior regions produce two instances.
-   Pixels predicted as boundary or background remain zero.
-   Connectivity setting changes behavior only as expected.
-   No post-processing operation silently fills or assigns boundary
    pixels.

### Model and training

-   Model output has exactly three channels.
-   Loss is finite for targets with no boundary pixels.
-   A forward/backward pass succeeds on a representative batch.
-   Checkpoint save/load preserves inference output.

### Completion criteria

The implementation is complete when:

-   Training and inference run end-to-end.
-   Semantic targets are verified visually and by tests.
-   Instance reconstruction follows Section 6 exactly.
-   Validation and test semantic and instance metrics are produced.
-   The required visualizations and experiment configuration are saved.
-   Results can be reproduced from the saved configuration and
    checkpoint.

Do not claim that the approach improves instance segmentation unless the
instance-level test metrics support that conclusion.

------------------------------------------------------------------------

## 10. Suggested configuration

Adapt naming to the repository's existing configuration format, but
preserve these semantics:

``` yaml
experiment:
  name: unet_3class_cc_interior_baseline
  seed: 42

model:
  architecture: classical_unet
  input_channels: 1
  output_channels: 3

targets:
  background_id: 0
  interior_id: 1
  boundary_id: 2
  boundary_radius: 1
  boundary_neighborhood: 8
  boundary_only_between_instances: true

loss:
  cross_entropy_weight: 1.0
  dice_weight: 1.0
  class_weights: [1.0, 1.0, 1.0]

reconstruction:
  method: connected_components
  connectivity: 8
  min_component_area: 0
  assign_boundary_pixels: false
  fill_holes: false
  morphological_refinement: false

evaluation:
  report_semantic_metrics: true
  report_boundary_metrics: true
  report_instance_metrics: true
  report_pixel_coverage: true
```

------------------------------------------------------------------------

## 11. Implementation report required from the agent

When finished, provide:

1.  Files created or modified, with a short explanation of each.
2.  Exact model architecture and output tensor shape.
3.  Exact boundary-target generation algorithm.
4.  Exact connected-component implementation and connectivity.
5.  Training command and configuration path.
6.  Evaluation command and configuration path.
7.  Best validation checkpoint location.
8.  Semantic, boundary, and instance-level validation/test results.
9.  Parameter count, computational cost, inference time, and memory
    measurements where available.
10. Links or paths to the required visualizations.
11. Any deviations from this specification and the reason for each.

If an implementation detail conflicts with existing repository
conventions, preserve the experiment's requirements above and explain
the adaptation rather than silently changing its behavior.

------------------------------------------------------------------------

## 12. Interpretation of this baseline

This experiment intentionally discards all pixels predicted as boundary.
Therefore, its final masks are expected to be incomplete and may have
lower pixel coverage than conventional instance segmentation methods.

That is intentional.

The experiment answers a narrow question:

> Can a classical U-Net learn to separate touching cells through
> explicit inter-instance boundary supervision, such that connected
> components of the predicted interiors recover useful cell instances?

It does **not** answer how to assign boundary pixels back to cells. That
is a separate subsequent experiment, and must not be added to this
implementation.
