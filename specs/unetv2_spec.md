# UNET_V2 SPEC

## DESCRIPTION

This spec provides information on a new model, `unet_v2`, which needs to be implemente dinto the codebase. It is based on a satndard U-net architecture.

## ARCHITECTURE

The model consists of an encoder-decoder standard U-net model.

### INPUT DATA REQUIREMENTS

The model requires that every sample of training data contain an input image and a corresponding GT label.

**Input image requirements**: an input image must be resized to 512x512 WxH. It should also be grayscale and have the dimensionality of `BxHxW`, where `B` is a batch dimension. It should also be already normalized to 0.0-1.0 range. At traiing time, random augmentaiton already used in this project should also be applied to it. All these perturbations must be applied in the dataset object: resizing, grayscaling and normalization must be performed when reading data into RAM from diskspace, and random augmentations must be applied when a portion of data is read by dataloader through the ``__getitem__()` method.

**Input labels requirements**: input GT labels originally are 16-bit 1-channel PNG files with GT labels in index map format, where every instance's pixels are denoted by a distinct positive integer value, and the background pixels are denoted by 0-valued pixels. Resize these maps to 512x512 using nearest-neighbor interpolation before deriving the semantic labels. Convert them to 3-class semantic segmentation maps with the following pixel meanings:
* `0` pixels denote the background;
* `1` pixels denote the foreground objects (i.e., pixels belonging to cell instances), except for the object's borders;
* `2` pixels denote an object's border. For each instance, let `M0` be its binary mask and obtain `M1`, `M2`, and `M3` by eroding the preceding mask with a 3x3 kernel once per step. The three inward border layers are `M0 - M1` (outermost), `M1 - M2` (second), and `M2 - M3` (innermost). Their union is the instance's approximately 3-pixel-thick border; exact thickness can vary with digital geometry. Assign the union of all instance borders to class `2`, remaining instance pixels to class `1`, and pixels outside all instances to class `0`. If an instance is too small to retain an interior after erosion, all of its pixels are border pixels.

### LOSS

Train with the sum of multiclass focal loss and multiclass Dice loss:

`L_total = 1.0 * L_focal + 1.0 * L_dice`

Both loss coefficients are initially `1.0`. The model should produce three class logits per pixel; apply softmax across classes. Focal loss uses the integer class map as its target and starts with focusing parameter `gamma = 2`.

Apply a spatial weight map to the focal loss: use weight `1.0` for pixels outside class `2`, `1.0` for the outermost border layer, `0.85` for the second layer, and `0.75` for the innermost layer. Multiply each pixel's focal-loss contribution by its map weight.

Compute Dice loss per class for classes `1` and `2`, then average the two class losses. Use the same spatial weights for the class-`2` Dice calculation: in the weighted Dice numerator and denominator, weight pixels in the three ground-truth border layers by `1.0`, `0.85`, and `0.75`, respectively, and use weight `1.0` elsewhere. Class-`1` Dice is unweighted.

### BACKBONE

Model backbone, which is its core part, should be implemented as a standard U-net model for 3-class classification.

**Logits**: During training and inference, the model outputs logits with shape `Bx3xHxW`, where `B` is the batch size, `H` and `W` are the image height and width, and the dimension of size `3` contains one logit channel for each semantic class: `0` (background), `1` (cell interior), and `2` (cell border).

**Final predictions**: Apply softmax along the class dimension (dimension `1`) to convert the logits into per-class probabilities. Take `argmax` along that same dimension to select the most probable class at each pixel. This produces a class-ID map with shape `BxHxW` and values:
* `0`-pixels denote the background;
* `1`-pixels denote the cell instances (except for the instance's borders);
* `2`-pixels denote the instance's border.