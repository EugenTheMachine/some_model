"""Unit and integration tests for the 3-class U-Net + connected-components baseline."""

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src.model import (
    BACKGROUND_CLASS,
    BOUNDARY_CLASS,
    INTERIOR_CLASS,
    InstanSegModel,
    ThreeClassSegmentationLoss,
    UNet_3Class_CC,
    build_three_class_targets,
    eval_three_class_epoch,
    profile_model,
    reconstruct_three_class_instances,
)
from src.model.utils import load_config


def test_target_generation_empty_mask_is_all_background():
    mask = np.zeros((16, 16), dtype=np.int32)
    target = build_three_class_targets(mask)

    assert target.shape == (16, 16)
    assert np.all(target == BACKGROUND_CLASS)


def test_target_generation_single_instance_has_no_boundary():
    mask = np.zeros((16, 16), dtype=np.int32)
    mask[3:12, 4:13] = 7
    original = mask.copy()

    target = build_three_class_targets(mask)

    assert np.array_equal(mask, original)
    assert set(np.unique(target).tolist()) == {BACKGROUND_CLASS, INTERIOR_CLASS}
    assert np.all(target[3:12, 4:13] == INTERIOR_CLASS)


def test_target_generation_adjacent_instances_mark_both_sides_only_at_interface():
    mask = np.zeros((10, 12), dtype=np.int32)
    mask[2:8, 2:6] = 1
    mask[2:8, 6:10] = 2

    target = build_three_class_targets(mask)

    # Shared vertical interface columns 5 (instance 1) and 6 (instance 2).
    assert np.all(target[2:8, 5] == BOUNDARY_CLASS)
    assert np.all(target[2:8, 6] == BOUNDARY_CLASS)
    # External contours facing background remain interior.
    assert np.all(target[2, 2:5] == INTERIOR_CLASS)
    assert np.all(target[7, 2:5] == INTERIOR_CLASS)
    assert np.all(target[2:8, 2] == INTERIOR_CLASS)
    assert np.all(target[2:8, 9] == INTERIOR_CLASS)
    assert np.all(target[mask == 0] == BACKGROUND_CLASS)


def test_target_generation_diagonal_contact_uses_8_neighborhood():
    mask = np.zeros((6, 6), dtype=np.int32)
    mask[1:3, 1:3] = 10
    mask[3:5, 3:5] = 20

    target = build_three_class_targets(mask)

    assert target[2, 2] == BOUNDARY_CLASS
    assert target[3, 3] == BOUNDARY_CLASS
    assert target[1, 1] == INTERIOR_CLASS
    assert target[4, 4] == INTERIOR_CLASS


def test_target_generation_preserves_16bit_instance_ids():
    mask = np.zeros((8, 8), dtype=np.uint16)
    mask[1:4, 1:4] = 50000
    mask[1:4, 4:7] = 65535
    snapshot = mask.copy()

    target = build_three_class_targets(mask)

    assert np.array_equal(mask, snapshot)
    assert np.all(target[1:4, 3] == BOUNDARY_CLASS)
    assert np.all(target[1:4, 4] == BOUNDARY_CLASS)
    assert np.all(target[1:4, 1:3] == INTERIOR_CLASS)
    assert np.all(target[1:4, 5:7] == INTERIOR_CLASS)


def test_target_generation_boundary_radius_expands_only_within_touching_instances():
    mask = np.zeros((8, 12), dtype=np.int32)
    mask[1:7, 1:5] = 1
    mask[1:7, 5:8] = 2
    mask[1:7, 9:11] = 3  # Isolated from instances 1 and 2 by background column 8.

    target = build_three_class_targets(mask, boundary_radius=2)

    assert np.all(target[mask == 0] == BACKGROUND_CLASS)
    # Instance 3 has no touching neighbor so it remains entirely interior.
    assert np.all(target[1:7, 9:11] == INTERIOR_CLASS)
    # Expansion moves 1 extra pixel inward into instances 1 (col 3) and 2 (col 6).
    assert np.all(target[1:7, 3:7] == BOUNDARY_CLASS)
    assert np.all(target[1:7, 1:3] == INTERIOR_CLASS)


def test_target_generation_rejects_invalid_boundary_radius():
    mask = np.zeros((4, 4), dtype=np.int32)
    with pytest.raises(ValueError, match="boundary_radius"):
        build_three_class_targets(mask, boundary_radius=0)


def test_reconstruction_empty_interior_produces_all_zeros():
    logits = torch.zeros((3, 8, 8), dtype=torch.float32)
    logits[BACKGROUND_CLASS] = 5.0
    logits[BOUNDARY_CLASS, 2:6, 2:6] = 10.0

    instances = reconstruct_three_class_instances(logits)

    assert instances.shape == (8, 8)
    assert np.all(instances == 0)


def test_reconstruction_separates_disconnected_interiors_and_leaves_boundary_zero():
    logits = torch.full((3, 10, 10), -10.0)
    logits[BACKGROUND_CLASS] = 5.0
    # Connected region 1.
    logits[INTERIOR_CLASS, 1:4, 1:4] = 10.0
    # Boundary band separating region 1 and region 2.
    logits[BOUNDARY_CLASS, 1:4, 4] = 10.0
    # Connected region 2.
    logits[INTERIOR_CLASS, 1:4, 5:8] = 10.0

    instances = reconstruct_three_class_instances(logits, connectivity=8)

    assert set(np.unique(instances).tolist()) == {0, 1, 2}
    assert np.all(instances[1:4, 4] == 0)
    assert np.all(instances[instances > 0] > 0)
    assert np.all(instances[1:4, 1:4] == 1)
    assert np.all(instances[1:4, 5:8] == 2)


def test_reconstruction_connectivity_4_vs_8_diagonal_behavior():
    logits = torch.full((3, 6, 6), -10.0)
    logits[BACKGROUND_CLASS] = 5.0
    logits[INTERIOR_CLASS, 1, 1] = 10.0
    logits[INTERIOR_CLASS, 2, 2] = 10.0

    inst_8 = reconstruct_three_class_instances(logits, connectivity=8)
    inst_4 = reconstruct_three_class_instances(logits, connectivity=4)

    assert set(np.unique(inst_8).tolist()) == {0, 1}
    assert set(np.unique(inst_4).tolist()) == {0, 1, 2}


def test_reconstruction_does_not_fill_holes_or_filter_by_default():
    logits = torch.full((3, 7, 7), -10.0)
    logits[BACKGROUND_CLASS] = 5.0
    logits[INTERIOR_CLASS, 1:5, 1:5] = 10.0
    # Interior hole predicted as boundary (must remain 0).
    logits[INTERIOR_CLASS, 2, 2] = -10.0
    logits[BOUNDARY_CLASS, 2, 2] = 20.0
    # Single isolated interior pixel (must not be silently filtered at min_component_area=0).
    logits[INTERIOR_CLASS, 6, 6] = 10.0

    instances = reconstruct_three_class_instances(logits)

    assert instances[2, 2] == 0
    assert instances[6, 6] > 0
    assert set(np.unique(instances).tolist()) == {0, 1, 2}


def test_model_outputs_raw_3class_logits_and_loss_handles_no_boundary_pixels():
    model = UNet_3Class_CC(in_channels=1, channels=(4, 8, 16))
    images = torch.randn(2, 1, 32, 32)
    # Single instance -> zero boundary pixels in targets.
    labels = torch.zeros((2, 1, 32, 32), dtype=torch.int32)
    labels[:, :, 8:24, 8:24] = 1

    logits = model(images)
    loss_fn = ThreeClassSegmentationLoss()
    loss = loss_fn(logits, labels)
    loss.backward()

    assert logits.shape == (2, 3, 32, 32)
    # Raw logits are unconstrained (not forced into [0, 1]).
    assert logits.min().item() < 0 or logits.max().item() > 1
    assert torch.isfinite(loss)
    assert loss_fn.last_components["boundary_freq"] == 0.0
    assert model.output.weight.grad is not None
    assert torch.count_nonzero(model.output.weight.grad) > 0


def test_loss_accepts_direct_semantic_targets_and_bfloat16_autocast():
    logits = torch.randn(2, 3, 16, 16, requires_grad=True)
    semantic_targets = torch.zeros((2, 16, 16), dtype=torch.int64)
    semantic_targets[:, 4:12, 4:12] = INTERIOR_CLASS

    loss_fn = ThreeClassSegmentationLoss(
        class_weights=(1.0, 1.0, 2.0),
        targets_are_semantic=True,
    )
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        loss = loss_fn(logits, semantic_targets)
    loss.backward()

    assert torch.isfinite(loss)
    assert logits.grad is not None


def test_checkpoint_save_load_preserves_inference_output(tmp_path):
    model = UNet_3Class_CC(in_channels=1, channels=(4, 8, 16))
    model.eval()
    inputs = torch.randn(1, 1, 32, 32)
    with torch.no_grad():
        logits_before = model(inputs)
        instances_before = model.reconstruct_instances(logits_before)

    ckpt_path = tmp_path / "model.pt"
    torch.save({"model_state_dict": model.state_dict()}, ckpt_path)

    restored = UNet_3Class_CC(in_channels=1, channels=(4, 8, 16))
    restored.load_state_dict(torch.load(ckpt_path, map_location="cpu")["model_state_dict"])
    restored.eval()
    with torch.no_grad():
        logits_after = restored(inputs)
        instances_after = restored.reconstruct_instances(logits_after)

    assert torch.allclose(logits_before, logits_after)
    assert np.array_equal(instances_before, instances_after)


def test_config_loads_experiment_yaml_and_validates_three_class_options():
    repo_root = Path(__file__).resolve().parents[1]
    cfg = load_config(repo_root / "configs" / "unet_3class_cc_interior_baseline.yaml")

    assert cfg["meta"]["experiment_name"] == "unet_3class_cc_interior_baseline"
    assert cfg["model"]["model_name"] == "unet_3class_cc"
    assert cfg["model"]["num_classes"] == 3
    assert cfg["model"]["boundary_radius"] == 1
    assert cfg["model"]["boundary_neighborhood"] == 8
    assert cfg["model"]["connectivity"] == 8
    assert cfg["model"]["minimum_instance_area"] == 0
    assert cfg["model"]["class_weights"] == [1.0, 1.0, 1.0]

    with pytest.raises(ValueError, match="boundary_neighborhood"):
        load_config(overrides={"boundary_neighborhood": 4})
    with pytest.raises(ValueError, match="class_weights"):
        load_config(overrides={"class_weights": [1.0, 1.0]})
    with pytest.raises(ValueError, match="cross_entropy_weight"):
        load_config(overrides={"cross_entropy_weight": 0.0, "dice_weight": 0.0})


def test_eval_three_class_epoch_reports_semantic_boundary_instance_and_coverage():
    labels = torch.zeros((1, 1, 16, 16), dtype=torch.int32)
    labels[0, 0, 2:14, 2:8] = 1
    labels[0, 0, 2:14, 8:14] = 2

    gt_sem = build_three_class_targets(labels)
    perfect_logits = torch.full((1, 3, 16, 16), -20.0)
    for cls_id in (BACKGROUND_CLASS, INTERIOR_CLASS, BOUNDARY_CLASS):
        perfect_logits[0, cls_id][gt_sem[0] == cls_id] = 20.0

    class FixedLogitModel(UNet_3Class_CC):
        def forward(self, inputs):
            return perfect_logits.expand(inputs.shape[0], -1, -1, -1)

    model = FixedLogitModel(in_channels=1, channels=(4, 8, 16))
    metrics = eval_three_class_epoch(
        model,
        torch.device("cpu"),
        [(torch.zeros((1, 1, 16, 16)), labels)],
        ThreeClassSegmentationLoss(),
    )

    assert metrics["boundary_f1"] == pytest.approx(1.0, abs=1e-6)
    assert metrics["macro_dice"] == pytest.approx(1.0, abs=1e-6)
    assert metrics["object_f1"] == pytest.approx(1.0, abs=1e-6)
    assert metrics["object_ap50"] == pytest.approx(1.0, abs=1e-6)
    # Each predicted interior has 60/72 = 0.8333 IoU with its GT instance,
    # matching 7 of the 10 IoU thresholds [0.50..0.95].
    assert metrics["object_ap50_95"] == pytest.approx(0.7, abs=1e-6)
    assert metrics["object_aji"] == pytest.approx(60 / 72, abs=1e-6)
    assert metrics["object_pq"] == pytest.approx(60 / 72, abs=1e-6)
    # Boundary pixels (2 * 12 = 24 out of 144 foreground pixels) remain unassigned.
    assert metrics["pixel_coverage"] == pytest.approx(120 / 144, abs=1e-6)
    assert metrics["gt_foreground_unassigned_fraction"] == pytest.approx(24 / 144, abs=1e-6)
    assert metrics["gt_interior_coverage"] == pytest.approx(1.0, abs=1e-6)
    assert metrics["gt_boundary_coverage"] == pytest.approx(0.0, abs=1e-6)


def test_facade_end_to_end_three_class_cc_trains_evaluates_and_visualizes(tmp_path, monkeypatch):
    import src.model.model as model_module

    data_dir = tmp_path / "data"
    for split in ("train", "val", "test"):
        img_dir = data_dir / split / "images"
        msk_dir = data_dir / split / "masks"
        img_dir.mkdir(parents=True)
        msk_dir.mkdir(parents=True)
        for index in range(2):
            image = np.full((32, 32), 40 + index * 15, dtype=np.uint8)
            image[4:16, 4:16] = 180
            image[4:16, 16:28] = 200
            mask = np.zeros((32, 32), dtype=np.uint16)
            mask[4:16, 4:16] = 40000
            mask[4:16, 16:28] = 50000
            Image.fromarray(image).save(img_dir / f"{split}_{index}.png")
            Image.fromarray(mask).save(msk_dir / f"{split}_{index}.png")

    monkeypatch.setattr(model_module, "PROJECT_ROOT", tmp_path)

    facade = InstanSegModel(
        data_dir=str(data_dir),
        experiment_name="three_class_cc_integration",
        model_name="unet_3class_cc",
        num_classes=3,
        imgsz=32,
        batch_size=1,
        epochs=2,
        warmup_epochs=0,
        num_workers=0,
        input_channels=1,
        dim_in=1,
        unet_channels=[4, 8, 16],
        save_visualizations=True,
        visualization_samples=2,
    )
    history = facade.train()
    eval_metrics = facade.eval(subset="test")

    run_dir = tmp_path / "runs" / "three_class_cc_integration"
    assert len(history) == 2
    assert isinstance(facade.model, UNet_3Class_CC)
    assert (run_dir / "config.yaml").is_file()
    assert (run_dir / "metrics.csv").is_file()
    assert (run_dir / "checkpoints" / "best.pt").is_file()
    assert (run_dir / "checkpoints" / "last.pt").is_file()
    assert (run_dir / "visualizations" / "val" / "metadata.json").is_file()
    assert (run_dir / "visualizations" / "test" / "metadata.json").is_file()
    assert len(list((run_dir / "visualizations" / "test").glob("*.png"))) == 2
    assert {
        "loss",
        "ce_loss",
        "dice_loss",
        "boundary_f1",
        "macro_dice",
        "macro_iou",
        "object_f1",
        "object_ap50",
        "object_ap50_95",
        "object_aji",
        "object_pq",
        "pixel_coverage",
        "gt_foreground_unassigned_fraction",
    } <= eval_metrics.keys()

    profile = profile_model(facade.model, input_shape=(1, 1, 32, 32), warmup=1, runs=2)
    assert profile["total_parameters"] > 0

    reloaded = InstanSegModel(run_dir / "checkpoints" / "best.pt")
    reloaded_metrics = reloaded.eval(subset="test", data_dir=str(data_dir))
    assert reloaded_metrics["loss"] == pytest.approx(eval_metrics["loss"], abs=1e-5)
