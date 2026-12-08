"""High-level training, evaluation, and checkpointing façade for UNetV2."""

# pylint: disable=invalid-name

from __future__ import annotations

import json
import logging
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
import yaml
from torch import nn

from .unet_v2 import (
    UNetV2,
    UNetV2Loss,
    eval_unet_v2_epoch,
    save_unet_v2_visualizations,
)
from .unet_v3 import (
    UNetV3,
    UNetV3Loss,
    eval_unet_v3_epoch,
    save_unet_v3_visualizations,
)
from .utils import (
    DEFAULT_CONFIG_PATH,
    PROJECT_ROOT,
    create_logger,
    generated_experiment_name,
    load_checkpoint,
    load_config,
    restore_rng_state,
    rng_state,
    save_checkpoint,
    seed_everything,
    validate_config,
    write_history,
)

UNET_V2_NAMES = {
    "unet_v2",
    "unetv2",
    "UNetV2",
}
UNET_V3_NAMES = {"unet_v3", "unetv3", "UNetV3"}


class InstanSegModel:
    """Configuration-first façade for training, checkpointing, and evaluating UNetV2."""

    def __init__(
        self,
        config_or_checkpoint: str | Path | Mapping[str, Any] | None = None,
        **overrides: Any,
    ) -> None:
        self._config_path: Path | None = None
        self._checkpoint_path: Path | None = None
        self._checkpoint_config: Mapping[str, Any] | None = None
        self._constructor_overrides = dict(overrides)
        if isinstance(config_or_checkpoint, Mapping):
            self._constructor_overrides = {
                **dict(config_or_checkpoint),
                **self._constructor_overrides,
            }
        elif config_or_checkpoint is not None:
            supplied_path = Path(config_or_checkpoint).expanduser().resolve()
            if supplied_path.suffix.lower() in {".yaml", ".yml"}:
                self._config_path = supplied_path
            elif supplied_path.suffix.lower() in {".pt", ".pth", ".ckpt"}:
                self._checkpoint_path = supplied_path
                adjacent_config = supplied_path.parent / "config.yaml"
                if adjacent_config.is_file():
                    self._config_path = adjacent_config
                checkpoint = load_checkpoint(supplied_path, torch.device("cpu"))
                stored_config = checkpoint.get("config")
                if isinstance(stored_config, Mapping):
                    self._checkpoint_config = stored_config
            else:
                raise ValueError(
                    "Expected a YAML configuration or PyTorch checkpoint path."
                )

        config_source = self._config_path or DEFAULT_CONFIG_PATH
        base_overrides = dict(self._checkpoint_config or {})
        if self._constructor_overrides:
            for key, value in self._constructor_overrides.items():
                if isinstance(value, Mapping) and isinstance(
                    base_overrides.get(key), Mapping
                ):
                    base_overrides[key] = {
                        **base_overrides[key],
                        **value,
                    }
                else:
                    base_overrides[key] = value
        self.config = load_config(config_source, base_overrides)
        validate_config(self.config)
        if self.config["preprocessing"]["dim_in"] != self.config["model"]["input_channels"]:
            raise ValueError(
                "preprocessing.dim_in must match model.input_channels."
            )
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model: nn.Module | None = None
        self.history: list[dict[str, Any]] = []
        self.logger: logging.Logger | None = None
        self._initial_checkpoint: dict[str, Any] | None = None
        if self._checkpoint_path is not None:
            self._initial_checkpoint = load_checkpoint(
                self._checkpoint_path, self.device
            )

    def _load_effective_config(
        self, overrides: Mapping[str, Any]
    ) -> dict[str, dict[str, Any]]:
        """Merge checkpoint, constructor, prior-run, and call-time settings."""
        effective_overrides: dict[str, Any] = dict(self._checkpoint_config or {})
        for update in (self.config, self._constructor_overrides, overrides):
            for key, value in update.items():
                if isinstance(value, Mapping) and isinstance(
                    effective_overrides.get(key), Mapping
                ):
                    effective_overrides[key] = {
                        **effective_overrides[key],
                        **value,
                    }
                else:
                    effective_overrides[key] = value
        config = load_config(
            self._config_path or DEFAULT_CONFIG_PATH, effective_overrides
        )
        validate_config(config)
        if config["preprocessing"]["dim_in"] != config["model"]["input_channels"]:
            raise ValueError(
                "preprocessing.dim_in must match model.input_channels."
            )
        return config

    def _build_model(self, config: Mapping[str, Any] | None = None) -> nn.Module:
        """Construct the selected U-Net model."""
        effective = config or self.config
        model_config = effective["model"]
        model_name = model_config["model_name"]
        if model_name in UNET_V3_NAMES:
            return UNetV3(
                in_channels=model_config["input_channels"],
                channels=model_config["unet_channels"],
                embedding_dim=effective["unet_v3_loss"]["embedding_dim"],
            )
        if model_name not in UNET_V2_NAMES:
            raise ValueError(f"Unsupported or deprecated model_name: {model_name!r}.")
        return UNetV2(
            in_channels=model_config["input_channels"],
            channels=model_config["unet_channels"],
            num_classes=model_config["num_classes"],
        )

    def _prepare_data(
        self, config: Mapping[str, Any], *, training: bool
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        try:
            from ..dataset.dataset import Segmentation_Dataset
            from ..dataset.utils import load_dataset_splits
        except ImportError:
            from dataset.dataset import Segmentation_Dataset
            from dataset.utils import load_dataset_splits

        data_config = {
            **config["meta"],
            **config["preprocessing"],
            **config["training"],
        }
        splits = load_dataset_splits(data_config)
        size = (config["preprocessing"]["imgsz"],) * 2
        is_unet_v3 = config["model"]["model_name"] in UNET_V3_NAMES
        datasets: dict[str, Any] = {}
        for split_name, split_data in splits.items():
            images, masks, metadata = split_data
            if not images:
                datasets[split_name] = None
                continue
            datasets[split_name] = Segmentation_Dataset(
                images,
                masks,
                common_transforms=training and split_name == "train",
                metadata=metadata,
                size=size,
                dim_in=config["preprocessing"]["dim_in"],
                random_seed=config["preprocessing"]["seed"],
                mode="train" if training and split_name == "train" else "test",
                augmentation_type=config["preprocessing"]["augmentation_type"],
                channel_invariant=config["preprocessing"]["dim_in"] == 1,
                target_mode="instance" if is_unet_v3 else "unet_v2",
                border_thickness=config["model"]["border_thickness"],
            )
        return splits, datasets

    def _make_loaders(
        self,
        config: Mapping[str, Any],
        datasets: Mapping[str, Any],
        *,
        training: bool,
    ) -> tuple[dict[str, Any], dict[str, torch.Generator]]:
        from torch.utils.data import DataLoader, RandomSampler

        try:
            from ..dataset.dataset import collate_fn
            from ..dataset.utils import seed_worker
        except ImportError:
            from dataset.dataset import collate_fn
            from dataset.utils import seed_worker

        num_workers = config["training"]["num_workers"]
        batch_size = config["training"]["batch_size"]
        seed = config["preprocessing"]["seed"]
        loaders: dict[str, Any] = {}
        generators: dict[str, torch.Generator] = {}
        for index, (split, dataset) in enumerate(datasets.items()):
            if dataset is None:
                loaders[split] = None
                continue
            generator = torch.Generator()
            generator.manual_seed(seed + index)
            generators[split] = generator
            sample_count = None
            if split == "train" and training:
                sample_count = config["training"]["length_of_epoch"]
            if split == "test" and config["training"]["length_of_epoch"] is not None:
                sample_count = max(
                    1, int(config["training"]["length_of_epoch"] * 0.2)
                )
            sampler = RandomSampler(
                dataset,
                replacement=sample_count is not None,
                num_samples=sample_count,
                generator=generator,
            )
            loader_kwargs: dict[str, Any] = {
                "dataset": dataset,
                "batch_size": batch_size,
                "sampler": sampler,
                "generator": generator,
                "collate_fn": collate_fn,
                "num_workers": num_workers,
                "pin_memory": torch.cuda.is_available(),
                "persistent_workers": num_workers > 0,
                "worker_init_fn": seed_worker,
            }
            if num_workers > 0:
                loader_kwargs["prefetch_factor"] = 2
            loaders[split] = DataLoader(**loader_kwargs)
        return loaders, generators

    def train(self, **overrides: Any) -> list[dict[str, Any]]:
        """Run the full configured UNetV2 training experiment."""
        from .train import train_epoch

        config = self._load_effective_config(overrides)
        seed_everything(config["preprocessing"]["seed"])
        if config["meta"]["experiment_name"] is None:
            config["meta"]["experiment_name"] = generated_experiment_name()
        run_dir = PROJECT_ROOT / "runs" / config["meta"]["experiment_name"]
        checkpoint_dir = run_dir / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.logger = create_logger(run_dir / "train.log")
        self.logger.info("Experiment directory: %s", run_dir)
        self.logger.info("Effective configuration: %s", config)
        with (run_dir / "config.yaml").open("w", encoding="utf-8") as file:
            yaml.safe_dump(config, file, sort_keys=False)

        started = time.monotonic()
        split_data, datasets = self._prepare_data(config, training=True)
        if not split_data["train"][0]:
            raise ValueError("The training split contains no image/mask pairs.")
        self.logger.info(
            "Data loaded: train=%d val=%d test=%d",
            len(split_data["train"][0]),
            len(split_data["val"][0]),
            len(split_data["test"][0]),
        )
        loaders, generators = self._make_loaders(
            config, datasets, training=True
        )
        self.logger.info("Data loaders and preprocessing initialized.")

        self.model = self._build_model(config).to(self.device)
        is_unet_v3 = config["model"]["model_name"] in UNET_V3_NAMES
        loss_fn = (
            self._build_unet_v3_loss(config["unet_v3_loss"])
            if is_unet_v3
            else self._build_unet_v2_loss(config["model"])
        )

        base_lr = config["optimizer"]["learning_rate"]
        optimizer_config = config["optimizer"]
        if optimizer_config["type"] == "SGD":
            optimizer: torch.optim.Optimizer = torch.optim.SGD(
                self.model.parameters(),
                lr=base_lr,
                momentum=optimizer_config["momentum"],
                weight_decay=optimizer_config["weight_decay"],
            )
        else:
            optimizer = torch.optim.AdamW(
                self.model.parameters(),
                lr=base_lr,
                weight_decay=optimizer_config["weight_decay"],
            )
        amp_enabled = config["training"]["amp"] and self.device.type == "cuda"
        if config["training"]["amp"] and not amp_enabled:
            self.logger.info("AMP requested but CUDA is unavailable; using full precision.")
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
        self.logger.info(
            "Device=%s optimizer=%s learning_rate=%s AMP=%s",
            self.device,
            optimizer_config["type"],
            base_lr,
            amp_enabled,
        )

        history: list[dict[str, Any]] = []
        best_val_loss = float("inf")
        patience_count = 0
        start_epoch = 1
        checkpoint_path: Path | None = None
        resume_setting = config["training"]["resume"]
        if isinstance(resume_setting, str):
            checkpoint_path = Path(resume_setting).expanduser().resolve()
        elif resume_setting:
            checkpoint_path = checkpoint_dir / "last.pt"
        if checkpoint_path is None and self._initial_checkpoint is not None:
            model_state = self._initial_checkpoint.get(
                "model_state_dict", self._initial_checkpoint.get("state_dict")
            )
            if model_state is not None:
                self.model.load_state_dict(model_state)
            self.logger.info("Initialized model from %s", self._checkpoint_path)
        elif checkpoint_path is not None and checkpoint_path.is_file():
            checkpoint = load_checkpoint(checkpoint_path, self.device)
            model_state = checkpoint.get("model_state_dict")
            if model_state is None:
                raise ValueError(f"Checkpoint has no model_state_dict: {checkpoint_path}")
            self.model.load_state_dict(model_state)
            if "optimizer_state_dict" in checkpoint:
                optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            if "scaler_state_dict" in checkpoint:
                scaler.load_state_dict(checkpoint["scaler_state_dict"])
            history = list(checkpoint.get("history", []))
            start_epoch = int(checkpoint.get("epoch", 0)) + 1
            best_val_loss = float(checkpoint.get("best_val_loss", float("inf")))
            patience_count = int(checkpoint.get("patience_count", 0))
            if "generator_states" in checkpoint:
                for split, state in checkpoint["generator_states"].items():
                    if split in generators:
                        generators[split].set_state(state)
            if "rng_state" in checkpoint:
                restore_rng_state(checkpoint["rng_state"])
            self.logger.info(
                "Resumed from %s at completed epoch %d",
                checkpoint_path,
                start_epoch - 1,
            )
        elif checkpoint_path is not None:
            self.logger.info(
                "Resume checkpoint not found at %s; starting from scratch.",
                checkpoint_path,
            )

        total_epochs = config["training"]["epochs"]
        val_interval = config["training"]["val_interval"]
        patience = config["training"]["patience"]
        for epoch in range(start_epoch, total_epochs + 1):
            self.logger.info("EPOCH %d/%d", epoch, total_epochs)
            warmup_epochs = config["training"]["warmup_epochs"]
            if warmup_epochs and epoch <= warmup_epochs:
                multiplier = epoch / warmup_epochs
                for group in optimizer.param_groups:
                    group["lr"] = base_lr * multiplier
                self.logger.info("Warmup learning-rate multiplier: %.4f", multiplier)

            train_loss, train_time = train_epoch(
                self.model,
                self.device,
                loaders["train"],
                loss_fn,
                optimizer,
                scaler=scaler,
                amp=amp_enabled,
            )
            component_values = getattr(loss_fn, "epoch_components", {})
            if component_values:
                self.logger.info("Training loss components: %s", component_values)
            validate = (
                epoch % val_interval == 0 or epoch == total_epochs
            ) and loaders.get("val") is not None
            record: dict[str, Any] = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": None,
                "train_time": train_time,
                "learning_rate": float(optimizer.param_groups[-1]["lr"]),
            }
            if is_unet_v3:
                record.update(
                    {
                        f"train_{name}": float(value)
                        for name, value in component_values.items()
                    }
                )
            else:
                record["train_focal_loss"] = float(
                    component_values.get("focal_loss", 0.0)
                )
                record["train_dice_loss"] = float(
                    component_values.get("dice_loss", 0.0)
                )
                record["val_focal_loss"] = None
                record["val_dice_loss"] = None
            if self.device.type == "cuda":
                record["peak_gpu_memory_mb"] = float(
                    torch.cuda.max_memory_allocated(self.device) / (1024 ** 2)
                )
            improved = False
            if validate:
                self.logger.info("Validation starting for epoch %d", epoch)
                if is_unet_v3:
                    assert isinstance(self.model, UNetV3)
                    assert isinstance(loss_fn, UNetV3Loss)
                    validation = eval_unet_v3_epoch(
                        self.model,
                        self.device,
                        loaders["val"],
                        loss_fn,
                        amp=amp_enabled,
                        progress_description="Validation",
                    )
                    record.update(
                        {
                            f"val_{name}": value
                            for name, value in validation.items()
                        }
                    )
                else:
                    assert isinstance(self.model, UNetV2)
                    assert isinstance(loss_fn, UNetV2Loss)
                    validation = eval_unet_v2_epoch(
                        self.model,
                        self.device,
                        loaders["val"],
                        loss_fn,
                        amp=amp_enabled,
                        progress_description="Validation",
                    )
                    record["val_loss"] = validation["loss"]
                    record["val_focal_loss"] = validation["focal_loss"]
                    record["val_dice_loss"] = validation["dice_loss"]
                    for key, value in validation.items():
                        if key.startswith("class_"):
                            record[key] = value
                self.logger.info("Validation metrics: %s", validation)
                if validation["loss"] < best_val_loss:
                    best_val_loss = validation["loss"]
                    patience_count = 0
                    improved = True
                else:
                    patience_count += 1
            history.append(record)
            write_history(run_dir / "metrics.csv", history)

            checkpoint = {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "best_val_loss": best_val_loss,
                "patience_count": patience_count,
                "history": history,
                "rng_state": rng_state(),
                "generator_states": {
                    split: generator.get_state()
                    for split, generator in generators.items()
                },
                "config": config,
                "dataset_identity": str(Path(config["meta"]["data_dir"]).resolve()),
            }
            for path in (checkpoint_dir / "last.pt", run_dir / "last.pt"):
                save_checkpoint(path, checkpoint)
            if validate and not is_unet_v3:
                self.logger.info(
                    "Epoch %d | train: total=%.6f focal=%.6f dice=%.6f | "
                    "val: total=%.6f focal=%.6f dice=%.6f | "
                    "class_1(P=%.4f R=%.4f F1=%.4f Acc=%.4f IoU=%.4f) | "
                    "class_2(P=%.4f R=%.4f F1=%.4f Acc=%.4f IoU=%.4f)",
                    epoch,
                    record["train_loss"],
                    record["train_focal_loss"],
                    record["train_dice_loss"],
                    record["val_loss"],
                    record["val_focal_loss"],
                    record["val_dice_loss"],
                    record["class_1_precision"],
                    record["class_1_recall"],
                    record["class_1_f1"],
                    record["class_1_accuracy"],
                    record["class_1_iou"],
                    record["class_2_precision"],
                    record["class_2_recall"],
                    record["class_2_f1"],
                    record["class_2_accuracy"],
                    record["class_2_iou"],
                )
            elif is_unet_v3:
                self.logger.info(
                    "Epoch %d | train loss=%.6f | val metrics=%s",
                    epoch,
                    record["train_loss"],
                    {key: value for key, value in record.items() if key.startswith("val_")},
                )
            else:
                self.logger.info(
                    "Epoch %d | train: total=%.6f focal=%.6f dice=%.6f | val: N/A",
                    epoch,
                    record["train_loss"],
                    record["train_focal_loss"],
                    record["train_dice_loss"],
                )
            if improved:
                for path in (checkpoint_dir / "best.pt", run_dir / "best.pt"):
                    save_checkpoint(path, checkpoint)
                self.logger.info("Best checkpoint updated: %s", checkpoint_dir / "best.pt")
            if validate and not improved and patience_count >= patience:
                self.logger.info("Early stopping at epoch %d", epoch)
                break

        best_path = checkpoint_dir / "best.pt"
        last_path = checkpoint_dir / "last.pt"
        if last_path.is_file() and best_val_loss == float("inf"):
            last_checkpoint = load_checkpoint(last_path, self.device)
            for path in (best_path, run_dir / "best.pt"):
                save_checkpoint(path, last_checkpoint)
        selected_checkpoint = best_path if best_path.is_file() else last_path
        if selected_checkpoint.is_file():
            final_checkpoint = load_checkpoint(selected_checkpoint, self.device)
            self.model.load_state_dict(final_checkpoint["model_state_dict"])
        if loaders.get("test") is not None:
            self.logger.info("Final test evaluation starting.")
            if is_unet_v3:
                assert isinstance(self.model, UNetV3)
                assert isinstance(loss_fn, UNetV3Loss)
                test_results = eval_unet_v3_epoch(
                    self.model,
                    self.device,
                    loaders["test"],
                    loss_fn,
                    amp=amp_enabled,
                    progress_description="Test",
                )
            else:
                assert isinstance(self.model, UNetV2)
                assert isinstance(loss_fn, UNetV2Loss)
                test_results = eval_unet_v2_epoch(
                    self.model,
                    self.device,
                    loaders["test"],
                    loss_fn,
                    amp=amp_enabled,
                    progress_description="Test",
                )
            (run_dir / "test_metrics.json").write_text(
                json.dumps(test_results, indent=2), encoding="utf-8"
            )
            self.logger.info("Final test results: %s", test_results)
        if config["model"]["save_visualizations"]:
            self._save_split_visualizations(
                config,
                split_data,
                datasets,
                run_dir / "visualizations",
            )
        self.history = history
        self.config = config
        self.logger.info(
            "Training complete in %.2fs; artifacts saved under %s",
            time.monotonic() - started,
            run_dir,
        )
        return history

    @staticmethod
    def _build_unet_v2_loss(model_config: Mapping[str, Any]) -> UNetV2Loss:
        """Build the configured UNetV2 focal + spatially weighted Dice loss."""
        return UNetV2Loss(
            focal_weight=model_config["focal_weight"],
            dice_weight=model_config["dice_weight"],
            gamma=model_config["focal_gamma"],
            alpha=model_config["focal_alpha"],
            class_weights=model_config["class_weights"],
            border_layer_weights=model_config["border_layer_weights"],
            border_thickness=model_config["border_thickness"],
            epsilon=model_config["loss_epsilon"],
        )

    @staticmethod
    def _build_unet_v3_loss(loss_config: Mapping[str, Any]) -> UNetV3Loss:
        """Build the configured binary semantic and contrastive embedding loss."""
        return UNetV3Loss(**loss_config)

    def _save_split_visualizations(
        self,
        config: Mapping[str, Any],
        split_data: Mapping[str, Any],
        datasets: Mapping[str, Any],
        vis_root: Path,
        subsets: Sequence[str] = ("val", "test"),
        max_samples: int | None = None,
    ) -> dict[str, list[dict[str, Any]]]:
        """Save ordered 1x2 visualizations for requested evaluation splits."""
        from torch.utils.data import DataLoader

        try:
            from ..dataset.dataset import collate_fn
        except ImportError:
            from dataset.dataset import collate_fn

        limit = (
            max_samples
            if max_samples is not None
            else int(config["model"]["visualization_samples"])
        )
        saved: dict[str, list[dict[str, Any]]] = {}
        if limit <= 0:
            return saved
        for split in subsets:
            dataset = datasets.get(split)
            if dataset is None or not split_data[split][0]:
                continue
            loader = DataLoader(
                dataset,
                batch_size=config["training"]["batch_size"],
                shuffle=False,
                collate_fn=collate_fn,
                num_workers=0,
            )
            names = [
                str(meta.get("name", f"{split}_{idx:04d}"))
                if isinstance(meta, Mapping)
                else f"{split}_{idx:04d}"
                for idx, meta in enumerate(split_data[split][2])
            ]
            if isinstance(self.model, UNetV3):
                saved[split] = save_unet_v3_visualizations(
                    self.model,
                    self.device,
                    loader,
                    vis_root / split,
                    max_samples=limit,
                    image_names=names,
                )
            else:
                assert isinstance(self.model, UNetV2)
                saved[split] = save_unet_v2_visualizations(
                    self.model,
                    self.device,
                    loader,
                    vis_root / split,
                    max_samples=limit,
                    image_names=names,
                )
        return saved

    def save_visualizations(
        self,
        subset: str = "test",
        output_dir: str | Path | None = None,
        max_samples: int | None = None,
        **overrides: Any,
    ) -> list[dict[str, Any]]:
        """Render and save 1x2 image/mask visualizations for a split."""
        if subset not in {"val", "test"}:
            raise ValueError("subset must be either 'val' or 'test'.")
        config = self._load_effective_config(overrides)
        splits, datasets = self._prepare_data(config, training=False)
        if not splits[subset][0]:
            raise ValueError(f"The requested {subset!r} split is empty.")
        if self.model is None:
            self.model = self._build_model(config).to(self.device)
            checkpoint = self._initial_checkpoint
            if checkpoint is None and self._checkpoint_path is not None:
                checkpoint = load_checkpoint(self._checkpoint_path, self.device)
            if checkpoint is not None:
                state = checkpoint.get("model_state_dict")
                if state is None:
                    raise ValueError("Checkpoint has no model_state_dict.")
                self.model.load_state_dict(state)
        self.model.eval()
        target_root = (
            Path(output_dir)
            if output_dir is not None
            else PROJECT_ROOT
            / "runs"
            / (config["meta"]["experiment_name"] or "unet_v2")
            / "visualizations"
        )
        saved = self._save_split_visualizations(
            config,
            splits,
            datasets,
            target_root,
            subsets=(subset,),
            max_samples=max_samples,
        )
        return saved.get(subset, [])

    def eval(self, subset: str = "test", **overrides: Any) -> dict[str, float]:
        """Evaluate one supported split without modifying training artifacts."""
        if subset not in {"val", "test"}:
            raise ValueError("subset must be either 'val' or 'test'.")
        config = self._load_effective_config(overrides)
        splits, datasets = self._prepare_data(config, training=False)
        if not splits[subset][0]:
            raise ValueError(f"The requested {subset!r} split is empty.")
        loaders, _ = self._make_loaders(config, datasets, training=False)
        if self.model is None:
            self.model = self._build_model(config).to(self.device)
            checkpoint = self._initial_checkpoint
            if checkpoint is None and self._checkpoint_path is not None:
                checkpoint = load_checkpoint(self._checkpoint_path, self.device)
            if checkpoint is not None:
                state = checkpoint.get("model_state_dict")
                if state is None:
                    raise ValueError("Checkpoint has no model_state_dict.")
                self.model.load_state_dict(state)
        self.model.eval()
        amp_enabled = config["training"]["amp"] and self.device.type == "cuda"
        if isinstance(self.model, UNetV3):
            return eval_unet_v3_epoch(
                self.model,
                self.device,
                loaders[subset],
                self._build_unet_v3_loss(config["unet_v3_loss"]),
                amp=amp_enabled,
                progress_description=subset.capitalize(),
            )
        assert isinstance(self.model, UNetV2)
        return eval_unet_v2_epoch(
            self.model,
            self.device,
            loaders[subset],
            self._build_unet_v2_loss(config["model"]),
            amp=amp_enabled,
            progress_description=subset.capitalize(),
        )


ModelFacade = InstanSegModel
