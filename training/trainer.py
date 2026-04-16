"""
Training Loop
==============

Main training orchestrator for CMSAN models.

Features:
    - Config-driven training pipeline
    - Gradient-based (surrogate) and optional STDP-like learning
    - Checkpoint saving and resuming
    - Learning rate scheduling with warmup
    - Early stopping
    - TensorBoard-compatible logging
    - Mixed-precision training support
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from training.loss import build_loss
from training.metrics import MetricTracker
from models.utils import get_device, set_seed, print_model_summary

logger = logging.getLogger(__name__)


class Trainer:
    """Training manager for CMSAN models.

    Handles the complete training lifecycle: optimizer setup, learning rate
    scheduling, training/validation loops, checkpointing, and logging.

    Usage:
        trainer = Trainer(model, config, train_loader, val_loader)
        trainer.train()

    Attributes:
        model: The CMSAN model to train.
        config: Configuration dictionary.
        train_loader: Training data loader.
        val_loader: Validation data loader.
        device: Compute device.
        optimizer: PyTorch optimizer.
        scheduler: Learning rate scheduler.
        loss_fn: Loss function.
        best_val_metric: Best validation metric seen so far.
    """

    def __init__(
        self,
        model: nn.Module,
        config: Dict[str, Any],
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
    ) -> None:
        """Initialize Trainer.

        Args:
            model: Model to train.
            config: Configuration dictionary.
            train_loader: Training data loader.
            val_loader: Optional validation data loader.
        """
        self.config = config
        self.train_cfg = config.get("training", {})
        self.device = get_device(config)

        # Move model to device
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader

        # Build optimizer
        self.optimizer = self._build_optimizer()

        # Build scheduler
        self.scheduler = self._build_scheduler()

        # Build loss function
        self.loss_fn = build_loss(config).to(self.device)

        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_val_metric = 0.0
        self.patience_counter = 0

        # Directories
        self.checkpoint_dir = Path(self.train_cfg.get("checkpoint_dir", "checkpoints"))
        self.log_dir = Path(self.train_cfg.get("log_dir", "logs"))
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # Logging
        self.log_interval = self.train_cfg.get("log_interval", 10)

        # Try to set up TensorBoard
        self.writer = None
        try:
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(log_dir=str(self.log_dir))
        except ImportError:
            logger.warning("TensorBoard not available. Logging to files only.")

        # Print model summary
        print_model_summary(self.model)

    def _build_optimizer(self) -> torch.optim.Optimizer:
        """Build optimizer from configuration.

        Returns:
            Configured optimizer.
        """
        opt_name = self.train_cfg.get("optimizer", "adam").lower()
        lr = self.train_cfg.get("learning_rate", 1e-3)
        wd = self.train_cfg.get("weight_decay", 1e-4)

        if opt_name == "adam":
            return torch.optim.Adam(
                self.model.parameters(), lr=lr, weight_decay=wd
            )
        elif opt_name == "adamw":
            return torch.optim.AdamW(
                self.model.parameters(), lr=lr, weight_decay=wd
            )
        elif opt_name == "sgd":
            return torch.optim.SGD(
                self.model.parameters(), lr=lr, weight_decay=wd, momentum=0.9
            )
        else:
            raise ValueError(f"Unknown optimizer: {opt_name}")

    def _build_scheduler(self) -> Optional[torch.optim.lr_scheduler._LRScheduler]:
        """Build learning rate scheduler from configuration.

        Returns:
            Configured scheduler, or None.
        """
        sched_cfg = self.train_cfg.get("scheduler", {})
        sched_type = sched_cfg.get("type", "cosine")
        epochs = self.train_cfg.get("epochs", 100)
        warmup_epochs = sched_cfg.get("warmup_epochs", 5)
        min_lr = sched_cfg.get("min_lr", 1e-6)

        if sched_type == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=epochs - warmup_epochs, eta_min=min_lr
            )
        elif sched_type == "step":
            return torch.optim.lr_scheduler.StepLR(
                self.optimizer, step_size=30, gamma=0.1
            )
        elif sched_type == "plateau":
            return torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode="max", patience=10, factor=0.5
            )
        else:
            return None

    def train(self) -> Dict[str, Any]:
        """Run the full training loop.

        Returns:
            Dictionary with final training results and best metrics.
        """
        epochs = self.train_cfg.get("epochs", 100)
        seed = self.config.get("project", {}).get("seed", 42)
        set_seed(seed)

        logger.info(f"Starting training for {epochs} epochs on {self.device}")

        history: Dict[str, list] = {
            "train_loss": [],
            "val_loss": [],
            "val_accuracy": [],
            "learning_rate": [],
        }

        for epoch in range(self.current_epoch, epochs):
            self.current_epoch = epoch

            # --- Training epoch ---
            train_metrics = self._train_epoch()
            history["train_loss"].append(train_metrics["losses"].get("total", 0))
            history["learning_rate"].append(self.optimizer.param_groups[0]["lr"])

            # --- Validation epoch ---
            val_metrics = {}
            if self.val_loader is not None:
                val_metrics = self._validate_epoch()
                history["val_loss"].append(val_metrics["losses"].get("total", 0))
                history["val_accuracy"].append(val_metrics["accuracy"])

            # --- Logging ---
            self._log_epoch(epoch, train_metrics, val_metrics)

            # --- Scheduler step ---
            if self.scheduler is not None:
                if isinstance(
                    self.scheduler,
                    torch.optim.lr_scheduler.ReduceLROnPlateau,
                ):
                    if val_metrics:
                        self.scheduler.step(val_metrics["accuracy"])
                else:
                    self.scheduler.step()

            # --- Checkpointing ---
            checkpoint_interval = self.train_cfg.get("checkpoint_interval", 5)
            if (epoch + 1) % checkpoint_interval == 0:
                self.save_checkpoint(f"epoch_{epoch + 1}.pt")

            # Save best model
            if val_metrics and val_metrics["accuracy"] > self.best_val_metric:
                self.best_val_metric = val_metrics["accuracy"]
                self.save_checkpoint("best_model.pt")
                self.patience_counter = 0
                logger.info(
                    f"  ★ New best val accuracy: {self.best_val_metric:.4f}"
                )
            elif val_metrics:
                self.patience_counter += 1

            # --- Early stopping ---
            es_cfg = self.train_cfg.get("early_stopping", {})
            if es_cfg.get("enabled", False):
                if self.patience_counter >= es_cfg.get("patience", 15):
                    logger.info(
                        f"Early stopping at epoch {epoch + 1} "
                        f"(patience={es_cfg['patience']})"
                    )
                    break

        # Save final model
        self.save_checkpoint("final_model.pt")

        # Save training history
        history_path = self.log_dir / "training_history.json"
        with open(history_path, "w") as f:
            json.dump(history, f, indent=2)

        if self.writer:
            self.writer.close()

        return {
            "best_val_accuracy": self.best_val_metric,
            "final_epoch": self.current_epoch,
            "history": history,
        }

    def _train_epoch(self) -> Dict[str, Any]:
        """Run one training epoch.

        Returns:
            Training metrics for the epoch.
        """
        self.model.train()
        tracker = MetricTracker()

        for batch_idx, batch in enumerate(self.train_loader):
            vision = batch["vision"].to(self.device)
            audio = batch["audio"].to(self.device)
            labels = batch["label"].to(self.device).long()

            # Forward pass
            self.optimizer.zero_grad()
            output = self.model(vision, audio)

            # Compute loss
            loss_dict = self.loss_fn(output, labels)
            total_loss = loss_dict["total"]

            # Backward pass
            total_loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            self.optimizer.step()
            self.global_step += 1

            # Track metrics
            tracker.update(
                output["logits"], labels,
                model_output=output, loss_dict=loss_dict,
            )

            # Log interval
            if (batch_idx + 1) % self.log_interval == 0:
                logger.debug(
                    f"  Batch {batch_idx + 1}/{len(self.train_loader)}: "
                    f"loss={total_loss.item():.4f}"
                )

                if self.writer:
                    self.writer.add_scalar(
                        "train/batch_loss", total_loss.item(), self.global_step
                    )

        return tracker.compute()

    @torch.no_grad()
    def _validate_epoch(self) -> Dict[str, Any]:
        """Run one validation epoch.

        Returns:
            Validation metrics for the epoch.
        """
        self.model.eval()
        tracker = MetricTracker()

        for batch in self.val_loader:
            vision = batch["vision"].to(self.device)
            audio = batch["audio"].to(self.device)
            labels = batch["label"].to(self.device).long()

            tracker.start_timer()
            output = self.model(vision, audio)
            tracker.stop_timer()

            loss_dict = self.loss_fn(output, labels)
            tracker.update(
                output["logits"], labels,
                model_output=output, loss_dict=loss_dict,
            )

        return tracker.compute()

    def _log_epoch(
        self,
        epoch: int,
        train_metrics: Dict[str, Any],
        val_metrics: Dict[str, Any],
    ) -> None:
        """Log epoch results.

        Args:
            epoch: Current epoch number.
            train_metrics: Training metrics.
            val_metrics: Validation metrics.
        """
        lr = self.optimizer.param_groups[0]["lr"]
        train_loss = train_metrics["losses"].get("total", 0)

        msg = (
            f"Epoch {epoch + 1}/{self.train_cfg.get('epochs', 100)} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_metrics['accuracy']:.4f} | "
            f"LR: {lr:.2e}"
        )

        if val_metrics:
            val_loss = val_metrics["losses"].get("total", 0)
            msg += (
                f" | Val Loss: {val_loss:.4f} | "
                f"Val Acc: {val_metrics['accuracy']:.4f}"
            )

        logger.info(msg)

        # TensorBoard logging
        if self.writer:
            self.writer.add_scalar("train/epoch_loss", train_loss, epoch)
            self.writer.add_scalar("train/accuracy", train_metrics["accuracy"], epoch)
            self.writer.add_scalar("train/learning_rate", lr, epoch)

            if val_metrics:
                val_loss = val_metrics["losses"].get("total", 0)
                self.writer.add_scalar("val/epoch_loss", val_loss, epoch)
                self.writer.add_scalar("val/accuracy", val_metrics["accuracy"], epoch)

                if val_metrics.get("spike_statistics"):
                    for key, val in val_metrics["spike_statistics"].items():
                        self.writer.add_scalar(f"val/spikes/{key}", val, epoch)

    def save_checkpoint(self, filename: str) -> None:
        """Save a training checkpoint.

        Args:
            filename: Name of the checkpoint file.
        """
        path = self.checkpoint_dir / filename
        checkpoint = {
            "epoch": self.current_epoch,
            "global_step": self.global_step,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "best_val_metric": self.best_val_metric,
            "config": self.config,
        }

        if self.scheduler is not None:
            checkpoint["scheduler_state_dict"] = self.scheduler.state_dict()

        torch.save(checkpoint, path)
        logger.info(f"  Checkpoint saved: {path}")

    def load_checkpoint(self, path: str) -> None:
        """Load a training checkpoint.

        Args:
            path: Path to the checkpoint file.
        """
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.current_epoch = checkpoint["epoch"] + 1
        self.global_step = checkpoint["global_step"]
        self.best_val_metric = checkpoint.get("best_val_metric", 0.0)

        if self.scheduler is not None and "scheduler_state_dict" in checkpoint:
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        logger.info(f"Resumed from checkpoint: {path} (epoch {self.current_epoch})")
