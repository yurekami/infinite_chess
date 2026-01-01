"""
Training Script for Infinite Chess Neural Engine

This script trains a transformer model to predict:
1. Transfinite ordinal game values (ω, ω², ω³, ...)
2. Best moves in infinite chess positions
3. Draw detection for infinite play scenarios

Training methodology:
- Curriculum learning: simple to complex positions
- Known endgames with proven ordinal values
- Self-play with heuristic ordinal labeling
- Comparison loss for ordinal ordering
"""

import os
import argparse
import random
from datetime import datetime
from typing import List, Dict, Optional
import json

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from src import (
    InfiniteChessTransformer, TransformerConfig, create_model,
    InfiniteChessTokenizer, Position, PieceType, Color,
    Ordinal, GameOutcome, OMEGA, OMEGA_SQUARED, DRAW,
    TrainingExample, CurriculumTrainer, CurriculumStage,
    EndgameDatabase, PositionGenerator
)


class InfiniteChessDataset(Dataset):
    """PyTorch dataset for infinite chess training."""

    def __init__(
        self,
        examples: List[TrainingExample],
        tokenizer: InfiniteChessTokenizer,
        config: TransformerConfig
    ):
        self.examples = examples
        self.tokenizer = tokenizer
        self.config = config

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]

        # Encode position
        tokens = self.tokenizer.encode(ex.position)
        tokens_padded = self.tokenizer.pad(tokens)
        attention_mask = self.tokenizer.attention_mask(tokens_padded)

        # Create piece mask
        piece_mask = [False] * len(tokens_padded)
        for i, t in enumerate(tokens_padded):
            if 7 <= t <= 18:  # Piece tokens
                piece_mask[i] = True

        # Encode target ordinal
        omega2_target = min(ex.target_ordinal.omega2_coeff, self.config.omega2_max)
        omega1_target = min(ex.target_ordinal.omega1_coeff, self.config.omega1_max)
        finite_target = min(ex.target_ordinal.omega0_coeff, self.config.finite_max)

        outcome_map = {
            GameOutcome.DRAW: 0,
            GameOutcome.WHITE_WINS: 1,
            GameOutcome.BLACK_WINS: 2
        }
        outcome_target = outcome_map.get(ex.target_ordinal.outcome, 0)

        return {
            'tokens': torch.tensor(tokens_padded, dtype=torch.long),
            'attention_mask': torch.tensor(attention_mask, dtype=torch.float),
            'piece_mask': torch.tensor(piece_mask, dtype=torch.bool),
            'omega2_target': torch.tensor(omega2_target, dtype=torch.long),
            'omega1_target': torch.tensor(omega1_target, dtype=torch.long),
            'finite_target': torch.tensor(finite_target, dtype=torch.long),
            'outcome_target': torch.tensor(outcome_target, dtype=torch.long),
        }


class Trainer:
    """Training loop for infinite chess model."""

    def __init__(
        self,
        model: InfiniteChessTransformer,
        config: TransformerConfig,
        learning_rate: float = 1e-4,
        weight_decay: float = 0.01,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.model = model.to(device)
        self.config = config
        self.device = device

        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=100,
            eta_min=1e-6
        )

        self.tokenizer = InfiniteChessTokenizer()
        self.history: List[Dict] = []

    def compute_loss(self, outputs: Dict, batch: Dict) -> Dict[str, torch.Tensor]:
        """Compute training losses."""
        # Ordinal coefficient losses
        loss_omega2 = nn.functional.cross_entropy(
            outputs['omega2_logits'],
            batch['omega2_target'].to(self.device)
        )
        loss_omega1 = nn.functional.cross_entropy(
            outputs['omega1_logits'],
            batch['omega1_target'].to(self.device)
        )
        loss_finite = nn.functional.cross_entropy(
            outputs['finite_logits'],
            batch['finite_target'].to(self.device)
        )

        # Outcome loss
        loss_outcome = nn.functional.cross_entropy(
            outputs['outcome_logits'],
            batch['outcome_target'].to(self.device)
        )

        # Total loss
        total_loss = loss_omega2 + loss_omega1 + loss_finite + loss_outcome

        return {
            'total': total_loss,
            'omega2': loss_omega2,
            'omega1': loss_omega1,
            'finite': loss_finite,
            'outcome': loss_outcome
        }

    def train_epoch(self, dataloader: DataLoader) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        total_losses = {'total': 0, 'omega2': 0, 'omega1': 0, 'finite': 0, 'outcome': 0}
        num_batches = 0

        for batch in dataloader:
            # Move to device
            tokens = batch['tokens'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            piece_mask = batch['piece_mask'].to(self.device)

            # Forward pass
            outputs = self.model(tokens, attention_mask, piece_mask)

            # Compute loss
            losses = self.compute_loss(outputs, batch)

            # Backward pass
            self.optimizer.zero_grad()
            losses['total'].backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            # Accumulate losses
            for key in total_losses:
                total_losses[key] += losses[key].item()
            num_batches += 1

        # Average losses
        return {k: v / num_batches for k, v in total_losses.items()}

    def evaluate(self, dataloader: DataLoader) -> Dict[str, float]:
        """Evaluate on validation set."""
        self.model.eval()
        total_losses = {'total': 0, 'omega2': 0, 'omega1': 0, 'finite': 0, 'outcome': 0}
        num_batches = 0

        correct = {'omega2': 0, 'omega1': 0, 'finite': 0, 'outcome': 0}
        total = 0

        with torch.no_grad():
            for batch in dataloader:
                tokens = batch['tokens'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                piece_mask = batch['piece_mask'].to(self.device)

                outputs = self.model(tokens, attention_mask, piece_mask)
                losses = self.compute_loss(outputs, batch)

                for key in total_losses:
                    total_losses[key] += losses[key].item()
                num_batches += 1

                # Accuracy
                batch_size = tokens.shape[0]
                total += batch_size

                correct['omega2'] += (
                    outputs['omega2_logits'].argmax(-1) ==
                    batch['omega2_target'].to(self.device)
                ).sum().item()

                correct['omega1'] += (
                    outputs['omega1_logits'].argmax(-1) ==
                    batch['omega1_target'].to(self.device)
                ).sum().item()

                correct['finite'] += (
                    outputs['finite_logits'].argmax(-1) ==
                    batch['finite_target'].to(self.device)
                ).sum().item()

                correct['outcome'] += (
                    outputs['outcome_logits'].argmax(-1) ==
                    batch['outcome_target'].to(self.device)
                ).sum().item()

        avg_losses = {k: v / num_batches for k, v in total_losses.items()}
        accuracies = {f'{k}_acc': v / total for k, v in correct.items()}

        return {**avg_losses, **accuracies}

    def train(
        self,
        train_examples: List[TrainingExample],
        val_examples: List[TrainingExample],
        epochs: int = 100,
        batch_size: int = 32,
        save_dir: str = "checkpoints"
    ):
        """Full training loop."""
        os.makedirs(save_dir, exist_ok=True)

        train_dataset = InfiniteChessDataset(
            train_examples, self.tokenizer, self.config
        )
        val_dataset = InfiniteChessDataset(
            val_examples, self.tokenizer, self.config
        )

        train_loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True
        )
        val_loader = DataLoader(
            val_dataset, batch_size=batch_size, shuffle=False
        )

        best_val_loss = float('inf')

        for epoch in range(epochs):
            # Train
            train_metrics = self.train_epoch(train_loader)

            # Evaluate
            val_metrics = self.evaluate(val_loader)

            # Update scheduler
            self.scheduler.step()

            # Log
            print(f"\nEpoch {epoch + 1}/{epochs}")
            print(f"  Train Loss: {train_metrics['total']:.4f}")
            print(f"  Val Loss: {val_metrics['total']:.4f}")
            print(f"  Val Accuracy: ω²={val_metrics['omega2_acc']:.3f}, "
                  f"ω={val_metrics['omega1_acc']:.3f}, "
                  f"finite={val_metrics['finite_acc']:.3f}, "
                  f"outcome={val_metrics['outcome_acc']:.3f}")

            self.history.append({
                'epoch': epoch + 1,
                'train': train_metrics,
                'val': val_metrics
            })

            # Save best model
            if val_metrics['total'] < best_val_loss:
                best_val_loss = val_metrics['total']
                torch.save(
                    self.model.state_dict(),
                    os.path.join(save_dir, "best_model.pt")
                )
                print("  Saved best model!")

            # Periodic checkpoint
            if (epoch + 1) % 10 == 0:
                torch.save(
                    self.model.state_dict(),
                    os.path.join(save_dir, f"checkpoint_epoch{epoch+1}.pt")
                )

        # Save final model
        torch.save(
            self.model.state_dict(),
            os.path.join(save_dir, "final_model.pt")
        )

        # Save history
        with open(os.path.join(save_dir, "history.json"), "w") as f:
            json.dump(self.history, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Train Infinite Chess model")
    parser.add_argument("--model-size", choices=["small", "medium", "large"],
                        default="small", help="Model size")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--samples", type=int, default=5000,
                        help="Number of training samples")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save-dir", default="checkpoints", help="Save directory")
    args = parser.parse_args()

    print("="*60)
    print("Infinite Chess Neural Engine Training")
    print("="*60)
    print(f"Model size: {args.model_size}")
    print(f"Device: {args.device}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")
    print(f"Training samples: {args.samples}")

    # Create model
    model = create_model(args.model_size)
    config = {
        "small": TransformerConfig.small(),
        "medium": TransformerConfig.medium(),
        "large": TransformerConfig.large()
    }[args.model_size]

    print(f"\nModel parameters: {model.num_parameters():,}")

    # Generate training data
    print("\nGenerating training data...")
    tokenizer = InfiniteChessTokenizer()
    generator = PositionGenerator(tokenizer)
    curriculum = CurriculumTrainer()

    # Use first few curriculum stages
    all_examples = []
    for stage in curriculum.curriculum[:3]:
        examples = curriculum.generate_stage_data(stage)
        all_examples.extend(examples)
        print(f"  {stage.name}: {len(examples)} examples")

    # Add balanced random positions
    balanced = generator.generate_balanced_dataset(args.samples - len(all_examples))
    all_examples.extend(balanced)

    print(f"\nTotal examples: {len(all_examples)}")

    # Split into train/val
    random.shuffle(all_examples)
    split = int(0.9 * len(all_examples))
    train_examples = all_examples[:split]
    val_examples = all_examples[split:]

    print(f"Train: {len(train_examples)}, Val: {len(val_examples)}")

    # Train
    trainer = Trainer(
        model=model,
        config=config,
        learning_rate=args.lr,
        device=args.device
    )

    print("\nStarting training...")
    trainer.train(
        train_examples=train_examples,
        val_examples=val_examples,
        epochs=args.epochs,
        batch_size=args.batch_size,
        save_dir=args.save_dir
    )

    print("\nTraining complete!")
    print(f"Models saved to: {args.save_dir}")


if __name__ == "__main__":
    main()
