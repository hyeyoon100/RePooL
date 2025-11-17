import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import argparse
import yaml
import os
from tqdm import tqdm
from pathlib import Path
import json
from typing import Dict, List, Optional
from torch.optim.lr_scheduler import LambdaLR

from data_structures import WordLevelSample, SubwordBatch, RePooLConfig
from preprocessing import DataPreprocessor
from model import RePooLModel


# ============================================================================
# Dataset
# ============================================================================

class IEDataset(Dataset): 
    def __init__(self, data_path: str):
        self.samples = self._load_data(data_path)
    
    def _load_data(self, data_path: str) -> List[WordLevelSample]:
        samples = []
        
        with open(data_path, 'r') as f:
            for line in f:
                data = json.loads(line)
                
                sample = WordLevelSample(
                    doc_key=data['doc_key'],
                    sentences=data['sentences'],
                    ner=data.get('ner', [[]]),
                    relations=data.get('relations', [[]]),
                    clusters=data.get('clusters', None),
                )
                
                samples.append(sample)
        
        return samples
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> WordLevelSample:
        return self.samples[idx]


# ============================================================================
# Collate Function
# ============================================================================

def collate_fn(samples: List[WordLevelSample], preprocessor: DataPreprocessor) -> SubwordBatch:
    return preprocessor.collate_fn(samples)


# ============================================================================
# Optimizer & Scheduler
# ============================================================================

def build_optimizer(model: nn.Module, config: RePooLConfig):
    encoder_params = []
    other_params = []
    
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        if 'embeddings.token_embedding.encoder' in name:
            encoder_params.append(param)
        else:
            other_params.append(param)
    
    optimizer = torch.optim.AdamW([
        {'params': encoder_params, 'lr': config.learning_rate_encoder},
        {'params': other_params, 'lr': config.learning_rate_other},
    ], weight_decay=0.01)
    
    return optimizer


def build_scheduler(optimizer, config: RePooLConfig, num_training_steps: int):
    warmup_steps = int(num_training_steps * config.warmup_ratio)
    
    def lr_lambda(current_step: int):
        if current_step < warmup_steps:
            # Linear warmup
            return float(current_step) / float(max(1, warmup_steps))
        else:
            # Linear decay
            return max(
                0.0,
                float(num_training_steps - current_step) / 
                float(max(1, num_training_steps - warmup_steps))
            )
    
    scheduler = LambdaLR(optimizer, lr_lambda)
    
    return scheduler


# ============================================================================
# Training Loop
# ============================================================================

def train_epoch(
    model: RePooLModel,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler],
    global_step: int,
    config: RePooLConfig,
    epoch: int,
) -> Dict[str, float]:

    model.train()

    total_loss = 0.0
    loss_components = {
        'token_prefilter': 0.0,
        'token_stage': 0.0,
        'span_composition': 0.0,
        'span_stage': 0.0,
        'ner': 0.0,
        're': 0.0,
    }
    
    num_batches = 0
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
    
    for batch in pbar:
        # Forward
        output = model(
            batch=batch,
            global_step=global_step,
            training=True,
        )
        
        loss = output.loss
        
        if loss is None or torch.isnan(loss):
            print(f"[Warning] NaN loss at step {global_step}, skipping")
            optimizer.zero_grad()
            continue
        
        # Backward
        optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        # Optimizer step
        optimizer.step()
        
        if scheduler is not None:
            scheduler.step()
        
        # Logging
        total_loss += loss.item()
        
        if output.loss_components:
            for key, value in output.loss_components.items():
                if key in loss_components:
                    loss_components[key] += value
        
        num_batches += 1
        global_step += 1
        
        # Update progress bar
        current_lr = optimizer.param_groups[0]['lr']
        pbar.set_postfix({
            'loss': f"{loss.item():.4f}",
            'lr': f"{current_lr:.2e}",
            'step': global_step,
        })
    
    # Average losses
    avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
    avg_components = {
        k: v / num_batches if num_batches > 0 else 0.0
        for k, v in loss_components.items()
    }
    
    metrics = {
        'loss': avg_loss,
        **avg_components,
    }
    
    return metrics, global_step


# ============================================================================
# Validation
# ============================================================================

@torch.no_grad()
def validate(
    model: RePooLModel,
    dataloader: DataLoader,
    config: RePooLConfig,
) -> Dict[str, float]:
    """
    Simple validation (just loss).
    Full evaluation will be in evaluation.py.
    """
    model.eval()
    
    total_loss = 0.0
    num_batches = 0
    
    for batch in tqdm(dataloader, desc="Validation"):
        output = model(
            batch=batch,
            global_step=None,
            training=False,
        )
        
        if output.loss is not None:
            total_loss += output.loss.item()
        
        num_batches += 1
    
    avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
    
    return {'val_loss': avg_loss}


# ============================================================================
# Checkpoint
# ============================================================================

def save_checkpoint(
    model: RePooLModel,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler],
    global_step: int,
    epoch: int,
    metrics: Dict[str, float],
    save_dir: str,
    is_best: bool = False,
):

    checkpoint = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'global_step': global_step,
        'epoch': epoch,
        'metrics': metrics,
    }
    
    # Save regular checkpoint
    checkpoint_path = os.path.join(save_dir, f'checkpoint_epoch{epoch}.pt')
    torch.save(checkpoint, checkpoint_path)
    print(f"Saved checkpoint: {checkpoint_path}")
    
    # Save best model
    if is_best:
        best_path = os.path.join(save_dir, 'best_model.pt')
        torch.save(checkpoint, best_path)
        print(f"Saved best model: {best_path}")


# ============================================================================
# Main Training Function
# ============================================================================

def train(
    config: RePooLConfig,
    train_data_path: str,
    val_data_path: Optional[str],
    save_dir: str,
    relation_labels: List[str],
    entity_labels: List[str],
):
    # Create save directory
    os.makedirs(save_dir, exist_ok=True)
    
    # Save config
    config_path = os.path.join(save_dir, 'config.yaml')
    with open(config_path, 'w') as f:
        yaml.dump(config.__dict__, f)
    
    print("=" * 80)
    print("Training Configuration")
    print("=" * 80)
    print(f"Train data: {train_data_path}")
    print(f"Val data: {val_data_path}")
    print(f"Save dir: {save_dir}")
    print(f"Device: {config.device}")
    print(f"Max steps: {config.max_steps}")
    print(f"Relations: {relation_labels}")
    print(f"Entities: {entity_labels}")
    print("=" * 80)
    
    # Preprocessor
    preprocessor = DataPreprocessor(
        tokenizer_name=config.token_encoder,
    )
    
    # Datasets
    train_dataset = IEDataset(train_data_path)
    print(f"Train dataset: {len(train_dataset)} samples")
    
    val_dataset = None
    if val_data_path:
        val_dataset = IEDataset(val_data_path)
        print(f"Val dataset: {len(val_dataset)} samples")
    
    # DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=1,  # Process one document at a time
        shuffle=True,
        collate_fn=lambda samples: collate_fn(samples, preprocessor),
    )
    
    val_loader = None
    if val_dataset:
        val_loader = DataLoader(
            val_dataset,
            batch_size=1,
            shuffle=False,
            collate_fn=lambda samples: collate_fn(samples, preprocessor),
        )
    
    # Model
    model = RePooLModel(
        config=config,
        relation_labels=relation_labels,
        entity_labels=entity_labels,
        preprocessor=preprocessor,
    )
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Optimizer & Scheduler
    optimizer = build_optimizer(model, config)
    
    # Calculate total steps
    num_epochs = (config.max_steps + len(train_loader) - 1) // len(train_loader)
    scheduler = build_scheduler(optimizer, config, config.max_steps)
    
    print(f"Training for {num_epochs} epochs ({config.max_steps} steps)")
    
    # Training loop
    global_step = 0
    best_val_loss = float('inf')
    
    for epoch in range(1, num_epochs + 1):
        print(f"\n{'='*80}")
        print(f"Epoch {epoch}/{num_epochs}")
        print(f"{'='*80}")
        
        # Train
        train_metrics, global_step = train_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            global_step=global_step,
            config=config,
            epoch=epoch,
        )
        
        print(f"\nTrain metrics:")
        for key, value in train_metrics.items():
            print(f"  {key}: {value:.4f}")
        
        # Validate
        if val_loader:
            val_metrics = validate(model, val_loader, config)
            
            print(f"\nVal metrics:")
            for key, value in val_metrics.items():
                print(f"  {key}: {value:.4f}")
            
            # Check if best
            val_loss = val_metrics['val_loss']
            is_best = val_loss < best_val_loss
            
            if is_best:
                best_val_loss = val_loss
                print(f"  ✅ New best val loss: {best_val_loss:.4f}")
        else:
            val_metrics = {}
            is_best = False
        
        # Save checkpoint
        save_checkpoint(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            global_step=global_step,
            epoch=epoch,
            metrics={**train_metrics, **val_metrics},
            save_dir=save_dir,
            is_best=is_best,
        )
        
        # Check if reached max steps
        if global_step >= config.max_steps:
            print(f"\nReached max steps ({config.max_steps}), stopping training")
            break
    
    print(f"\n{'='*80}")
    print("Training complete!")
    print(f"{'='*80}")


# ============================================================================
# CLI
# ============================================================================

def main():
    parser = argparse.ArgumentParser()
    
    # Data
    parser.add_argument('--train_data', type=str, required=True,
                       help='Path to training data (.json)')
    parser.add_argument('--val_data', type=str, default=None,
                       help='Path to validation data (.json)')
    parser.add_argument('--save_dir', type=str, default='checkpoints',
                       help='Directory to save checkpoints')
    
    # Dataset
    parser.add_argument('--dataset', type=str, default='scierc',
                       choices=['scierc', 'conll04', 'ace05'],
                       help='Dataset name')
    
    # Model
    parser.add_argument('--hidden_dim', type=int, default=768)
    parser.add_argument('--token_encoder', type=str, default='allenai/scibert_scivocab_cased')
    parser.add_argument('--max_steps', type=int, default=50000)
    parser.add_argument('--lr_encoder', type=float, default=2e-5)
    parser.add_argument('--lr_other', type=float, default=5e-5)
    
    # Device
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--seed', type=int, default=42)
    
    args = parser.parse_args()
    
    # Set seed
    torch.manual_seed(args.seed)
    
    # Dataset-specific labels
    if args.dataset == 'scierc':
        relation_labels = ["USED-FOR", "FEATURE-OF", "HYPONYM-OF", 
                          "PART-OF", "COMPARE", "CONJUNCTION"]
        entity_labels = ["Method", "Task", "Material", "Metric", "OtherScientificTerm", "Generic", "O"]
    elif args.dataset == 'conll04':
        relation_labels = ["Work_For", "Kill", "OrgBased_In", "Live_In", "Located_In"]
        entity_labels = ["Peop", "Org", "Loc", "Other", "O"]
    elif args.dataset == 'ace05':
        relation_labels = ["PHYS", "ART", "ORG-AFF", "GEN-AFF", "PART-WHOLE", "PER-SOC"]
        entity_labels = ["PER", "ORG", "LOC", "GPE", "FAC", "VEH", "WEA", "O"]
    
    # Config
    config = RePooLConfig(
        hidden_dim=args.hidden_dim,
        token_encoder=args.token_encoder,
        max_steps=args.max_steps,
        learning_rate_encoder=args.lr_encoder,
        learning_rate_other=args.lr_other,
        device=args.device,
        seed=args.seed,
    )
    
    # Train
    train(
        config=config,
        train_data_path=args.train_data,
        val_data_path=args.val_data,
        save_dir=args.save_dir,
        relation_labels=relation_labels,
        entity_labels=entity_labels,
    )


if __name__ == '__main__':
    main()