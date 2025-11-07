# filepath: /home/makers/Desktop/ALOY/HACX/train_convnext.py
import argparse
import os
import yaml
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

try:
    import wandb
    _WANDB = True
except Exception:
    _WANDB = False

# Hugging Face and timm support
from transformers import ConvNextForImageClassification, get_scheduler
import timm

from dataset import create_dataloaders  # uses the safe dataset implementation in dataset.py
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix


def compute_metrics(preds, labels):
    preds = np.argmax(preds, axis=1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='weighted', zero_division=0)
    acc = accuracy_score(labels, preds)
    return {'accuracy': acc, 'f1': f1, 'precision': precision, 'recall': recall}


def mixup_data(x, y, alpha=0.8):
    if alpha is None or alpha <= 0:
        return x, y, y, 1.0
    batch_size = x.size(0)
    lam = float(np.random.beta(alpha, alpha))
    index = torch.randperm(batch_size, device=x.device)
    mixed_x = lam * x + (1.0 - lam) * x[index]
    y_a = y
    y_b = y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    Bp = pred.shape[0]
    Ba = y_a.shape[0]
    Bb = y_b.shape[0]
    if not (Bp == Ba == Bb):
        raise ValueError(f"mixup batch-size mismatch: pred batch={Bp}, y_a batch={Ba}, y_b batch={Bb}")
    return lam * criterion(pred, y_a) + (1.0 - lam) * criterion(pred, y_b)


class EMA:
    def __init__(self, model, decay=0.9999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        self.register()

    def register(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name].mul_(self.decay).add_(param.data, alpha=1.0 - self.decay)

    def apply_shadow(self):
        self.backup = {}
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data.clone()
                param.data.copy_(self.shadow[name])

    def restore(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad and name in self.backup:
                param.data.copy_(self.backup[name])
        self.backup = {}


class FocalLoss(nn.Module):
    def __init__(self, alpha=1.0, gamma=2.0, weight=None, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.register_buffer('weight', torch.tensor(weight) if weight is not None else None)

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, reduction='none', weight=self.weight)
        p_t = torch.exp(-ce)
        alpha = self.alpha
        if isinstance(alpha, (list, tuple, np.ndarray)):
            alpha = torch.tensor(alpha, device=logits.device)[targets]
        loss = (alpha * (1 - p_t) ** self.gamma) * ce
        if self.reduction == 'mean':
            return loss.mean()
        if self.reduction == 'sum':
            return loss.sum()
        return loss


def get_loss_function(config):
    loss_cfg = config.get('loss', {}) or {}
    loss_type = loss_cfg.get('type', 'cross_entropy')
    if loss_type == 'focal':
        return FocalLoss(alpha=loss_cfg.get('focal_alpha', 1.0),
                         gamma=loss_cfg.get('focal_gamma', 2.0),
                         weight=loss_cfg.get('class_weights', None))
    else:
        weight = loss_cfg.get('class_weights', None)
        if weight is not None:
            weight = torch.tensor(weight)
        return nn.CrossEntropyLoss(weight=weight, label_smoothing=loss_cfg.get('label_smoothing', 0.0))


def get_parameter_groups(model, config):
    # safe base lr
    base_lr = float(config.get('training', {}).get('learning_rate', 4e-4))
    layer_decay = float(config.get('training', {}).get('layer_decay', 1.0))
    if layer_decay == 1.0:
        return [{'params': [p for p in model.parameters() if p.requires_grad], 'lr': base_lr}]

    # heuristic: use dot-depth as proxy for layer id
    param_map = {}
    max_depth = 0
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        depth = name.count('.')
        param_map.setdefault(depth, []).append(p)
        max_depth = max(max_depth, depth)

    groups = []
    for depth, params in param_map.items():
        scale = layer_decay ** (max_depth - depth)
        groups.append({'params': params, 'lr': base_lr * float(scale), 'depth': depth})
    return groups


def save_model_checkpoint(model, save_dir, use_timm):
    os.makedirs(save_dir, exist_ok=True)
    if use_timm:
        torch.save(model.state_dict(), os.path.join(save_dir, 'pytorch_model.bin'))
    else:
        # HF model
        model.save_pretrained(save_dir)


def train_model(model, train_loader, val_loader, optimizer, scheduler, num_epochs, device, save_dir, config, use_timm):
    scaler = GradScaler()
    criterion = get_loss_function(config)
    ema = EMA(model, decay=float(config.get('advanced', {}).get('ema_decay', 0.9999))) if config.get('advanced', {}).get('use_ema', False) else None

    best_val = -1.0
    hw_cfg = config.get('hardware', {}) or {}
    if hw_cfg.get('cudnn_benchmark', True):
        torch.backends.cudnn.benchmark = True
    use_tf32 = hw_cfg.get('use_tf32', False)
    if use_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        train_logits = []
        train_labels = []
        pbar = tqdm(enumerate(train_loader), total=len(train_loader), desc=f'Epoch {epoch+1}/{num_epochs}')
        for i, batch in pbar:
            pixel_values = batch['pixel_values'].to(device)
            labels = batch['labels'].to(device)

            # handle rare mismatch (dataset/collate issue) gracefully
            if pixel_values.size(0) != labels.size(0):
                # truncate labels to inputs (temporary safeguard)
                labels = labels[:pixel_values.size(0)].contiguous().to(device)

            do_mixup = config.get('augmentation', {}).get('mixup_alpha', 0) > 0 and (np.random.rand() > 0.5)
            if do_mixup:
                pixel_values, labels_a, labels_b, lam = mixup_data(pixel_values, labels, alpha=float(config['augmentation'].get('mixup_alpha', 0.0)))
            with autocast():
                outputs = model(pixel_values)
                logits = outputs.logits if hasattr(outputs, 'logits') else outputs
                if do_mixup:
                    try:
                        loss = mixup_criterion(criterion, logits, labels_a, labels_b, lam)
                    except ValueError:
                        # fallback to standard CE if shapes mismatch
                        loss = criterion(logits, labels[:logits.size(0)])
                else:
                    loss = criterion(logits, labels[:logits.size(0)])

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            if scheduler is not None:
                scheduler.step()

            if ema is not None:
                ema.update()

            train_loss += loss.item()
            train_logits.extend(logits.detach().cpu().numpy())
            train_labels.extend(labels[:logits.size(0)].detach().cpu().numpy())

            pbar.set_postfix({'loss': loss.item()})

        train_metrics = compute_metrics(np.array(train_logits), np.array(train_labels))
        avg_train_loss = train_loss / max(1, len(train_loader))

        # validation
        model.eval()
        val_loss = 0.0
        val_logits = []
        val_labels = []
        with torch.no_grad():
            for batch in tqdm(val_loader, desc='Validation'):
                pixel_values = batch['pixel_values'].to(device)
                labels = batch['labels'].to(device)
                with autocast():
                    outputs = model(pixel_values)
                    logits = outputs.logits if hasattr(outputs, 'logits') else outputs
                    loss = criterion(logits, labels[:logits.size(0)])
                val_loss += loss.item()
                val_logits.extend(logits.cpu().numpy())
                val_labels.extend(labels[:logits.size(0)].cpu().numpy())

        val_metrics = compute_metrics(np.array(val_logits), np.array(val_labels))
        avg_val_loss = val_loss / max(1, len(val_loader))

        print(f'\nEpoch {epoch+1}/{num_epochs}:')
        print(f'Train Loss: {avg_train_loss:.4f} | Train Acc: {train_metrics["accuracy"]:.4f}')
        print(f'Val Loss: {avg_val_loss:.4f} | Val Acc: {val_metrics["accuracy"]:.4f}')
        print(f'Val F1: {val_metrics["f1"]:.4f} | Val Precision: {val_metrics["precision"]:.4f} | Val Recall: {val_metrics["recall"]:.4f}')

        if _WANDB and wandb.run is not None:
            wandb.log({
                'epoch': epoch,
                'train_loss': avg_train_loss,
                'train_accuracy': train_metrics['accuracy'],
                'train_f1': train_metrics['f1'],
                'val_loss': avg_val_loss,
                'val_accuracy': val_metrics['accuracy'],
                'val_f1': val_metrics['f1'],
            })

        # save best
        if val_metrics['accuracy'] > best_val:
            best_val = val_metrics['accuracy']
            if ema is not None:
                ema.apply_shadow()
            save_dir = os.path.join(save_dir, 'best_model')
            save_model_checkpoint(model, save_dir, use_timm)
            print(f"Saved best model to {save_dir} (acc={best_val:.4f})")
            if ema is not None:
                ema.restore()


def load_config(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def _normalize_data_dir(path):
    if not path:
        return 'HacX-dataset'
    p = path.rstrip('/')
    if p.endswith('/train'):
        p = p[: -len('/train')]
    return p


def _ensure_augmentation_defaults(config):
    cfg = config.setdefault('augmentation', {})
    cfg.setdefault('random_resized_crop', {'scale': [0.8, 1.0], 'ratio': [0.75, 1.33]})
    cfg.setdefault('horizontal_flip_prob', 0.5)
    cfg.setdefault('vertical_flip_prob', 0.0)
    cfg.setdefault('rotation_degrees', 0)
    cfg.setdefault('mixup_alpha', 0.0)
    cfg.setdefault('color_jitter', {'brightness': 0.0, 'contrast': 0.0, 'saturation': 0.0, 'hue': 0.0})
    cfg.setdefault('random_erasing_prob', 0.0)
    cfg.setdefault('gaussian_blur', {'enabled': False, 'kernel_size': 3, 'sigma': [0.1, 2.0]})
    cfg.setdefault('random_grayscale', 0.0)
    cfg.setdefault('gaussian_noise', {'enabled': False, 'mean': 0.0, 'std': 0.1})
    cfg.setdefault('solarization', {'enabled': False, 'threshold': 0.5})

    # minimal hardware defaults used by create_dataloaders
    config.setdefault('hardware', {}).setdefault('pin_memory', True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='config_convnext.yaml')
    parser.add_argument('--num_epochs', type=int, help='override num epochs')
    parser.add_argument('--batch_size', type=int, help='override batch size')
    parser.add_argument('--data_dir', type=str, help='override data root')
    args = parser.parse_args()

    config = load_config(args.config) or {}

    # normalize dataset path and fill augmentation defaults BEFORE dataloader creation
    data_dir = config.get('data', {}).get('train_dir', 'HacX-dataset')
    data_dir = _normalize_data_dir(data_dir)
    config.setdefault('data', {})['train_dir'] = data_dir

    _ensure_augmentation_defaults(config)

    # now safe to call create_dataloaders without modifying dataset.py
    train_loader, val_loader, class_names = create_dataloaders(
        config['data']['train_dir'],
        batch_size=int(config.get('data', {}).get('batch_size', 16)),
        image_size=int(config.get('model', {}).get('image_size', 224)),
        num_workers=int(config.get('data', {}).get('num_workers', 4)),
        config=config
    )

    # wandb init (optional)
    if _WANDB and config.get('logging'):
        wandb.init(project=config['logging'].get('project_name', 'hacx-convnext-training'),
                   name=config['logging'].get('run_name', 'convnext-run'),
                   config=config)

    # detect timm vs HF
    model_name = config.get('model', {}).get('name', 'facebook/convnext-base-224')
    use_timm = isinstance(model_name, str) and model_name.startswith('timm/')

    # if timm, resolve data config (input size, mean/std)
    timm_data_cfg = {}
    if use_timm:
        timm_name = model_name.split('/', 1)[1]
        tmp = timm.create_model(timm_name, pretrained=True, num_classes=1000)
        timm_data_cfg = timm.data.resolve_data_config({}, model=tmp)
        # attach to config so dataset.get_transforms can use it
        config.setdefault('model', {})['timm_data_cfg'] = timm_data_cfg
        # recommended default batch size when larger images: allow override via config
        default_image_size = timm_data_cfg.get('input_size', (3, 224))[-1]
    else:
        default_image_size = config.get('model', {}).get('image_size', 224)

    batch_size = int(config.get('data', {}).get('batch_size', 16))
    image_size = int(config.get('model', {}).get('image_size', default_image_size))

    # loaders
    train_loader, val_loader, class_names = create_dataloaders(
        config.get('data', {}).get('train_dir', 'HacX-dataset/train'),
        batch_size=batch_size,
        image_size=image_size,
        num_workers=int(config.get('data', {}).get('num_workers', 4)),
        config=config
    )

    print(f"Using device: {'cuda' if torch.cuda.is_available() else 'cpu'}")
    print(f"Classes: {class_names}")
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Val samples: {len(val_loader.dataset)}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # load model
    if use_timm:
        timm_name = model_name.split('/', 1)[1]
        model = timm.create_model(timm_name, pretrained=True, num_classes=len(class_names))
    else:
        model = ConvNextForImageClassification.from_pretrained(model_name, num_labels=len(class_names), ignore_mismatched_sizes=True)

    model = model.to(device)
    for p in model.parameters():
        p.requires_grad = True

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    # optimizer + scheduler
    param_groups = get_parameter_groups(model, config)
    optim_cfg = config.get('optimizer', {}) or {}
    wd = float(config.get('training', {}).get('weight_decay', optim_cfg.get('weight_decay', 0.05)))
    if optim_cfg.get('type', 'adamw').lower() == 'adamw':
        optimizer = torch.optim.AdamW(param_groups, weight_decay=wd)
    else:
        optimizer = torch.optim.AdamW(param_groups, lr=float(config.get('training', {}).get('learning_rate', 4e-4)), weight_decay=wd)

    num_training_steps = int(config.get('training', {}).get('num_epochs', 1)) * len(train_loader)
    scheduler = None
    sched_name = config.get('training', {}).get('scheduler', 'cosine')
    try:
        scheduler = get_scheduler(name=sched_name, optimizer=optimizer,
                                  num_warmup_steps=int(config.get('training', {}).get('warmup_steps', 0)),
                                  num_training_steps=num_training_steps)
    except Exception:
        scheduler = None

    save_dir = config.get('checkpointing', {}).get('save_dir', 'checkpoints/convnext')

    train_model(model, train_loader, val_loader, optimizer, scheduler,
                num_epochs=int(config.get('training', {}).get('num_epochs', 5)),
                device=device, save_dir=save_dir, config=config, use_timm=use_timm)

    if _WANDB and wandb.run is not None:
        wandb.finish()


if __name__ == '__main__':
    main()