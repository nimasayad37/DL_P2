"""
Training settings shared by both parts of the project.
Both notebooks import them from here.
Choose them by comparing runs on the validation set.
"""
import torch

# TODO: choose the batch size and the number of epochs.
BATCH_SIZE = 32
NUM_EPOCHS = 10



def make_optimizer(model, name: str = "adamw", lr: float = 1e-3, weight_decay: float = 1e-3, momentum: float = 0.9):
    """Return the optimizer for model.parameters()"""
    name = name.lower()
    params = model.parameters()
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    elif name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    elif name == "sgd":
        return torch.optim.SGD(params, lr=lr, weight_decay=weight_decay, momentum=momentum, nesterov=True)
    raise ValueError(f"Unknown optimizer name: {name}. Choose from 'adam', 'adamw', or 'sgd'.")

def make_scheduler(optimizer, name: str = "plateau", num_epochs: int = NUM_EPOCHS, factor: float = 0.5, patience: int = 3, eta_min: float = 1e-6):
    """Return the learning rate scheduler for the optimizer"""
    name = name.lower()
    if name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=factor, patience=patience, min_lr=eta_min)
    elif name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=eta_min)
    elif name == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=patience, gamma=factor)
    raise ValueError(f"Unknown scheduler name: {name}. Choose from 'plateau', 'cosine', or 'step'.")

