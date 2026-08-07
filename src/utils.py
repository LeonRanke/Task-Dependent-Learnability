import cv2
import sys
import yaml
import time
import json
import torch
import random
import logging
import numpy as np
import torch.nn.functional as F

from PIL import Image
from pathlib import Path
from typing import Optional, Literal
from scipy.optimize import linear_sum_assignment
from torchvision.transforms import functional as TF

TIMESTAMP_FORMAT = "%Y-%m-%d_%H-%M-%S"
IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"]



# Logging ====================================================================================
def load_config(path: str | Path) -> dict:
    """ 
    Reads the YAML config file

    Args: 
        path (str| Path): Path to yaml config
    Returns:
        config (dict): Contents of the YAML config file
    """

    path = Path(path)
    with open(path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    return config


def make_run_dir(base_dir: str | Path, run_name: str, make_dirs: bool=True) -> Path:
    """
    Crates timestamped directory for Logging a run

    Args:
        base_dir (str | Path): Base Path where run directory is crated
        run_name (str): Name of the run
        make_dirs (bool Optional): Whether to make run subdirectories
    Returns:
        run_dir (Path): Path to the newly crated run directory
    """
    
    time_stamp = time.strftime(TIMESTAMP_FORMAT) # Example 2026-01-01_12-12-12
    run_dir = Path(base_dir) / f"{time_stamp}_{run_name}"
    run_dir.mkdir(parents=True, exist_ok=False)
    if make_dirs:
        (run_dir / "Checkpoints").mkdir(exist_ok=True)
        (run_dir / "Plots").mkdir(exist_ok=True)
    return run_dir


def build_logger(run_dir: str | Path, name: str = "train") -> logging.Logger:
    """
    Creates a Logger

    Args:
        run_dir (str | Path): Directory of the current run
        name (str): Name of the logger
    Returns:
        logger (logging.Logger): logger for experiment tracking
    """

    run_dir = Path(run_dir)
    
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    
    fmt = logging.Formatter("%(levelname)s | %(message)s")
    
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    fh = logging.FileHandler(run_dir / "train.log")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    
    return logger


def save_resolved_config(path: str | Path, cfg: dict) -> None:
    """ 
    Saves the resolved config 
    
    Args: 
        path (str| Path): Path to save resolved yaml config
        config (dict): Contents of the resolved config
    """

    path = Path(path)
    with open(path, "w", encoding="utf-8") as file:
        yaml.safe_dump(cfg, file, sort_keys=False)


def save_json(path: str | Path, payload: dict) -> None:
    """
    Save a dict as a json file

    Args:
        path (str | Path): Where to save the json file
        payload (dict): Contents of the json file
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


def append_jsonl(path: str | Path, payload: dict) -> None:
    """
    Append a dict to a saved json file

    Args:
        path (str | Path): Path of the saved json file 
        payload (dict): Contents to append to the json file
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as file:
        file.write(json.dumps(payload) + "\n")


def seed_everything(seed: int) -> None:
    """
    Applies a seed for reproducible Results

    Args:
        seed (int): The seed to use
    """

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False



# PyTorch ====================================================================================
def get_device(device_str: Literal["cuda", "cpu"]) -> tuple[torch.device, str]:
    """ 
    Retrieve torch device 
    
    Args:
        device_str Literal["cuda", "cpu"]: which device to use (either "cuda" for GPU, or "cpu" for CPU trailing)
    Returns:
        device (torch.device): Torch device
        device_str (str): Corresponding device string
    """

    if device_str == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but not available. Falling back to CPU.")
        return torch.device("cpu"), "cpu"

    return torch.device(device_str), device_str


def to_rgb_tensor(image: Image.Image, image_size: Optional[list[int]]=None) -> torch.Tensor:
    """
    Converts a PIL image into an RGB tensor in [0, 1] with shape [3, H, W]
    
    Args:
        image (Image.Image): A PIL image
        image_size (Optional[list[int]]): The size to resize images to as [H, W]
    Returns:
        image (torch.Tensor): The image as a pytorch tensor
    """
    
    image = image.convert("RGB")
    if image_size is not None:
        image = TF.resize(image, image_size, antialias=True)
    image = TF.to_tensor(image)
    return image


def tensor_to_uint(x: torch.Tensor) -> np.ndarray:
    """
    Converts torch.Tensor to a NP uint8 array

    Args:
        x (torch.Tensor)
    Returns:
        y (np.ndarray) 
    """

    x = x.detach().cpu().clamp(0, 1)
    img = (x.permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    return img


def count_parameters(model: torch.nn.Module) -> int:
    """
    Counts trainable parameters in a PyTorch Model

    Args:
        model (torch.nn.Module): A pytorch model
    Returns:
        num_params (int): Number of trainable parameters of `model`
    """

    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def build_scheduler(cfg: dict, optimizer):
    """
    Build a Scheduler
    
    Args:
        cfg (dict): The config file (contains options for scheduler)
        optimizer: The PyTorch Optimizer
    Returns
        scheduler
    """

    if cfg["optim"]["scheduler"] == "cosine":
        main_epochs = cfg["train"]["num_epochs"] - cfg["optim"]["warmup_epochs"]
        eta_min = cfg["optim"]["eta_min"]
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=main_epochs, eta_min=eta_min)
    
    elif cfg["optim"]["scheduler"] == "MultistepLR":
        milestones = cfg["optim"]["milestones"]
        gamma = cfg["optim"]["gamma"]
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=gamma)
    
    elif cfg["optim"]["scheduler"] == "CosineWarmup":
        warmup_epochs = cfg["optim"]["warmup_epochs"]
        main_epochs = cfg["train"]["num_epochs"] - warmup_epochs
        start_factor = cfg["optim"]["start_factor"]
        eta_min = cfg["optim"]["eta_min"]
        
        warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=start_factor, total_iters=warmup_epochs)
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=main_epochs, eta_min=eta_min)
        scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs])
    
    else:
        scheduler = None
    
    return scheduler


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_val_loss: float,
) -> None:

    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "best_val_loss": best_val_loss,
    }
    torch.save(payload, Path(path))


def load_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer=torch.optim.Optimizer,
    map_location=None,
)-> None:

    ckpt = torch.load(Path(path), map_location=map_location, weights_only=False)

    model.load_state_dict(ckpt["model"])
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])



# Puzzle solving Evaluation ==================================================================
def hungarian_assignment(costs: torch.Tensor) -> torch.Tensor:
    """
    Determines permutation matrix ensuring no duplicates (i.e a valid permutation) 
    """

    B, N, _ = costs.shape
    permutation = torch.empty((B, N), device=costs.device, dtype=torch.long)
    costs_cpu = costs.detach().cpu().numpy()
    for b in range(B):
        row_ind, col_ind = linear_sum_assignment(costs_cpu[b])
        permutation[b, row_ind] = torch.as_tensor(col_ind, device=costs.device, dtype=torch.long)

    return permutation


def _invert_perm_slot_to_tile(slot_to_tile: torch.Tensor) -> torch.Tensor:
    # slot_to_tile: (B,N) permutation of 0..N-1
    B, N = slot_to_tile.shape
    tile_to_slot = torch.empty_like(slot_to_tile)
    tile_to_slot.scatter_(1, slot_to_tile, torch.arange(N, device=slot_to_tile.device).expand(B, N))
    return tile_to_slot  # (B,N)


def min_swaps_to_match(gt_permutation: torch.Tensor, pred_permutation: torch.Tensor) -> torch.Tensor:
    """
    Calculates the number of swaps (swap any two puzzle pieces) to transform the predicted permutation int GT
    Both inputs are [B, N] permutations of 0, ..., N-1
    Returns [B,] number of swaps
    """

    B, N = gt_permutation.shape
    gt_tile_to_slot = _invert_perm_slot_to_tile(gt_permutation)
    pred_tile_to_slot = _invert_perm_slot_to_tile(pred_permutation)

    # sigma[current_slot] = target_slot
    sigma = torch.empty((B, N), device=gt_permutation.device, dtype=torch.long)
    sigma.scatter_(1, pred_tile_to_slot, gt_tile_to_slot)

    swaps = torch.empty((B,), device=gt_permutation.device, dtype=torch.long)
    for b in range(B):
        visited = torch.zeros(N, device=gt_permutation.device, dtype=torch.bool)
        cycles = 0
        for i in range(N):
            if visited[i]:
                continue
            cycles += 1
            cur = i
            while not visited[cur]:
                visited[cur] = True
                cur = int(sigma[b, cur].item())
        swaps[b] = N - cycles
    return swaps


def mse_perm(x, y):
    return torch.mean((x - y)**2, dim=[1, 2, 3])


def _gaussian_window(window_size=11, sigma=1.5, device="cpu", dtype=torch.float32):
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    g = g / g.sum()
    w = (g[:, None] @ g[None, :]).unsqueeze(0).unsqueeze(0)  # (1,1,ws,ws)
    return w


def ssim_perm(x, y, data_range=1.0, window_size=11, sigma=1.5, eps=1e-8):
    
    B, C, H, W = x.shape
    w = _gaussian_window(window_size, sigma, device=x.device, dtype=x.dtype)
    w = w.expand(C, 1, window_size, window_size)  # depthwise window

    mu_x = F.conv2d(x, w, padding=window_size // 2, groups=C)
    mu_y = F.conv2d(y, w, padding=window_size // 2, groups=C)

    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x2 = F.conv2d(x * x, w, padding=window_size // 2, groups=C) - mu_x2
    sigma_y2 = F.conv2d(y * y, w, padding=window_size // 2, groups=C) - mu_y2
    sigma_xy = F.conv2d(x * y, w, padding=window_size // 2, groups=C) - mu_xy

    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2

    ssim_map = ((2 * mu_xy + C1) * (2 * sigma_xy + C2)) / ((mu_x2 + mu_y2 + C1) * (sigma_x2 + sigma_y2 + C2) + eps
    )
    return ssim_map.mean(dim=(1, 2, 3))  # (B,)