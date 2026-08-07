import cv2
import time
import json
import math
import torch
import logging
import numpy as np
import torchvision.transforms.functional as TF

from pathlib import Path
from typing import Literal
from einops import rearrange
from torch.utils.data import DataLoader
from torchvision.transforms import InterpolationMode

from src.models.jpdvt import Diffusion, get_2d_sincos_pos_embed
from src.transformations.transformations import Encryptor, block_image, unblock_image
from src.utils import tensor_to_uint, hungarian_assignment, min_swaps_to_match, mse_perm, ssim_perm



# 1. Transform Dataset
@torch.no_grad()
def write_split(
    loader: DataLoader, 
    transform: Encryptor,
    target_root_dir: str | Path,
    split_name: Literal["train", "test", "val"],
    metadata: dict,
    logger: logging.Logger,    
    log_every: int=100
) -> dict:

    """
    Transform images in a dataset and save them to disk creating a transformed dataset

    Args:
        loader (DataLoader): A pytorch dataloader of plain images
        transform (Encryptor): A transformation operator, creating transformed images
        target_root_dir (str | Path): Root dir of the dataset to be crated (i.e where to save transformed images to)
        split_name (Literal["train", "test", "val"]): Name of the dataset split being processed
        metadata (dict): Metadata concerning dataset creation
        logger (logging.Logger): The logger
        log_every (int=100): At which intervals to report progress
    Returns:
        stats (dict): Statistics concerning Dataset creation 
    """
    
    idx = 0

    if split_name == "train":
        image_dir = "Training Data" 
    elif split_name == "val":
        image_dir = "Validation Data"
    elif split_name == "test":
        image_dir = "Testing Data"
        
    target_split_dir = Path(target_root_dir, image_dir)
    target_split_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"[{split_name}] Writing {len(loader.dataset)} samples to {target_split_dir}")
    
    num_batches = len(loader)
    start_time = time.time()
    
    with torch.inference_mode():
        for batch_idx, batch in enumerate(loader):
            images = transform.encrypt(batch[0])
            batch_metadata = batch[2]

            for b in range(images.shape[0]):
                image = tensor_to_uint(images[b])
                class_name = batch_metadata["class_name"][b]

                image_path = target_split_dir / class_name
                Path(image_path).mkdir(parents=True, exist_ok=True)
                image_name = f"image_{idx:08d}.png"
                image_path = Path(image_path, image_name)

                ok = cv2.imwrite(image_path, image)
                if not ok:
                    raise IOError(f"Failed to write Image to {image_path/ image_name}")
                idx += 1
                
            if batch_idx % log_every == 0:
                elapsed = time.time() - start_time
                logger.info(f"[{split_name}] Batch {batch_idx}/{num_batches} complete, {idx} images in {elapsed:.1f}s")
   
    elapsed = time.time() - start_time
    
    # Metadata
    payload = {
        **metadata,
        "split": split_name,
        "num_samples": idx,
        "created_unix": time.time(),
        "pytorch": torch.__version__,
    }
    
    metadata_path = Path(target_root_dir, image_dir, "metadata.json")
    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)

    stats = {"num_samples": idx,
             "path": Path(target_root_dir, image_dir),
             "next_idx": idx,
             "elapsed_time": elapsed}
    
    logger.info(f"[{split_name}] Finished writing {idx} images to {target_split_dir} in {elapsed:.1f}s")
    return stats


@torch.no_grad()
def write_split_rotated(
    loader: DataLoader, 
    transform: Encryptor,
    target_root_dir: str | Path,
    split_name: Literal["train", "val", "test",],
    metadata: dict,
    logger: logging.Logger,    
    log_every: int=100
) -> dict:

    """
    Transform and rotate images in a dataset and save them to disk creating a transformed dataset
    
    Args:
        loader (DataLoader): A pytorch dataloader of plain images
        transform (Encryptor): A transformation operator, creating transformed images
        target_root_dir (str | Path): Root dir of the dataset to be crated (i.e where to save transformed images to)
        split_name (Literal["train", "test", "val"]): Name of the dataset split being processed
        metadata (dict): Metadata concerning dataset creation
        logger (logging.Logger): The logger
        log_every (int=100): At which intervals to report progress
    Returns:
        stats (dict): Statistics concerning Dataset creation 
    """
    
    idx = 0
    labels = []
    crop_size = [304, 304]
    rng = np.random.default_rng(42)
    
    if split_name == "train":
        split_dir = "Training Data" 
    elif split_name == "val":
        split_dir = "Validation Data"
    elif split_name == "test":
        split_dir = "Testing Data"
        
    image_dir = Path(target_root_dir, split_dir, "images")
    label_dir = Path(target_root_dir, split_dir, "labels")
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"[{split_name}] Writing {len(loader.dataset)} samples to {image_dir}")
    
    num_batches = len(loader)
    start_time = time.time()
    
    with torch.inference_mode():
        for batch_idx, batch in enumerate(loader):
            images = batch[0]
            
            for b in range(images.shape[0]):
                image = images[b].unsqueeze(0)
                alpha_1 = float(rng.uniform(0, 360))
                alpha_2 = float(rng.uniform(0, 360))

                image_1 = TF.rotate(image, alpha_1, interpolation=InterpolationMode.BILINEAR, expand=False, fill=[0.0])
                image_1 = TF.center_crop(image_1, output_size=crop_size)
                image_1 = transform.encrypt(image_1)[0]

                image_1 = tensor_to_uint(image_1)
                image_1_name = f"image_{idx:08d}_1.png"
                image_1_path = Path(image_dir, image_1_name)
                ok = cv2.imwrite(image_1_path, image_1)
                if not ok:
                    raise IOError(f"Failed to write Image to {image_dir / image_1_name}") 

                image_2 = TF.rotate(image, alpha_2, interpolation=InterpolationMode.BILINEAR, expand=False, fill=[0.0])
                image_2 = TF.center_crop(image_2, output_size=crop_size)
                image_2 = transform.encrypt(image_2)[0]
                   
                image_2 = tensor_to_uint(image_2)
                image_2_name = f"image_{idx:08d}_2.png"
                image_2_path = Path(image_dir, image_2_name)
                ok = cv2.imwrite(image_2_path, image_2)
                if not ok:
                    raise IOError(f"Failed to write Image to {image_dir / image_2_name}") 
                
                theta_deg = (((alpha_2 - alpha_1) + 180.0) % 360.0) - 180.0
                theta_rad = math.radians(theta_deg)
                theta_cos = float(math.cos(theta_rad))
                theta_sin = float(math.sin(theta_rad))

                label = {
                    "id": idx,
                    "image_1": image_1_name,
                    "image_2": image_2_name,
                    "theta_deg": theta_deg,
                    "theta_rad": theta_rad,
                    "theta_cos": theta_cos,
                    "theta_sin": theta_sin,
                    }
                labels.append(label)
                
                idx += 1
                
            if batch_idx % log_every == 0:
                elapsed = time.time() - start_time
                logger.info(f"[{split_name}] Batch {batch_idx}/{num_batches} complete, {idx} images in {elapsed:.1f}s")
   
    elapsed = time.time() - start_time
    
    # Metadata
    payload_metadata = {
        **metadata,
        "split": split_name,
        "num_samples": idx,
        "created_unix": time.time(),
        "pytorch": torch.__version__,
        }
    
    payload_label = {
        "metadata": {**payload_metadata},
        "labels": labels
        }
    
    with open(Path(label_dir, "labels.json"), "w", encoding="utf-8") as file:
        json.dump(payload_label, file, indent=2)

    stats = {"num_samples": idx,
             "path": image_dir,
             "label_path": label_dir,
             "next_idx": idx,
             "elapsed_time": elapsed}
    
    logger.info(f"[{split_name}] Finished writing {idx} images to {image_dir} in {elapsed:.1f}s")

    return stats       



# 2. Classification
def train_cls(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: torch.nn.Module,
    device: torch.device,
    epoch: int,
    logger: logging.Logger,
    cfg: dict
) -> dict[str, float]:

    """
    Performs a single epoch of Classification training

    Args:
        model (torch.nn.Module): A PyTorch Classification model
        loader (DataLoader) A PyTorch train set Dataloader 
        optimizer (torch.optim.Optimizer) A PyTorch Optimizer
        loss_fn (torch.nn.Module): The loss function for training
        device (torch.device): Either to train (either "CUDA" for GPU or "CPU")
        epoch (int): The current epoch
        logger (logging.Logger): The logger
        cfg (dict): The configuration file
    Returns:
        metrics (dict): Metrics concerning the trained epoch
    """
    
    model.train()
    
    running_loss = 0.0
    running_acc = 0.0
    num_batches = 0
    
    log_every = cfg["train"]["log_every"]
    start_time = time.perf_counter()
    
    for step, batch in enumerate(loader, start=1):
        images = batch[0].to(device)
        labels = batch[1].to(device)
        
        optimizer.zero_grad()
        
        pred = model(images)
        loss = loss_fn(pred, labels)
        
        loss.backward()
        optimizer.step()
        
        pred_class = torch.argmax(torch.softmax(pred, dim=1), dim=1)
        running_loss += float(loss.detach().item())
        running_acc += float((pred_class == labels).sum().detach().item() / len(pred))
        num_batches += 1
        
        if step % log_every == 0:
            elapsed_time = time.perf_counter() - start_time
            logger.info(
                f"[train] Epoch={epoch+1} step={step}/{len(loader)} "
                f"Loss={running_loss/num_batches:.6f} "
                f"Accuracy={running_acc/num_batches:.4f} "
                f"Elapsed Time: {elapsed_time:.2f}s"
            )
            
    epoch_time = time.perf_counter() - start_time
    
    metrics = {
        "loss": running_loss / max(num_batches, 1),
        "accuracy": running_acc / max(num_batches, 1),
        "time": epoch_time
    }
    return metrics


@torch.no_grad()
def evaluate_cls(
    model: torch.nn.Module,
    loader: DataLoader,
    loss_fn: torch.nn.Module,
    device: torch.device,
    epoch: int,
    logger: logging.Logger,
) -> dict[str, float]:

    """
     Performs a validation run
    
    Args:
        model (torch.nn.Module): A PyTorch Classification model
        loader (DataLoader) A PyTorch validation set Dataloader 
        loss_fn (torch.nn.Module): The loss function for evaluation
        device (torch.device): Either to train (either "CUDA" for GPU or "CPU")
        epoch (int): The current epoch
        logger (logging.Logger): The logger
    Returns:
        metrics (dict): Metrics concerning the evaluation
    """
    
    model.eval()
    
    running_loss = 0.0
    running_acc = 0.0
    num_batches = 0
    
    start_time = time.perf_counter()
    
    for step, batch in enumerate(loader, start=1):
        images = batch[0].to(device)
        labels = batch[1].to(device)
        
        pred = model(images)
        loss = loss_fn(pred, labels)
        
        pred_class = torch.argmax(torch.softmax(pred, dim=1), dim=1)
        running_loss += float(loss.detach().item())
        running_acc += float((pred_class == labels).sum().detach().item() / len(pred))
        num_batches += 1
            
    epoch_time = time.perf_counter() - start_time
    
    logger.info(
        f"[eval] Epoch={epoch+1} step={step}/{len(loader)} "
        f"Loss={running_loss / max(num_batches, 1):.6f} "
        f"Accuracy={running_acc / max(num_batches, 1):.6f} "
        f"Elapsed Time: {epoch_time:.2f}s"
    )
    
    metrics = {
        "loss": running_loss / max(num_batches, 1),
        "accuracy": running_acc / max(num_batches, 1),
        "time": epoch_time
    }
    return metrics



# 3. Angle Prediction
def train_ang(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: torch.nn.Module,
    device: torch.device,
    epoch: int,
    logger: logging.Logger,
    cfg: dict
) -> dict[str, float]:

    """
    Performs a single epoch of Angle Prediction training

    Args:
        model (torch.nn.Module): A PyTorch AnglePrediction model
        loader (DataLoader) A PyTorch train set Dataloader 
        optimizer (torch.optim.Optimizer) A PyTorch Optimizer
        loss_fn (torch.nn.Module): The loss function for training
        device (torch.device): Either to train (either "CUDA" for GPU or "CPU")
        epoch (int): The current epoch
        logger (logging.Logger): The logger
        cfg (dict): The configuration file
    Returns:
        metrics (dict): Metrics concerning the trained epoch
    """
    
    model.train()
    
    running_loss = 0.0
    num_batches = 0
    
    log_every = cfg["train"]["log_every"]
    start_time = time.perf_counter()
    
    for step, batch in enumerate(loader, start=1):
        images_0 = batch[0].to(device)
        images_1 = batch[1].to(device)
        angles = batch[2].to(device)
        
        optimizer.zero_grad()
        
        pred = model(images_0, images_1)
        loss = loss_fn(pred, angles)
        
        loss.backward()
        optimizer.step()
        
        running_loss += float(loss.detach().item())
        num_batches += 1
        
        if step % log_every == 0:
            elapsed_time = time.perf_counter() - start_time
            logger.info(
                f"[train] Epoch={epoch+1} step={step}/{len(loader)} "
                f"Loss={running_loss/num_batches:.6f} "
                f"Elapsed Time: {elapsed_time:.2f}s"
            )
            
    epoch_time = time.perf_counter() - start_time
    
    metrics = {
        "loss": running_loss / max(num_batches, 1),
        "time": epoch_time
    }
    
    return metrics


@torch.no_grad()
def evaluate_ang(
    model: torch.nn.Module,
    loader: DataLoader,
    loss_fn: torch.nn.Module,
    device: torch.device,
    epoch: int,
    logger: logging.Logger,
) -> dict[str, float]:

    """
    Performs a validation run
    
    Args:
        model (torch.nn.Module): A PyTorch AnglePrediction model
        loader (DataLoader) A PyTorch validation set Dataloader 
        loss_fn (torch.nn.Module): The loss function for evaluation
        device (torch.device): Either to train (either "CUDA" for GPU or "CPU")
        epoch (int): The current epoch
        logger (logging.Logger): The logger
    Returns:
        metrics (dict): Metrics concerning the evaluation
    """
    
    model.eval()
    
    running_loss = 0.0
    num_batches = 0
    
    start_time = time.perf_counter()
    
    for step, batch in enumerate(loader, start=1):
        images_0 = batch[0].to(device)
        images_1 = batch[1].to(device)
        angles = batch[2].to(device)
        
        pred = model(images_0, images_1)
        loss = loss_fn(pred, angles)
        
        running_loss += float(loss.detach().item())
        num_batches += 1
            
    epoch_time = time.perf_counter() - start_time
    
    logger.info(
        f"[eval] Epoch={epoch+1} step={step}/{len(loader)} " # type: ignore
        f"Loss={running_loss / max(num_batches, 1):.6f} "
        f"Elapsed Time: {epoch_time:.2f}s"
    )
    
    metrics = {
        "loss": running_loss / max(num_batches, 1),
        "time": epoch_time
    }
    
    return metrics


@torch.no_grad()
def test_ang(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict:

    """
    Performs a test run
    
    Args:
        model (torch.nn.Module): A PyTorch AnglePrediction model
        loader (DataLoader) A PyTorch validation set Dataloader 
        device (torch.device): Either to train (either "CUDA" for GPU or "CPU")
    Returns:
        results(dict): Angle prediction results
    """
    
    model.eval()
    all_targets = []
    all_predictions = []
    eps = 1e-10

    for batch in loader:
        images_0 = batch[0].to(device)
        images_1 = batch[1].to(device)
        angles = batch[2].to(device)

        predictions = model(images_0, images_1)
           
        # Normalize
        predictions = predictions / (predictions.norm(dim=1, keepdim=True) + eps)
        angles = angles / (angles.norm(dim=1, keepdim=True) + eps)

        all_targets.append(angles.detach().cpu())
        all_predictions.append(predictions.detach().cpu())

    y = torch.cat(all_targets, dim=0)
    y_pred = torch.cat(all_predictions, dim=0)
    N = y.shape[0]

    # Angles in Radiants
    angle_rad = torch.arctan2(y[:, 1], y[:, 0])
    angle_rad_pred = torch.arctan2(y_pred[:, 1], y_pred[:, 0])

    # Differences
    diff_rad = angle_rad_pred - angle_rad
    diff_rad = torch.arctan2(torch.sin(diff_rad), torch.cos(diff_rad))
    error_rad = diff_rad.abs()
    error_deg = error_rad * (180 / math.pi)

    # Threshold accuracies
    acc_1 = (error_deg < 1.0).float().mean().item() * 100
    acc_10 = (error_deg < 10.0).float().mean().item() * 100
    acc_15 = (error_deg < 15.0).float().mean().item() * 100

    results = {
        "N": N,
        "mean_rad": error_rad.mean().item(),
        "std_rad": error_rad.std().item(),
        "max_rad": error_rad.max().item(),
        "min_rad":error_rad.min().item(),

        "mean_deg": error_deg.mean().item(),
        "std_deg": error_deg.std().item(),
        "max_deg": error_deg.max().item(),
        "min_deg":error_deg.min().item(),
        
        "acc_1": acc_1,
        "acc_10": acc_10,
        "acc_15": acc_15,
    }

    return results



# 4. Jigsaw Puzzle Solving
def train_jps(
    model: torch.nn.Module,
    diffusion: Diffusion,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    logger: logging.Logger,
    cfg: dict
) -> dict[str, float]:
    
    # Get Shapes
    image_size = cfg["data"]["image_size"]
    puzzle_size = cfg["run"]["puzzle_size"]
    model_patch_size = cfg["model"]["model_patch_size"]
    piece_size = int(image_size / puzzle_size)
    patches_per_piece = int(piece_size / model_patch_size)
    
    model.train()
    
    running_loss = 0.0
    num_batches = 0
    
    log_every = cfg["train"]["log_every"]
    start_time = time.perf_counter()
    
    for step, batch in enumerate(loader, start=1):
        
        images_permuted = batch[1].to(device)
        gt_permutation = batch[2].to(device)
        B = images_permuted.size(0)
        
        # Construct Positional Embedding
        pos_embed = get_2d_sincos_pos_embed(embed_dim=8, grid_size=puzzle_size)
        pos_embed = torch.tensor(pos_embed).unsqueeze(0).repeat(B, 1, 1).to(device)
        
        # Permute Positional Embedding (with same permutation as images)
        batch_idx = torch.arange(B, device=device).unsqueeze(1)
        pos_embed_permuted = pos_embed[batch_idx, gt_permutation]
        
        # Patchify Pos embeddings (so that #pos embeddings is equal to the number of input patches of the transformer)
        pos_embed_permuted = pos_embed_permuted.unsqueeze(2).repeat(1, 1, patches_per_piece**2, 1) # [B, num_pieces, patches_per_piece**2 ,embed_dim]
        pos_embed_permuted = rearrange(pos_embed_permuted, 'c (p1 p2) (h1 w1) d -> c (p1 h1 p2 w1) d', p1=puzzle_size, p2=puzzle_size, h1=patches_per_piece, w1=patches_per_piece)
        
        # Diffuse Positional Embeddings
        t = torch.randint(0, diffusion.num_timesteps, (B,)).to(device)
        pos_embed_permuted_diffused = diffusion.diffuse(pos_embed_permuted, t)
        
         # Forward Pass
        _, pos_embed_pred = model(images_permuted, t, pos_embed_permuted_diffused)
        
        # Compute Loss (difference between GT pos embeddings and pred pos embeddings)
        loss = (pos_embed_permuted - pos_embed_pred) ** 2
        loss = loss.mean()
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        running_loss += float(loss.detach().item())
        num_batches += 1
        
        if step % log_every == 0:
            elapsed_time = time.perf_counter() - start_time
            logger.info(
                f"[train] Epoch={epoch+1} step={step}/{len(loader)} "
                f"Loss={running_loss/num_batches:.6f} "
                f"Elapsed Time: {elapsed_time:.2f}s"
            )
            
    epoch_time = time.perf_counter() - start_time
    
    metrics = {
        "loss": running_loss / max(num_batches, 1),
        "time": epoch_time
    }
    return metrics


@torch.no_grad()
def evaluate_jps(
    model: torch.nn.Module,
    diffusion: Diffusion,
    loader: DataLoader,
    device: torch.device,
    logger: logging.Logger,
    cfg: dict
) -> dict[str, float]:
    
    # Get Shapes
    image_size = cfg["data"]["image_size"]
    puzzle_size = cfg["run"]["puzzle_size"]
    model_patch_size = cfg["model"]["model_patch_size"]
    piece_size = int(image_size / puzzle_size)
    patches_per_piece = int(piece_size / model_patch_size)
    
    model.eval()
    
    running_loss = 0.0
    num_batches = 0
    
    start_time = time.perf_counter()
    
    for step, batch in enumerate(loader):
        images_permuted = batch[1].to(device)
        gt_permutation = batch[2].to(device)
        B = images_permuted.size(0)
        
        # Construct Positional Embedding
        pos_embed = get_2d_sincos_pos_embed(embed_dim=8, grid_size=puzzle_size)
        pos_embed = torch.tensor(pos_embed).unsqueeze(0).repeat(B, 1, 1).to(device)
        
        # Permute Positional Embedding (with same permutation as images)
        batch_idx = torch.arange(B, device=device).unsqueeze(1)
        pos_embed_permuted = pos_embed[batch_idx, gt_permutation]
        
        # Patchify Pos embeddings (so that #pos embeddings is equal to the number of input patches of the transformer)
        pos_embed_permuted = pos_embed_permuted.unsqueeze(2).repeat(1, 1, patches_per_piece**2, 1) # [B, num_pieces, patches_per_piece**2 ,embed_dim]
        pos_embed_permuted = rearrange(pos_embed_permuted, 'c (p1 p2) (h1 w1) d -> c (p1 h1 p2 w1) d', p1=puzzle_size, p2=puzzle_size, h1=patches_per_piece, w1=patches_per_piece)
        
        # Diffuse Positional Embeddings
        t = torch.randint(0, diffusion.num_timesteps, (B,)).to(device)
        pos_embed_permuted_diffused = diffusion.diffuse(pos_embed_permuted, t)
        
         # Forward Pass
        _, pos_embed_pred = model(images_permuted, t, pos_embed_permuted_diffused)
        
        # Compute Loss (difference between GT pos embeddings and pred pos embeddings)
        loss = (pos_embed_permuted - pos_embed_pred) ** 2
        loss = loss.mean()
        
        running_loss += float(loss.detach().item())
        num_batches += 1
        
    epoch_time = time.perf_counter() - start_time
    
    logger.info(
        f"[eval] Loss={running_loss / max(num_batches, 1):.6f} "
        f"Elapsed Time: {epoch_time:.2f}s"
    )
    
    metrics = {
        "loss": running_loss / max(num_batches, 1),
        "time": epoch_time
    }
    
    return metrics


@torch.no_grad()
def test_jps(
    model: torch.nn.Module,
    diffusion: Diffusion,
    loader: DataLoader,
    device: torch.device,
    cfg: dict
) -> dict[str, float]:
    
    # Get Shapes
    image_size = cfg["data"]["image_size"]
    puzzle_size = cfg["run"]["puzzle_size"]
    model_patch_size = cfg["model"]["model_patch_size"]
    piece_size = int(image_size / puzzle_size)
    patches_per_piece = int(piece_size / model_patch_size)
    embed_dim = 8
    
    # Reference positions for block-level matching (size = blocks_per_dim^2)
    reference_pos = torch.tensor(get_2d_sincos_pos_embed(embed_dim, grid_size=puzzle_size), device=device, dtype=torch.float32)
    
    # Initialize Metrics
    num_puzzles, total_pieces = 0, 0                                # 0. Total number of Puzzles/Pieces
    num_puzzles_correct_strict, num_pieces_correct_strict = 0, 0    # 1. Strict argmin stats (can have duplicate placements)
    num_puzzles_correct_hung, num_pieces_correct_hung  = 0, 0       # 2. Stats using hungarian algorithm (no duplicates)
    sum_swaps, swaps_all = 0, []                                    # 3. Number of swaps necessary to make prediction correct
    sum_mse, sum_ssim = 0.0, 0.0                                    # 4. Image similarity metrics (Original <-> Reconstructed)
    
    model.eval()
    
    with torch.inference_mode():
        for batch in loader:
            images = batch[0].to(device)
            images_permuted = batch[1].to(device)
            gt_permutations = batch[2].to(device)
            B = images_permuted.size(0)
            
            # Initialize positional embedding tokens for the model (B, num_patches, embed_dim)
            pos_embed_shape = [B, (patches_per_piece ** 2) * (puzzle_size ** 2), embed_dim]
            pos_embed = torch.randn(pos_embed_shape, device=device, dtype=torch.float32)
            
            # Reverse Diffusion Process 
            for i in reversed(range(diffusion.num_timesteps)):
                t = torch.full((B, ), i, device=device, dtype=torch.float32)
                _, pred_pos_embed = model(images_permuted, t, pos_embed)
                
                if i > 0:
                    # Calculate next step using predicted time embeddings
                    sqrt_alpha_t = diffusion.sqrt_alphas_cumprod[i]
                    sqrt_alpha_prev = diffusion.sqrt_alphas_cumprod[i-1]
                    
                    # Simple DDIM step
                    pred_noise = (pos_embed - sqrt_alpha_t * pred_pos_embed) / (torch.sqrt(1.0 - sqrt_alpha_t ** 2))
                    pos_embed = sqrt_alpha_prev * pred_pos_embed + torch.sqrt(1.0 - sqrt_alpha_prev ** 2) * pred_noise

                else:
                    # Final step - return clean prediction
                    pos_embed = pred_pos_embed
                    
            # Convert token-level pos embeds to piece-level (B, N, embed_dim)
            pred_pos_embed = rearrange(pos_embed, "b (p1 h1 p2 w1) d -> b (p1 p2) (h1 w1) d", p1=puzzle_size, p2=puzzle_size, h1=patches_per_piece, w1=patches_per_piece)
            pred_pos_embed_avg = pred_pos_embed.mean(dim=2)
            distances = torch.cdist(pred_pos_embed_avg, reference_pos.unsqueeze(0), p=1) 
        
        
            # Evaluate Predictions ============================================
            # 0. Count of puzzles/pieces
            num_puzzles += B
            total_pieces += B * puzzle_size ** 2
            
            # 1. Strict (argmin) piece positions
            pred_permutation_strict = distances.argmin(dim=2)
            num_pieces_correct_strict += (pred_permutation_strict == gt_permutations).sum().item()
            num_puzzles_correct_strict += (pred_permutation_strict == gt_permutations).all(dim=1).sum().item()
            
            # 2. Hungarian piece positions
            pred_permutations_hung = hungarian_assignment(distances)
            num_pieces_correct_hung += (pred_permutations_hung == gt_permutations).sum().item()
            num_puzzles_correct_hung += (pred_permutations_hung == gt_permutations).all(dim=1).sum().item()

            # 3. Number of swaps to GT (Requires Hungarian Permutation)
            swaps = min_swaps_to_match(gt_permutations, pred_permutations_hung)
            sum_swaps += swaps.sum().item()
            swaps_all.append(swaps.detach().cpu())
            
            # 4. Reconstructed Image similarity
            permuted_pieces = block_image(images_permuted, [piece_size, piece_size])
            reconstructed_pieces = torch.empty_like(permuted_pieces)
            scatter_idx = pred_permutations_hung[:, :, None, None, None].expand_as(reconstructed_pieces)
            reconstructed_pieces.scatter_(1, scatter_idx, permuted_pieces)
            reconstructed_images = unblock_image(reconstructed_pieces, [image_size, image_size])
            
            sum_mse += mse_perm(images.clamp(0, 1), reconstructed_images.clamp(0, 1)).sum().item()
            sum_ssim += ssim_perm(images.clamp(0, 1), reconstructed_images.clamp(0, 1)).sum().item()
   
    
    # Return Results as dict
    all_swaps = torch.cat(swaps_all, dim=0).numpy()
    results = {
        "number_puzzles": [num_puzzles],
        "number_pieces": [total_pieces],
        
        "num_puzzles_correct_strict": [num_puzzles_correct_strict],
        "num_pieces_correct_strict": [num_pieces_correct_strict],
        "percent_puzzles_correct_strict": [num_puzzles_correct_strict / num_puzzles * 100],
        "percent_pieces_correct_strict": [num_pieces_correct_strict / total_pieces * 100],
        
        "puzzles_correct_hung": [num_puzzles_correct_hung],
        "pieces_correct_hung": [num_pieces_correct_hung],
        "percent_puzzles_correct_hung": [num_puzzles_correct_hung / num_puzzles * 100],
        "percent_pieces_correct_hung": [num_pieces_correct_hung / total_pieces * 100],
       
        "swaps_to_gt_mean": [float(all_swaps.mean())],
        "swaps_to_gt_median": [float(np.median(all_swaps))],
        "swaps_to_gt_p90": [float(np.percentile(all_swaps, 90))],

        "mean_mse": [sum_mse / num_puzzles],
        "mean_ssim": [sum_ssim / num_puzzles]                       
    }
    return results