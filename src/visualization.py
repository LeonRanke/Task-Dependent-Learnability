import math
import torch
import random
import logging
import matplotlib.pyplot as plt

from pathlib import Path
from einops import rearrange
from torch.utils.data import Dataset

from src.transformations.transformations import Encryptor
from src.models.jpdvt import Diffusion, get_2d_sincos_pos_embed
from src.transformations.transformations_utils import block_image, unblock_image





# 1. Transform Dataset
def plot_transformed_examples(
        num_samples: int, 
        test_set: Dataset, 
        transform: Encryptor, 
        save_path: str | Path, 
        logger: logging.Logger
    ) -> None:

    """
    Plots plain, encrypted and decrypted image pairs

    Args:
        num_samples (int): Number of examples to plot 
        test_set (Dataset): A pytorch Test dataset 
        transform (Encryptor): A transformation 
        save_path (str | Path): Where to save images to 
        logger (logging.Logger ): The logger
    """

    _, axs = plt.subplots(num_samples, 3, figsize=(3*4, num_samples*4))
    
    axs[0, 0].set_title("Plain")
    axs[0, 1].set_title("Encrypted")
    axs[0, 2].set_title("Decrypted")
    
    for i in range(num_samples):
        idx = random.randint(0, len(test_set) - 1)
        image = test_set[idx][0].unsqueeze(0)
        image_enc = transform.encrypt(image)
        image_dec = transform.decrypt(image_enc)
        
        axs[i, 0].imshow(image[0].permute(1, 2, 0))
        axs[i, 1].imshow(image_enc[0].permute(1, 2, 0))
        axs[i, 2].imshow(image_dec[0].permute(1, 2, 0))
        
        for j in range(3):
            axs[i, j].axis("off")
    
    plt.tight_layout()
    save_path = Path(save_path)
    save_path.mkdir(parents=True, exist_ok=True)
    save_name = save_path / f"{transform.name}.png"
    plt.savefig(save_name)
    plt.close()
    
    logger.info(f"Saved Test Transformation to {save_name}")



# 2. Classification
def plot_cls_examples(
        num_samples: int, 
        test_set: Dataset, 
        save_path: str| Path, 
        logger
    )-> None:

    """
    Plots example images and labels for image classification

    Args:
        num_samples (int): Number of examples to plot 
        test_set (Dataset): A pytorch Test dataset 
        save_path (str | Path): Where to save images to 
        logger (logging.Logger ): The logger
    """
    
    _, axs = plt.subplots(num_samples, num_samples, figsize=(num_samples*4, num_samples*4))
    
    for i in range(num_samples):
        for j in range(num_samples):
            idx = random.randint(0, len(test_set) - 1)
            
            sample = test_set[idx]
            image = sample[0]
            label = sample[2]["class_name"]
            
            axs[i, j].imshow(image.permute(1, 2, 0))
            axs[i, j].set_title(label)
            axs[i, j].axis("off")
            
    plt.tight_layout()
    save_name = Path(save_path) / "Examples.png"
    plt.savefig(save_name)
    plt.close()
    
    logger.info(f"Saved Test Samples to {save_name}")


def plot_cls_results(
    num_samples: int, 
    test_set: Dataset, 
    model: torch.nn.Module, 
    device: torch.device,
    save_path: str| Path, 
    logger: logging.Logger
):
    """
    Plots example images, GT labels and model predictions for image classification

    Args:
        num_samples (int): Number of examples to plot 
        test_set (Dataset): A pytorch Test dataset 
        model (torch.nn.Module): A classification Model
        device (torch.device): Where to run the model
        save_path (str | Path): Where to save images to 
        logger (logging.Logger ): The logger
    """
    
    model.eval()
    class_names = test_set.class_names # type: ignore

    _, axs = plt.subplots(num_samples, num_samples, figsize=(num_samples*4, num_samples*4))
    
    for i in range(num_samples):
        for j in range(num_samples):
            idx = random.randint(0, len(test_set) - 1) # type: ignore
            
            sample = test_set[idx]
            image = sample[0].unsqueeze(0).to(device)
            label = sample[2]["class_name"]
            
            with torch.no_grad():
                pred = model(image)
                
            image = image[0].detach().cpu()
            pred = pred.argmax(dim=1).detach().cpu().item()
            pred_class = class_names[pred]
            
            axs[i, j].imshow(image.permute(1, 2, 0))
            axs[i, j].set_title(f"GT: {label}, Pred: {pred_class}")
            axs[i, j].axis("off")
            
    plt.tight_layout()
    save_name = Path(save_path) / "Results.png"
    plt.savefig(save_name)
    plt.close()
    
    logger.info(f"Saved Test Samples to {save_name}")


# 3. Angle Prediction
def plot_ang_examples(
    num_samples: int, 
    test_set: Dataset, 
    save_path: str| Path, 
    logger: logging.Logger
):
    """
    Plots example images (2 independently rotated images) and relative angle

    Args:
        num_samples (int): Number of examples to plot 
        test_set (Dataset): A pytorch Test dataset 
        save_path (str | Path): Where to save images to 
        logger (logging.Logger ): The logger
    """

    _, axs = plt.subplots(2, num_samples, figsize=(num_samples*4, 2*4))
    
    for i in range(num_samples):
        idx = random.randint(0, len(test_set) - 1) # type: ignore
            
        sample = test_set[idx]
        image_0 = sample[0]
        image_1 = sample[1]
        angle = sample[2]
        angle_rad = torch.arctan2(angle[1], angle[0])
        angle_deg = angle_rad * (180 / math.pi)
            
        axs[0, i].imshow(image_0.permute(1, 2, 0))
        axs[1, i].imshow(image_1.permute(1, 2, 0))
        axs[0, i].set_title(f"GT angle: {angle_deg:.2f}")
        axs[0, i].axis("off")
        axs[1, i].axis("off")
            
    plt.tight_layout()
    save_name = Path(save_path) / "Examples.png"
    plt.savefig(save_name)
    plt.close()
    
    logger.info(f"Saved Test Samples to {save_name}")


def plot_ang_results(
    num_samples: int, 
    test_set: Dataset,
    model: torch.nn.Module, 
    device: torch.device,
    save_path: str| Path, 
    logger
):
    
    model.eval()
    _, axs = plt.subplots(2, num_samples, figsize=(num_samples*4, 2*4))
    
    for i in range(num_samples):
        idx = random.randint(0, len(test_set) - 1) # type: ignore
            
        sample = test_set[idx]
        image_0 = sample[0].unsqueeze(0).to(device)
        image_1 = sample[1].unsqueeze(0).to(device)
        
        angle = sample[2]
        angle_rad = torch.arctan2(angle[1], angle[0])
        angle_deg = angle_rad * (180 / math.pi)
        
        with torch.no_grad():
            pred = model(image_0, image_1)

        image_0 = image_0[0].detach().cpu()
        image_1 = image_1[0].detach().cpu()
        angle_rad_pred = torch.arctan2(pred[0, 1], pred[0, 0]).detach().cpu()
        angle_pred_deg = angle_rad_pred * (180 / math.pi)

        diff_rad = angle_rad_pred - angle_rad
        diff_rad = torch.arctan2(torch.sin(diff_rad), torch.cos(diff_rad))
        error_rad = diff_rad.abs()
        error_deg = error_rad * (180 / math.pi)
            
        axs[0, i].imshow(image_0.permute(1, 2, 0))
        axs[1, i].imshow(image_1.permute(1, 2, 0))
        axs[0, i].set_title(f"Angle Error: {error_deg:.2f}")
        axs[1, i].set_title(f"GT: {angle_deg:.1f}, Pred: {angle_pred_deg:.1f}")
        axs[0, i].axis("off")
        axs[1, i].axis("off")
            
    plt.tight_layout()
    save_name = Path(save_path) / "Results.png"
    plt.savefig(save_name)
    plt.close()
    
    logger.info(f"Saved Test Samples to {save_name}")


# 4. Angle Prediction
def plot_jps_examples(
    num_samples: int, 
    test_set: Dataset, 
    save_path: str| Path, 
    logger: logging.Logger
):
    """
    Plots examples permuted (puzzled) and original image

    Args:
        num_samples (int): Number of examples to plot 
        test_set (Dataset): A pytorch Test dataset 
        save_path (str | Path): Where to save images to 
        logger (logging.Logger ): The logger
    """

    _, axs = plt.subplots(2, num_samples,  figsize=(num_samples*4, 2*4))
    
    for i in range(num_samples):
        idx = random.randint(0, len(test_set) - 1)
        sample = test_set[idx]
        image = sample[0]
        image_perm = sample[1]
            
        axs[0, i].imshow(image.permute(1, 2, 0))
        axs[1, i].imshow(image_perm.permute(1, 2, 0))
        axs[0, i].set_title("Original")
        axs[1, i].set_title("Puzzled")
        axs[0, i].axis("off")
        axs[1, i].axis("off")
            
    plt.tight_layout()
    save_name = Path(save_path) / "Test_samples.png"
    plt.savefig(save_name)
    plt.close()
    
    logger.info(f"Saved Test Samples to {save_name}")


def plot_jps_results(
    num_samples: int,
    test_set: Dataset,
    model: torch.nn.Module,
    diffusion: Diffusion,
    device: torch.device,
    save_path: str| Path, 
    logger: logging.Logger,
    cfg: dict
):
    
    # Get Shapes
    image_size = test_set.image_size[0]
    puzzle_size = test_set.puzzle_size[0]
    model_patch_size = cfg["model"]["model_patch_size"] 
    piece_size = int(image_size / puzzle_size)
    patches_per_piece = int(piece_size / model_patch_size)
    embed_dim = 8

    # Reference positions for block-level matching (size = blocks_per_dim^2)
    reference_pos = torch.tensor(get_2d_sincos_pos_embed(embed_dim, grid_size=puzzle_size), device=device, dtype=torch.float32)
    
    _, axs = plt.subplots(3, num_samples, figsize=(num_samples*4, 3*4))
    model.eval()
    
    with torch.inference_mode():
        for j in range(num_samples):
            rnd_idx = random.randint(0, len(test_set) - 1)
            
            sample = test_set[rnd_idx]
            image = sample[0]
            image_permuted = sample[1].to(device)
                    
            # Initialize positional embedding tokens for the model (B, num_patches, embed_dim)
            pos_embed_shape = [1, (patches_per_piece ** 2) * (puzzle_size ** 2), embed_dim]
            pos_embed = torch.randn(pos_embed_shape, device=device, dtype=torch.float32)
            
            # Reverse Diffusion Process
            for i in reversed(range(diffusion.num_timesteps)):
                t = torch.full((pos_embed_shape[0], ), i, device=device, dtype=torch.float32)
                _, pred_pos_embed = model(image_permuted.unsqueeze(0), t, pos_embed)
                
                if i > 0:
                    # Calculate next step using predicted time embeddings
                    sqrt_alpha_t = diffusion.sqrt_alphas_cumprod[i] ** 2
                    sqrt_alpha_prev = diffusion.sqrt_alphas_cumprod[i-1] ** 2

                    # Simple DDIM step
                    pred_noise = (pos_embed - sqrt_alpha_t * pred_pos_embed) / torch.sqrt(1.0 - sqrt_alpha_t ** 2)
                    pos_embed = sqrt_alpha_prev * pred_pos_embed + torch.sqrt(1 - sqrt_alpha_prev ** 2) * pred_noise
                        
                else:
                    # Final step - return clean prediction
                    pos_embed = pred_pos_embed
                    
            # Convert token-level pos embeds to piece-level (B, N, embed_dim)
            pred_pos_embed = rearrange(pos_embed, 'b (p1 h1 p2 w1) d -> b (p1 p2) (h1 w1) d', p1=puzzle_size, p2=puzzle_size, h1=patches_per_piece, w1=patches_per_piece)
            pred_pos_embed_avg = pred_pos_embed.mean(dim=2)
            distances = torch.cdist(pred_pos_embed_avg, reference_pos.unsqueeze(0), p=1)  # Manhattan distance
            pred = distances[0].argmin(dim=1).cpu().numpy()
            
            # Reconstruct Image
            image_reconstructed = block_image(image_permuted, piece_size) # type: ignore
            image_reconstructed = image_reconstructed[:, pred.argsort(), :, :, :]
            image_reconstructed = unblock_image(image_reconstructed, image_size).cpu()[0] 
            
            # Plot results
            axs[0, j].imshow(image.permute(1, 2, 0))
            axs[0, j].set_title("Original")
            axs[0, j].axis("off")

            axs[1, j].imshow(image_permuted.cpu().permute(1, 2, 0))
            axs[1, j].set_title("Puzzled")
            axs[1, j].axis("off")

            axs[2, j].imshow(image_reconstructed.permute(1, 2, 0))
            axs[2, j].set_title("Reconstructed")
            axs[2, j].axis("off")
            
    plt.tight_layout()
    save_name = Path(save_path) / "Results.png"
    plt.savefig(save_name)
    plt.close()
    
    logger.info(f"Saved Test Samples to {save_name}")