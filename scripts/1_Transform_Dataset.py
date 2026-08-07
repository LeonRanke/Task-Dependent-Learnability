import os
import sys
import torch
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import build_cls_dataset
from src.visualization import plot_transformed_examples
from src.modelling import write_split, write_split_rotated
from src.transformations.transformations import build_transformation
from src.utils import load_config, make_run_dir, build_logger, save_resolved_config, seed_everything



def main(cfg: dict):
    # 1. Setup ===============================================================================
    
    # Build Logging
    cfg["run"]["name"] = f"{cfg['run']['enc_name']}_{cfg['run']['enc_scale']}"
    run_dir = make_run_dir(base_dir="Runs/Transforms", run_name=cfg["run"]["name"])
    logger = build_logger(run_dir)

    # Setup Key Path
    if cfg["run"]["rotated"]:
        key_path = Path("Keys", cfg["data"]["name"]+f"_{cfg['transform']['image_size']}_Rotated")
    else:
        key_path = Path("Keys", cfg["data"]["name"]+f"_{cfg['transform']['image_size']}")
    cfg["transform"]["key_path"] = str(key_path)

    # Save Resolved config File
    seed_everything(cfg["run"]["seed"])
    save_resolved_config(run_dir / "resolved_config.yaml", cfg)


    # 2. Create Datasets =====================================================================
    logger.info("Building Datasets ...")
    plain_root_dir = cfg["data"]["root_dir"]

    if cfg["run"]["rotated"]:
        # Keep images large they will be resized later on
        image_size = [416, 416]
    else:
        # Resize now
        image_size = [cfg['transform']['image_size'], cfg['transform']['image_size']]

    train_set = build_cls_dataset(plain_root_dir, split="train", image_size=image_size)
    val_set = build_cls_dataset(plain_root_dir, split="val", image_size=image_size)

    logger.info(f"Train set with {len(train_set)} samples")
    logger.info(f"Validation set with {len(val_set)} samples")

    train_loader = torch.utils.data.DataLoader(train_set, batch_size=cfg["train"]["batch_size"], shuffle=False, num_workers=cfg["data"]["num_workers"], pin_memory=True)
    val_loader = torch.utils.data.DataLoader(val_set, batch_size=cfg["train"]["batch_size"], shuffle=False, num_workers=cfg["data"]["num_workers"], pin_memory=True)


    # 3. Get the Transformation ==============================================================
    logger.info("Building Transformation...")

    transform_name = str(cfg["run"]["enc_name"])
    transform_scale = cfg["run"]["enc_scale"]
    transform = build_transformation(transform_name, image_size=[cfg['transform']['image_size'], cfg['transform']['image_size']], block_size=[transform_scale, transform_scale], key_path=key_path, mode="generate", sigma=float(transform_scale))

    save_path = Path(run_dir) / "Plots"
    plot_transformed_examples(4, val_set, transform, save_path, logger)


    # 4. Transform Dataset ===================================================================
    logger.info("Transforming Dataset...")
    
    metadata = {
        "dataset": cfg['data']['name'],
        "image_size": cfg['transform']['image_size'],
        "enc_type": transform_name,
        "enc_scale": transform_scale,
        "key_path": str(key_path),
        "source_root_dir": plain_root_dir,
    }

    if cfg["run"]["rotated"]:
        root_dir = Path("Data", "processed", f"{cfg['data']['name']}_{cfg['transform']['image_size']}_Rotated", f"{transform_name}_{transform_scale}")
        if root_dir.exists():
            logger.info(f"Dataset at {root_dir} already exist, skipping!")
            return

        root_dir.mkdir(parents=True, exist_ok=True)        
        train_stats = write_split_rotated(train_loader, transform, root_dir, "train", metadata, logger)
        val_stats = write_split_rotated(val_loader, transform, root_dir, "val", metadata, logger)

    else:
        root_dir = Path("Data", "processed", f"{cfg['data']['name']}_{cfg['transform']['image_size']}", f"{transform_name}_{transform_scale}")
        if root_dir.exists():
            logger.info(f"Dataset at {root_dir} already exist skipping!")
            return

        root_dir.mkdir(parents=True, exist_ok=True)
        train_stats = write_split(train_loader, transform, root_dir, "train", metadata, logger)
        val_stats = write_split(val_loader, transform, root_dir, "val", metadata, logger)
    
    logger.info(f"Train Samples: {train_stats['num_samples']} written to {train_stats['path']} in {train_stats['elapsed_time']:.1f}s")
    logger.info(f"Val Samples: {val_stats['num_samples']} written to {val_stats['path']} in {val_stats['elapsed_time']:.1f}s")




if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Name of YAML config")
    args = parser.parse_args()

    # Load Config and run Transformation
    config_path = f"Configs/1_Transform/{args.config}.yaml"
    cfg = load_config(config_path)
    main(cfg)
