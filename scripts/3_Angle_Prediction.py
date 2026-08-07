import os
import sys
import time
import torch
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import build_ang_dataset
from src.models.anglenet import build_AngleNet, AngleLoss
from src.modelling import train_ang, evaluate_ang, test_ang
from src.visualization import plot_ang_examples, plot_ang_results
from src.utils import load_config, make_run_dir, build_logger, save_resolved_config, get_device, seed_everything,\
 count_parameters, append_jsonl, save_json, save_checkpoint, load_checkpoint



def main(cfg: dict):
    # 1. Setup ===============================================================================
    
    # Build Logging
    cfg["run"]["name"] = f"{cfg['run']['enc_name']}_{cfg['run']['enc_scale']}"
    run_dir = make_run_dir(base_dir="Runs/AnglePrediction", run_name=cfg["run"]["name"])
    logger = build_logger(run_dir)

    # Setup Torch & get device
    seed_everything(seed=cfg["run"]["seed"])
    device, device_str = get_device(cfg["train"]["device"])
    cfg["train"]["resolved_device"] = device_str

    # Setup Transform info
    data_path = Path(f"Data/processed/Animals_{cfg['data']['image_size']}_Rotated/{cfg['run']['enc_name']}_{cfg['run']['enc_scale']}")
    cfg["data"]["path"] = str(data_path)

    # Save Resolved config File
    save_resolved_config(run_dir / "resolved_config.yaml", cfg)


    # 2. Create Datasets =====================================================================
    logger.info("Building Datasets ...")
    
    image_size = [cfg["data"]["image_size"], cfg["data"]["image_size"]]
    train_set = build_ang_dataset(data_path, split="train", image_size=image_size)
    val_set = build_ang_dataset(data_path, split="val", image_size=image_size)
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=cfg["train"]["batch_size"], shuffle=False, num_workers=cfg["data"]["num_workers"], pin_memory=True)
    val_loader = torch.utils.data.DataLoader(val_set, batch_size=cfg["train"]["batch_size"], shuffle=False, num_workers=cfg["data"]["num_workers"], pin_memory=True)
    
    logger.info(f"Train set with {len(train_set)} samples")
    logger.info(f"Validation set with {len(val_set)} samples")
    save_path = Path(run_dir) / "Plots"
    plot_ang_examples(4, val_set, save_path, logger)


    # 3. Build Model =========================================================================
    logger.info("Building Model ...")

    model = build_AngleNet(image_size=cfg["data"]["image_size"])
    model = model.to(device)
    num_parameters = count_parameters(model)
    logger.info(f"{cfg['model']['name']} with {num_parameters} Trainable Parameters")

    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["optim"]["lr"], weight_decay=cfg["optim"]["weight_decay"])

    loss_fn = AngleLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["optim"]["lr"], weight_decay=cfg["optim"]["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)


    # 4. Training ============================================================================
    logger.info("Start training ...")
    metrics_jsonl_path = run_dir / "metrics.jsonl"

    total_train_start = time.perf_counter()
    best_val_loss = float("inf")
    best_epoch = -1
    patience = cfg["optim"]["patience"]
    counter = 0

    for epoch in range(cfg["train"]["num_epochs"]):
        epoch_start = time.perf_counter()

        train_metrics = train_ang(model, train_loader, optimizer, loss_fn, device, epoch, logger, cfg)           
        val_metrics = evaluate_ang(model, val_loader, loss_fn, device, epoch, logger)
        scheduler.step(val_metrics["loss"])
        
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch
            counter = 0

            chk_path = Path(run_dir, "Checkpoints", f"{cfg['run']['name']}_best.pt")
            save_checkpoint(chk_path, model, optimizer, scheduler, epoch)
        else:
            counter += 1

        if counter > patience:
            logger.info(f"Early Stopping at epoch {epoch}!")
            break

        epoch_duration = time.perf_counter() - epoch_start

        metrics_row = {
            "epoch": epoch+1,
            "train_loss": round(float(train_metrics["loss"]), 6),
            "val_loss" : round(float(val_metrics["loss"]), 6),
            
            "best_loss": round(float(best_val_loss), 4),
            "best_epoch": best_epoch+1,
            "lr": round(float(optimizer.param_groups[0]["lr"]), 10),
            
            "train_time": round(float(train_metrics["time"]), 3),
            "val_time": round(float(val_metrics["time"]), 3),
            "epoch_time": round(float(epoch_duration), 3),
        }
        append_jsonl(metrics_jsonl_path, metrics_row)

    total_train_time = time.perf_counter() - total_train_start
    logger.info(f"Training finished in {total_train_time:.2f}s")

    logger.info("Evaluating ...")
    load_checkpoint(chk_path, model, optimizer, device)
    ang_test_results = test_ang(model, val_loader, device)

    summary = {
        "best_epoch": best_epoch+1,
        "best_loss": best_val_loss,
        "total_train_time": total_train_time,
        "test_results": ang_test_results
    }
    save_json(run_dir / "summary.json", summary)
    plot_ang_results(4, val_set, model, device, save_path, logger)



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Name of YAML config")
    args = parser.parse_args()

    # Load Config and run Angle Prediction
    config_path = f"Configs/3_AnglePrediction/{args.config}.yaml"
    cfg = load_config(config_path)
    main(cfg)
