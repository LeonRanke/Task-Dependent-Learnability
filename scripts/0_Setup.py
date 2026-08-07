import torch
import kagglehub
from pathlib import Path



def test_cuda() -> None:
    """
    Tests if the environments pytorch version supports cuda for GPU support
    """

    print(f"Using torch Version:      {torch.__version__}")
    print(f"Supports training on GPU: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"Example Tensor:       {torch.randn(3, device='cuda')}\n")


def create_folders() -> None:
    """
    Creates all necessary folders for running experiments
    """

    folders = ["Data", "Data/plain", "Data/processed", "Keys", "Runs"]
    for folder in folders:
        folder_path = Path(folder)
        if not folder_path.exists():
            print(f"Creating: {folder}")
            folder_path.mkdir(parents=True, exist_ok=True)


def download_animals_dataset():
    # Download latest version
    path = kagglehub.dataset_download("utkarshsaxenadn/animal-image-classification-dataset", output_dir='./Data/plain/Animals_15')
    print("Path to dataset files:", path)



if __name__ == "__main__":
    test_cuda()
    create_folders()
    download_animals_dataset()