import json
import torch

from PIL import Image
from pathlib import Path
from torch.utils.data import Dataset
from typing import Optional, Literal

from src.utils import to_rgb_tensor, IMAGE_EXTENSIONS
from src.transformations.transformations_utils import block_image, unblock_image




class AnimalsCLSDataset(Dataset):
    """
    Folder-based dataset for the Animal Species Classification Dataset:
    https://www.kaggle.com/datasets/utkarshsaxenadn/animal-image-classification-dataset?resource=download

    Args:
        root_dir (str | Path): Directory of the image dataset
        split (Literal["train", "val", "test"]): Dataset split
        image_size (Optional[list[int]]): size of images
    Returns:
        image_tensor (torch.Tensor): image as ``[C, H, W]``
        label (torch.Tensor): Image label as class idx
        metadata (dict[str, Any]): metadata
    """ 
    
    SPLIT_DIRS = {
        "train": "Training Data",
        "val": "Validation Data",
        "test": "Testing Data",
    }

    def __init__(self, root_dir: str | Path, split: Literal["train", "val", "test"], image_size: Optional[list[int]]=None) -> None:
        
        self.name = "Animals-15"
        self.root_dir = Path(root_dir)
        self.image_size = image_size

        self.split_name = split
        self.split_dir = self.root_dir / self.SPLIT_DIRS[split]
        print(self.split_dir)
        if not self.split_dir.exists():
            raise FileNotFoundError(f"Split directory does not exist: {self.split_dir}")

        self.class_names = sorted([p.name for p in self.split_dir.iterdir() if p.is_dir()])
        if not self.class_names:
            raise ValueError(f"No class directories found in {self.split_dir}")
        self.class_to_idx = {class_name: idx for idx, class_name in enumerate(self.class_names)}

        self.samples: list[tuple[Path, int, str]] = []
        for class_name in self.class_names:
            class_dir = self.split_dir / class_name
            for image_path in sorted(class_dir.rglob("*")):
                if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS:
                    self.samples.append((image_path, self.class_to_idx[class_name], class_name))

        if not self.samples:
            raise ValueError(f"No image files found in {self.split_dir}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        image_path, label, class_name = self.samples[index]
        
        image = Image.open(image_path)
        image_tensor = to_rgb_tensor(image, self.image_size)

        relative_path = image_path.relative_to(self.root_dir)
        sample_id = f"animals:{relative_path.as_posix()}"
        metadata = {
            "dataset_name": "Animals",
            "split": self.split_name,
            "index": index,
            "sample_id": sample_id,
            "class_name": class_name,
            "path": str(image_path),
            "relative_path": relative_path.as_posix(),
        }

        return image_tensor, label, metadata


class AnimalsANGDataset(Dataset):
    """
    Dataset for the angle-prediction task, reading a dataset directory
    written by `write_split_rotated` (i.e. produced by `1_Transform_Dataset.py` with `rotated: True`). 
    Images on disk are already rotated and transformed (T(R_alpha(x))) at their final resolution — no further processing needed.

    Args:
        root_dir (str | Path): Directory of the image dataset
        split (Literal["train", "val", "test"]): dataset split
    Returns:
        image_1 (torch.Tensor): Image rotated by alpha_1 (+ transformed), as [C, H, W]
        image_2 (torch.Tensor): Image rotated by alpha_2 (+ transformed), as [C, H, W]
        theta (torch.Tensor): Relative rotation angle as [cos(theta), sin(theta)]
        metadata (dict[str, Any]): Metadata
    """

    SPLIT_DIRS = {
        "train": "Training Data",
        "val": "Validation Data",
        "test": "Testing Data",
    }

    def __init__(self, root_dir: str | Path, split: Literal["train", "val", "test"]) -> None:
        self.root_dir = Path(root_dir)
        self.split = split
        self.split_dir = self.root_dir / self.SPLIT_DIRS[split]

        if not self.split_dir.exists():
            raise FileNotFoundError(f"Split directory does not exist: {self.split_dir}")

        label_path = self.split_dir / "labels" / "labels.json"
        if not label_path.exists():
            raise FileNotFoundError(f"No labels.json found for split {split} at {label_path}")

        with open(label_path, "r", encoding="utf-8") as file:
            payload = json.load(file)

        self.metadata = payload["metadata"]
        self.labels = payload["labels"]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        label = self.labels[index]

        image_1_path = self.split_dir / "images" / label["image_1"]
        image_2_path = self.split_dir / "images" / label["image_2"]

        image_1 = to_rgb_tensor(Image.open(image_1_path))
        image_2 = to_rgb_tensor(Image.open(image_2_path))

        theta = torch.tensor([label["theta_cos"], label["theta_sin"]], dtype=torch.float32)

        metadata = {
            "dataset_name": self.metadata.get("dataset", "Animals"),
            "split": self.split,
            "index": index,
            "sample_id": label["id"],
            "path_1": str(image_1_path),
            "path_2": str(image_2_path),
            "theta_deg": label["theta_deg"],
        }

        return image_1, image_2, theta, metadata
         

class AnimalsJPDataset(Dataset):
    """
    Dataset for Jigsaw Puzzle Solving

    Args:
        base_dataset (Dataset): Base image dataset to use
        puzzle_size (int): Number of puzzle pieces per dimension (crates `puzzle_size` x `puzzle_size` puzzles)
        split (Literal["train", "val", "test"]): Dataset split
    Returns:
        image (torch.Tensor): Original image
        image_puzzled (torch.Tensor): Image split into blocks which are permuted as [C, H, W] 
        permutation (torch.Tensor): Permutation matrix used to permute image blocks as [`puzzle_size`**2]
        metadata (dict[str, Any]): Image metadata
    """

    def __init__(self, base_dataset: AnimalsCLSDataset, puzzle_size: int, split: Literal["train", "val", "test"]) -> None:

        self.split = split
        self.base_dataset = base_dataset
        
        # Determine Piece Sizes
        self.puzzle_size = puzzle_size
        self.image_size = self.base_dataset.image_size
        self.piece_size = [int(self.image_size[0] / puzzle_size), int(self.image_size[1] / puzzle_size)]

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, index: int):
        sample = self.base_dataset[index]
        image = sample[0]
        metadata = sample[2]
        
        # Generate Random Permutation
        permutation = torch.randperm(self.puzzle_size ** 2)
        
        # Permute Image
        image_puzzled = block_image(image, self.piece_size)[0]
        image_puzzled = image_puzzled[permutation]
        image_puzzled = unblock_image(image_puzzled, self.image_size)[0]

        return image, image_puzzled, permutation, metadata



def build_cls_dataset(root_dir: str | Path, split: Literal["train", "val", "test"], image_size: Optional[list[int]]=None):
    return AnimalsCLSDataset(root_dir, split, image_size)


def build_ang_dataset(root_dir: str | Path,  split: Literal["train", "val", "test"], image_size: Optional[list[int]]=None):
    return AnimalsANGDataset(root_dir, split)


def build_jps_dataset(root_dir: str | Path, puzzle_size: int, split: Literal["train", "val", "test"], image_size: Optional[list[int]]=None):
    base_dataset = AnimalsCLSDataset(root_dir, split, image_size)
    return AnimalsJPDataset(base_dataset, puzzle_size, split)