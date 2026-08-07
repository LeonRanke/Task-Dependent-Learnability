import math
import torch

from pathlib import Path
from typing import Literal
from torchvision.transforms import transforms

from .transformations_utils import *



# Base Class =================================================================================
class Encryptor():
    """
    Base transformation class, the identity transformation
    
    Args:
        name (str): Name of the transformation
        image_size (list[int]): Image size as [H, W]
        block_size (list[int]): Size of blocks (for block based transformations) as [Block_Height, Block_Width]
    """

    def __init__(self, name: str, image_size: list[int], block_size: list[int]) -> None:
        if image_size[0] % block_size[0] !=0 or image_size[1] % block_size[1] != 0:
            raise ValueError(f"Images of {image_size} must be divisible by the block size {block_size}!")
        
        self.name = name
        self.image_size = image_size
        self.block_size = block_size

    def gen_keys(self) -> None:
        """
        Generates the transformations keys
        """
        self.keys = None

    def save_keys(self, path: str | Path):
        """
        Saves the transformations key(s) to a file

        Args:
            path (str | Path): Where to save the key(s) to 
        """

        save_path = Path(path, f"{self.name}.pt")
        torch.save(self.keys, save_path)

    def read_keys(self, path: str | Path):
        """
        Reads the transformations key(s) from a file

        Args:
            path (str | Path): Where to read the key(s) from
        """

        save_path = Path(path, f"{self.name}.pt")
        keys = torch.load(save_path, weights_only=False)
        self.keys = keys

    def encrypt(self, images: torch.Tensor) -> torch.Tensor:
        """
        Transforms images

        Args:
            images (torch.Tensor): Images as [B, C, H, W]
        Returns:
            images (torch.Tensor): Transformed images as [B, C, H, W]
        """

        return images

    def decrypt(self, images: torch.Tensor) -> torch.Tensor:
        """
        Reverses the transformation

        Args:
            images (torch.Tensor): Transformed images as [B, C, H, W]
        Returns:
            images (torch.Tensor): Images as [B, C, H, W]
        """

        return images


class Plain(Encryptor):
    """
    Identity Transform (i.e. Plain Images)
    """

    def __init__(self, image_size: list[int], block_size: list[int])-> None:
        super().__init__(f"Plain", image_size, block_size)
        
        self.resize = transforms.Resize(self.image_size)
        
    def encrypt(self, images: torch.Tensor) -> torch.Tensor:
        images = self.resize(images)
        return images



# Learnable Image Encryption Components ======================================================
class BlockShuffle(Encryptor):
    """
    Block Shuffling: Shuffle BxB image blocks
    """

    def __init__(self, image_size: list, block_size: list)-> None:
        super().__init__(f"Block_Shuffle_{block_size[1]}", image_size, block_size)

    def gen_keys(self) -> None:
        num_blocks_h = self.image_size[0] // self.block_size[0]
        num_blocks_w = self.image_size[1] // self.block_size[1]
        num_blocks = num_blocks_w * num_blocks_h

        key = torch.randperm(num_blocks)
        self.keys = [key]

    def encrypt(self, images: torch.Tensor) -> torch.Tensor:
        images = block_image(images, self.block_size)
        images = shuffle_blocks(images, self.keys[0])
        images = unblock_image(images, self.image_size)
        return images
    
    def decrypt(self, images: torch.Tensor) -> torch.Tensor:
        images = block_image(images, self.block_size)
        images = shuffle_blocks(images, torch.argsort(self.keys[0]))
        images = unblock_image(images, self.image_size)
        return images


class PixelShuffle(Encryptor):
    """
    Pixel Shuffling: Shuffle pixels within BxB blocks 
    """

    def __init__(self, image_size: list, block_size: list)-> None:
        super().__init__(f"Pixel_Shuffle_{block_size[1]}", image_size, block_size)
        
    def gen_keys(self) -> None:
        num_blocks_h = self.image_size[0] // self.block_size[0]
        num_blocks_w = self.image_size[1] // self.block_size[1]
        num_blocks = num_blocks_w * num_blocks_h
        pixels_per_block = 3 * self.block_size[0] * self.block_size[1]

        key = torch.randperm(pixels_per_block, dtype=torch.long)
        key = key.unsqueeze(0).repeat(num_blocks, 1)
        self.keys = [key]
        
    def encrypt(self, images: torch.Tensor) -> torch.Tensor:
        images = block_image(images, self.block_size)
        images = shuffle_pixels(images, self.keys[0])
        images = unblock_image(images, self.image_size)
        return images
    
    def decrypt(self, images: torch.Tensor) -> torch.Tensor:
        images = block_image(images, self.block_size)
        images = shuffle_pixels(images, torch.argsort(self.keys[0], dim=1))
        images = unblock_image(images, self.image_size)
        return images


class PixelShuffleNibbles(Encryptor):
    """
    Pixel Shuffling Nibbles: Shuffle pixel nibbles within BxB blocks 
    """

    def __init__(self, image_size: list, block_size: list)-> None:
        super().__init__(f"Pixel_Shuffle_Nibbles_{block_size[1]}", image_size, block_size)
        
    def gen_keys(self) -> None:
        num_blocks_h = self.image_size[0] // self.block_size[0]
        num_blocks_w = self.image_size[1] // self.block_size[1]
        num_blocks = num_blocks_w * num_blocks_h
        pixels_per_block = 3 * self.block_size[0] * self.block_size[1]

        key = torch.randperm(pixels_per_block*2, dtype=torch.long)
        key = key.unsqueeze(0).repeat(num_blocks, 1)
        self.keys = [key]
        
    def encrypt(self, images: torch.Tensor) -> torch.Tensor:
        images = to_uint8(images)
        images = block_image(images, self.block_size)
        images = shuffle_pixel_nibbles(images, self.keys[0])
        images = unblock_image(images, self.image_size)
        images = to_float(images)
        return images
    
    def decrypt(self,images: torch.Tensor) -> torch.Tensor:
        images = to_uint8(images)
        images = block_image(images, self.block_size)
        images = shuffle_pixel_nibbles(images, torch.argsort(self.keys[0], dim=1))
        images = unblock_image(images, self.image_size)
        images = to_float(images)
        return images


class BlockRotate(Encryptor):
    """ 
    Block Rotate: Rotate BxB blocks
    """

    def __init__(self, image_size: list, block_size: list)-> None:
        super().__init__(f"Block_Rotate_{block_size[1]}", image_size, block_size)
        
    def gen_keys(self) -> None:
        num_blocks_h = self.image_size[0] // self.block_size[0]
        num_blocks_w = self.image_size[1] // self.block_size[1]
        num_blocks = num_blocks_w * num_blocks_h
        
        key = torch.randint(low=1, high=5, size=(num_blocks, ))
        self.keys = [key]
        
    def encrypt(self, images: torch.Tensor) -> torch.Tensor:
        images = block_image(images, self.block_size)
        images = rotate_blocks(images, self.keys[0])
        images = unblock_image(images, self.image_size)
        return images
    
    def decrypt(self, images: torch.Tensor) -> torch.Tensor:
        images = block_image(images, self.block_size)
        images = rotate_blocks(images, ((1 - self.keys[0]) % 4) + 1)
        images = unblock_image(images, self.image_size)
        return images


class BlockFlip(Encryptor):
    """
    Block Flipping: Flip BxB blocks
    """

    def __init__(self, image_size: list, block_size: list)-> None:
            super().__init__(f"Block_Flip_{block_size[1]}", image_size, block_size)

    def gen_keys(self) -> None:
        num_blocks_h = self.image_size[0] // self.block_size[0]
        num_blocks_w = self.image_size[1] // self.block_size[1]
        num_blocks = num_blocks_w * num_blocks_h
            
        key = torch.randint(low=0, high=3, size=(num_blocks, ))
        self.keys = [key]

    def encrypt(self, images: torch.Tensor) -> torch.Tensor:
        images = block_image(images, self.block_size)
        images = flip_blocks(images, self.keys[0])
        images = unblock_image(images, self.image_size)
        return images 

    def decrypt(self, images: torch.Tensor) -> torch.Tensor:
        images = block_image(images, self.block_size)
        images = flip_blocks(images, self.keys[0])
        images = unblock_image(images, self.image_size)
        return images   


class BlockRotateFlip(Encryptor):
    """
    Block RotFlip: Rotate and Flip BxB blocks
    """

    def __init__(self, image_size: list, block_size: list)-> None:
        super().__init__(f"Block_RotateFlip_{block_size[1]}", image_size, block_size)
        
    def gen_keys(self) -> None:
        num_blocks_h = self.image_size[0] // self.block_size[0]
        num_blocks_w = self.image_size[1] // self.block_size[1]
        num_blocks = num_blocks_w * num_blocks_h
        
        key_1 = torch.randint(low=1, high=5, size=(num_blocks, )) # Block Rotate
        key_2 = torch.randint(low=0, high=3, size=(num_blocks, )) # Block Flip
        self.keys = [key_1, key_2]
        
    def encrypt(self, images: torch.Tensor) -> torch.Tensor:
        images = block_image(images, self.block_size)
        images = rotate_blocks(images, self.keys[0])
        images = flip_blocks(images, self.keys[1])
        images = unblock_image(images, self.image_size)
        return images
    
    def decrypt(self, images: torch.Tensor) -> torch.Tensor:
        images = block_image(images, self.block_size)
        images = flip_blocks(images, self.keys[1])
        images = rotate_blocks(images, ((1 - self.keys[0]) % 4) + 1)
        images = unblock_image(images, self.image_size)
        return images


class NPTransform(Encryptor):
    """
    NP-Transformation: Invert selected pixels in BXB blocks
    """

    def __init__(self, image_size: list, block_size: list)-> None:
        super().__init__(f"NP_Transform_{block_size[1]}", image_size, block_size)
        
    def gen_keys(self) -> None:
        bh, bw = self.block_size
        
        key = torch.empty([1, 1, 3, bh, bw]).uniform_(0, 1)
        key = torch.bernoulli(key).type(torch.uint8)
        self.keys = [key]
        
    def encrypt(self, images: torch.Tensor) -> torch.Tensor:
        images = to_uint8(images)
        images = block_image(images, self.block_size)
        images = np_transform(images, self.keys[0])
        images = unblock_image(images, self.image_size)
        images = to_float(images)
        return images

    def decrypt(self, images: torch.Tensor) -> torch.Tensor:
        return self.encrypt(images)


class NPTransformNibbles(Encryptor):
    """
    NP-Transformation Nibbles: Invert selected pixel nibbles in BXB blocks
    """

    def __init__(self, image_size: list, block_size: list)-> None:
        super().__init__(f"NP_Transform_Nibbles_{block_size[1]}", image_size, block_size)
        
    def gen_keys(self) -> None:
        bh, bw = self.block_size
        pixels_per_block = 3 * bh  *bw
        
        key = torch.randperm(pixels_per_block * 2, dtype=torch.long)
        key = (key > (pixels_per_block))                             
        self.keys = [key]
        
    def encrypt(self, images: torch.Tensor) -> torch.Tensor:
        images = to_uint8(images)
        images = block_image(images, self.block_size)
        images = np_transform_nibbles(images, self.keys[0])
        images = unblock_image(images, self.image_size)
        images = to_float(images)
        return images

    def decrypt(self, images: torch.Tensor) -> torch.Tensor:
        return self.encrypt(images)


class ColourShuffle(Encryptor):
    """ 
    Colour Shuffle: Shuffle channels of BxB blocks
    """

    def __init__(self, image_size: list, block_size: list)-> None:
        super().__init__(f"Colour_Shuffle_{block_size[1]}", image_size, block_size)
        
    def gen_keys(self) -> None:
        num_blocks_h = self.image_size[0] // self.block_size[0]
        num_blocks_w = self.image_size[1] // self.block_size[1]
        num_blocks = num_blocks_w * num_blocks_h
        
        key = torch.randint(low=0, high=6, size=(num_blocks, ))
        self.keys = [key]
        
        # Inverse mapping to undo colour shuffling
        self.inv_map = torch.tensor([0, 1, 2, 4, 3, 5], device=key.device, dtype=torch.long)

    def encrypt(self, images: torch.Tensor) -> torch.Tensor:
        images = block_image(images, self.block_size)
        images = colour_shuffle(images, self.keys[0])
        images = unblock_image(images, self.image_size)
        return images
    
    def decrypt(self, images: torch.Tensor) -> torch.Tensor:
        images = block_image(images, self.block_size)
        images = colour_shuffle(images, self.inv_map[self.keys[0]])
        images = unblock_image(images, self.image_size)
        return images



# Learnable Image Encryption Schemes =========================================================
class Tanakas(Encryptor):
    """
    Tanakas Scheme: https://www.semanticscholar.org/paper/Learnable-Image-Encryption-Tanaka/c9cfea6ed15d8e84f36a9cb3d659f3154916dd52
    Adapted From:   https://github.com/MADONOKOUKI/Block-wise-Scrambled-Image-Recognition/tree/master

    Pixel Shuffling -> NP-Transformation
    """

    def __init__(self, image_size: list, block_size: list) -> None:
        super().__init__(f"Tanakas_{block_size[1]}", image_size, block_size)
        
    def gen_keys(self) -> None:
        num_blocks_h = self.image_size[0] // self.block_size[0]
        num_blocks_w = self.image_size[1] // self.block_size[1]
        num_blocks = num_blocks_w * num_blocks_h
        pixels_per_block = 3 * self.block_size[0] * self.block_size[1]

        # Pixel Shuffle Key
        key_1 = torch.randperm(pixels_per_block, dtype=torch.long) 
        key_1 = key_1.unsqueeze(0).repeat(num_blocks, 1)

        # BP-Transform Key
        key_2 = torch.empty([1, 1, 3, self.block_size[0],  self.block_size[1]]).uniform_(0, 1)
        key_2 = torch.bernoulli(key_2).type(torch.uint8)

        self.keys = [key_1, key_2]
        
    def encrypt(self, images: torch.Tensor) -> torch.Tensor:
        images = to_uint8(images)
        images = block_image(images, self.block_size)
        images = shuffle_pixels(images, self.keys[0])
        images = np_transform(images, self.keys[1])
        images = unblock_image(images, self.image_size)
        images = to_float(images)
        return images
    
    def decrypt(self, images: torch.Tensor) -> torch.Tensor:
        images = to_uint8(images)
        images = block_image(images, self.block_size)
        images = np_transform(images, self.keys[1])
        images = shuffle_pixels(images, torch.argsort(self.keys[0], dim=1))
        images = unblock_image(images, self.image_size)
        images = to_float(images)
        return images


class TanakasNibbles(Encryptor):
    """
    Tanakas Scheme (Nibbles): https://www.semanticscholar.org/paper/Learnable-Image-Encryption-Tanaka/c9cfea6ed15d8e84f36a9cb3d659f3154916dd52
    Adapted From:             https://github.com/MADONOKOUKI/Block-wise-Scrambled-Image-Recognition/tree/master

    NP-Transformation -> Pixel Shuffling -> NP-Transformation
    """

    def __init__(self, image_size: list, block_size: list) -> None:
        super().__init__(f"Tanakas_Nibbles_{block_size[1]}", image_size, block_size)
        
    def gen_keys(self) -> None:
        num_blocks_h = self.image_size[0] // self.block_size[0]
        num_blocks_w = self.image_size[1] // self.block_size[1]
        num_blocks = num_blocks_w * num_blocks_h
        pixels_per_block = 3 * self.block_size[0] * self.block_size[1]
        
        key_1 = torch.randperm(pixels_per_block * 2, dtype=torch.long) # Permutation key
        key_2 = (key_1 > (pixels_per_block))                           # NP key (~50% of the values will be 1 others 0)
        self.keys = [key_1.unsqueeze(0).repeat(num_blocks, 1), key_2]
        
    def encrypt(self, images: torch.Tensor) -> torch.Tensor:
        images = to_uint8(images)
        images = block_image(images, self.block_size)
        images = np_transform_nibbles(images, self.keys[1])
        images = shuffle_pixel_nibbles(images, self.keys[0])
        images = np_transform_nibbles(images, self.keys[1])
        images = unblock_image(images, self.image_size)
        images = to_float(images)
        return images
    
    def decrypt(self, images: torch.Tensor) -> torch.Tensor:
        images = to_uint8(images)
        images = block_image(images, self.block_size)
        images = np_transform_nibbles(images, self.keys[1])
        images = shuffle_pixel_nibbles(images, torch.argsort(self.keys[0], dim=1))
        images = np_transform_nibbles(images, self.keys[1])
        images = unblock_image(images, self.image_size)
        images = to_float(images)
        return images


class ExtendedTanakas(Encryptor):
    """
    Extended Tanakas: https://arxiv.org/abs/2001.07761
    Adapted From:     https://github.com/MADONOKOUKI/Block-wise-Scrambled-Image-Recognition/tree/master

    Block Shuffling -> Pixel Shuffling -> NP-Transformation
    """

    def __init__(self, image_size: list, block_size: list) -> None:
        super().__init__(f"Extended_Tanakas_{block_size[1]}", image_size, block_size)
        
    def gen_keys(self) -> None:
        num_blocks_h = self.image_size[0] // self.block_size[0]
        num_blocks_w = self.image_size[1] // self.block_size[1]
        num_blocks = num_blocks_w * num_blocks_h
        pixels_per_block = 3 * self.block_size[0] * self.block_size[1]

        key_1 = torch.randperm(num_blocks)
        
        key_2 = torch.randperm(pixels_per_block, dtype=torch.long)
        key_2 = key_2.unsqueeze(0).repeat(num_blocks, 1)
        
        key_3 = torch.empty([1, 1, 3, self.block_size[0],  self.block_size[1]]).uniform_(0, 1)
        key_3 = torch.bernoulli(key_3).type(torch.uint8)
        self.keys = [key_1, key_2, key_3]
        
    def encrypt(self, images: torch.Tensor) -> torch.Tensor:
        images = to_uint8(images)
        images = block_image(images, self.block_size)
        images = shuffle_blocks(images, self.keys[0])
        images = shuffle_pixels(images, self.keys[1])
        images = np_transform(images, self.keys[2])
        images = unblock_image(images, self.image_size)
        images = to_float(images)
        return images
    
    def decrypt(self, images: torch.Tensor) -> torch.Tensor:
        images = to_uint8(images)
        images = block_image(images, self.block_size)
        images = np_transform(images, self.keys[2])
        images = shuffle_pixels(images, torch.argsort(self.keys[1], dim=1))
        images = shuffle_blocks(images, torch.argsort(self.keys[0]))
        images = unblock_image(images, self.image_size)
        images = to_float(images)
        return images


class ExtendedTanakasNibbles(Encryptor):
    """
    Extended Tanakas (Nibbles): https://arxiv.org/abs/2001.07761
    Adapted From:               https://github.com/MADONOKOUKI/Block-wise-Scrambled-Image-Recognition/tree/master
    
    NP-Transformation -> Pixel Shuffling -> NP-Transformation -> Block Shuffling
    """

    def __init__(self, image_size: list, block_size: list) -> None:
        super().__init__(f"Extended_Tanakas_Nibbles_{block_size[1]}", image_size, block_size)
        
    def gen_keys(self) -> None:
        num_blocks_h = self.image_size[0] // self.block_size[0]
        num_blocks_w = self.image_size[1] // self.block_size[1]
        num_blocks = num_blocks_w * num_blocks_h
        pixels_per_block = 3 * self.block_size[0] * self.block_size[1]
        
        key_1 = torch.randperm(pixels_per_block * 2, dtype=torch.long) # Permutation key
        key_2 = (key_1 > (pixels_per_block))                           # NP key (~50% of the values will be 1 others 0)
        key_3 = torch.randperm(num_blocks)  
        self.keys = [key_1.unsqueeze(0).repeat(num_blocks, 1), key_2, key_3]
        
    def encrypt(self, images: torch.Tensor) -> torch.Tensor:
        images = to_uint8(images)
        images = block_image(images, self.block_size)
        images = np_transform_nibbles(images, self.keys[1])
        images = shuffle_pixel_nibbles(images, self.keys[0])
        images = np_transform_nibbles(images, self.keys[1])
        images = shuffle_blocks(images, self.keys[2])
        images = unblock_image(images, self.image_size)
        images = to_float(images)
        return images
    
    def decrypt(self, images: torch.Tensor) -> torch.Tensor:
        images = to_uint8(images)
        images = block_image(images, self.block_size)
        images = shuffle_blocks(images, torch.argsort(self.keys[2]))
        images = np_transform_nibbles(images, self.keys[1])
        images = shuffle_pixel_nibbles(images, torch.argsort(self.keys[0], dim=1))
        images = np_transform_nibbles(images, self.keys[1])
        images = unblock_image(images, self.image_size)
        images = to_float(images)
        return images


class EtC(Encryptor):
    """
    Encryption-then-Compression (EtC) Scheme: https://ieeexplore.ieee.org/document/7170059
    
    Block Rotation -> NP-Transformation (Block Level) -> Block Flipping -> Colour Shuffling -> Block Shuffle
    """

    def __init__(self, image_size: list, block_size: list) -> None:
        super().__init__(f"EtC_{block_size[1]}", image_size, block_size)
    
    def gen_keys(self) -> None:
        num_blocks_h = self.image_size[0] // self.block_size[0]
        num_blocks_w = self.image_size[1] // self.block_size[1]
        num_blocks = num_blocks_w * num_blocks_h
        bh, bw = self.block_size

        key_1 = torch.randint(low=1, high=5, size=(num_blocks, )) # Block Rotate
        key_2 = torch.randint(low=0, high=2, size=(num_blocks, )) # NP Transform
        key_3 = torch.randint(low=0, high=3, size=(num_blocks, )) # Block Flip
        key_4 = torch.randint(low=0, high=6, size=(num_blocks, )) # Colour Shuffle
        key_5 = torch.randperm(num_blocks)                        # Block Shuffle 
        
        key_2 = key_2.view(num_blocks, 1, 1, 1).expand(num_blocks, 3, bh, bw).type(torch.uint8)   
        self.keys = [key_1, key_2, key_3, key_4, key_5]
        
        # Inverse mapping to undo colour shuffling
        self.inv_map = torch.tensor([0, 1, 2, 4, 3, 5], device=key_5.device, dtype=torch.long)
        
    def encrypt(self, images: torch.Tensor):
        images = to_uint8(images)
        images = block_image(images, self.block_size)
        images = rotate_blocks(images, self.keys[0])
        images = np_transform(images, self.keys[1])
        images = flip_blocks(images, self.keys[2])
        images = colour_shuffle(images, self.keys[3])
        images = shuffle_blocks(images, self.keys[4])
        images = unblock_image(images, self.image_size)
        images = to_float(images)
        return images
        
    def decrypt(self, images: torch.Tensor):
        images = to_uint8(images)
        images = block_image(images, self.block_size)
        images = shuffle_blocks(images, torch.argsort(self.keys[4]))
        images = colour_shuffle(images, self.inv_map[self.keys[3]])
        images = flip_blocks(images, self.keys[2])
        images = np_transform(images, self.keys[1])
        images = rotate_blocks(images, ((1 - self.keys[0]) % 4) + 1)
        images = unblock_image(images, self.image_size)
        images = to_float(images)
        return images


class EtC2(Encryptor):
    """
    Encryption-then-Compression (EtC) Scheme: https://ieeexplore.ieee.org/document/7170059
        
    Block Shuffle -> Block Rotation ->  Block Flipping ->  NP-Transformation (Block Level) -> Colour Shuffling
    """

    def __init__(self, image_size: list, block_size: list) -> None:
        super().__init__(f"EtC2_{block_size[1]}", image_size, block_size)
    
    def gen_keys(self) -> None:
        num_blocks_h = self.image_size[0] // self.block_size[0]
        num_blocks_w = self.image_size[1] // self.block_size[1]
        num_blocks = num_blocks_w * num_blocks_h
        bh, bw = self.block_size

        key_1 = torch.randperm(num_blocks)                        # Block Shuffle
        key_2 = torch.randint(low=1, high=5, size=(num_blocks, )) # Block Rotate
        key_3 = torch.randint(low=0, high=3, size=(num_blocks, )) # Block Flip
        key_4 = torch.empty([1, 1, 1, bh, bw]).repeat(1, 1, 3, 1, 1).uniform_(0, 1)
        key_4 = torch.bernoulli(key_4).type(torch.uint8)          # NP-Transform
        key_5 = torch.randint(low=0, high=6, size=(num_blocks, )) # Colour Shuffle
        self.keys = [key_1, key_2, key_3, key_4, key_5]
        
        # Inverse mapping to undo colour shuffling
        self.inv_map = torch.tensor([0, 1, 2, 4, 3, 5], device=key_5.device, dtype=torch.long)
        
    def encrypt(self, images: torch.Tensor):
        images = to_uint8(images)
        images = block_image(images, self.block_size)
        images = shuffle_blocks(images, self.keys[0])
        images = rotate_blocks(images, self.keys[1])
        images = flip_blocks(images, self.keys[2])
        images = np_transform(images, self.keys[3])
        images = colour_shuffle(images, self.keys[4])
        images = unblock_image(images, self.image_size)
        images = to_float(images)
        return images
        
    def decrypt(self, images: torch.Tensor):
        images = to_uint8(images)
        images = block_image(images, self.block_size)
        images = colour_shuffle(images, self.inv_map[self.keys[4]])
        images = np_transform(images, self.keys[3])
        images = flip_blocks(images, self.keys[2])
        images = rotate_blocks(images, ((1 - self.keys[1]) % 4) + 1)
        images = shuffle_blocks(images, torch.argsort(self.keys[0]))
        images = unblock_image(images, self.image_size)
        images = to_float(images)
        return images



# Locally Orderless Images ===================================================================
class LOI(Encryptor):
    """
    Locally Orderless Images (LOI): https://www.semanticscholar.org/paper/The-Structure-of-Locally-Orderless-Images-Koenderink-Doorn/ad6190216bd1b1f589f131c7b96bde8b702547d4
    """

    def __init__(self, image_size: list, block_size: list, num_bins: int=256) -> None:
        super().__init__(f"LOI_{block_size[1]}", image_size, block_size)        
        self.num_bins = num_bins
        
    def encrypt(self, images: torch.Tensor) -> torch.Tensor:
        images = normalize_image(images)
        
        # 1x1 local histograms are equivalent to identity (one sample/pixel)
        if self.block_size[0] == 1 and self.block_size[1] == 1:
            return images
        
        all_hists = gen_orderless(images, self.block_size, self.num_bins)
        loi_images = render_orderless(all_hists, self.block_size, self.image_size)
        return loi_images

    def decrypt(self, images):
        print(f"[Warning] {self.name} dose not support decryption!")
        return images



# Gaussian Blurring ==========================================================================
class GaussianBlur(Encryptor):
    """
    Gaussian Blurring
    """

    def __init__(self, image_size: list, sigma: float) -> None:
        super().__init__(f"GaussianBlur_{sigma}", image_size, [1, 1])        
        
        kernel_size = int(2 * math.floor(3 * sigma) + 1)
        kernel_size = kernel_size + 1 if kernel_size % 2 == 0 else kernel_size
        self.blur = transforms.GaussianBlur(kernel_size, sigma)
        
    def encrypt(self, images: torch.Tensor) -> torch.Tensor:
        return self.blur(images)

    def decrypt(self, images):
        print(f"[Warning] {self.name} dose not support decryption!")
        return images


class GaussianBlurNoised(Encryptor):
    """
    Gaussian Blurring with added Noise
    """

    def __init__(self, image_size: list, sigma: float) -> None:
        super().__init__(f"GaussianBlur_Noised_{sigma}", image_size, [1, 1])        
        
        kernel_size = int(2 * math.floor(3 * sigma) + 1)
        kernel_size = kernel_size + 1 if kernel_size % 2 == 0 else kernel_size
        self.blur = transforms.GaussianBlur(kernel_size, sigma)
        
        self.mu = 0.4
        
    def encrypt(self, images: torch.Tensor) -> torch.Tensor:
        images = self.blur(images)
        images = (1 - self.mu) * images + self.mu * torch.rand_like(images)
        return images





# Transformation Builder
def build_transformation(
        name: str, 
        image_size: list[int], 
        block_size: list[int], 
        key_path: str | Path, 
        mode: Literal["generate", "load"],
        sigma: float,
   ) -> Encryptor:

    """
    Builds the specified Transformation

    Args:
        name (str): Transformation name
        image_size (list[int]): Image size as [H, W] 
        block_size (list[int]): Block size (for block based Transformations) as [BH, BW]
        key_path (str | Path): Path to save the key to 
        mode (Literal["generate", "load"]): If "generate" a new key is generated and saved to `key_path`, if "load" a previously generated key is loaded from `key_path`
        sigma (float): Scale used for Gaussian Blurring (they use this instead of the Block Size)
    Returns:
        Transform (Encryptor): The specified Transformation Operator
    """
    
    transforms: dict[str, Encryptor] = {
        # Plain Baseline ---------------------------------------------------------------------
        "Plain": Plain(image_size, block_size),

        # Block-Based Transformations --------------------------------------------------------
        "Block_Shuffle": BlockShuffle(image_size, block_size),
        "Pixel_Shuffle": PixelShuffle(image_size, block_size),
        "Pixel_Shuffle_Nibbles": PixelShuffleNibbles(image_size, block_size),
        "Block_Rotate": BlockRotate(image_size, block_size),
        "Block_Flip": BlockFlip(image_size, block_size),
        "Block_RotateFlip": BlockRotateFlip(image_size, block_size),
        "NP_Transform": NPTransform(image_size, block_size),
        "NP_Transform_Nibbles": NPTransformNibbles(image_size, block_size),
        "Colour_Shuffle": ColourShuffle(image_size, block_size),

        # Learnable Image Encryption Schemes -------------------------------------------------
        "Tanakas": Tanakas(image_size, block_size),
        "Tanakas_Nibbles": TanakasNibbles(image_size, block_size),
        "Extended_Tanakas": ExtendedTanakas(image_size, block_size),
        "Extended_Tanakas_Nibbles": ExtendedTanakasNibbles(image_size, block_size),
        "EtC": EtC(image_size, block_size),
        "EtC2": EtC2(image_size, block_size),

        # Locally Orderless Images -----------------------------------------------------------
        "LOI": LOI(image_size, block_size),

        # Gaussian Blurring ------------------------------------------------------------------
        "GaussianBlur": GaussianBlur(image_size, sigma),
        "GaussianBlur_Noised": GaussianBlurNoised(image_size, sigma),
    }
    
    transform = transforms[name]
    key_path = Path(key_path)
    
    if mode == "generate":
        # Create a new random key and save it under 'key_path'
        key_path.mkdir(parents=True, exist_ok=True)
        transform.gen_keys()
        transform.save_keys(key_path)
    elif mode == "load":
        # Load key from 'key_path'
        transform.read_keys(key_path)
        
    return transform