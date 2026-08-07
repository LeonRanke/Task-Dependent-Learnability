import torch


# Dtype Conversions ==========================================================================
def to_uint8(x: torch.Tensor)-> torch.Tensor:
    """
    Float [0,1] -> uint8 [0,255]

    Args:
        x (torch.Tensor): Tensor of type float in range [0, 1]
    Return:
        y (torch.Tensor): Tensor of type uint8 in range [0, 255]
    """
    return torch.clamp((x * 255.0).round(), 0, 255).to(torch.uint8)


def to_float(x: torch.Tensor) -> torch.Tensor:
    """
    uint8 [0,255] -> float [0,1]

    Args:
        x (torch.Tensor): Tensor of type uint8 in range [0, 255]
    Return:
        y (torch.Tensor): Tensor of type float in range [0, 1]
    """

    return x.to(torch.float32) / 255.0


def bytes_to_nibbles(images_u8: torch.Tensor) -> torch.Tensor:
    """
    Convert a tensor of images from uint8 to the lower and upper 4 bits

    Args:
        images (torch.Tensor): [B, num, H, W, C] in uint8
    Returns:
        images_nibbles (torch.Tensor): [B, num, 2*d] where d=C*H*W first d are low nibbles, next d are high nibbles
    """

    b, num, h, w, c = images_u8.shape
    d = c * h * w
    images_flat = torch.reshape(images_u8, (b, num, d))

    low_nibbles  = images_flat & 0x0F # Bitwise and with '00001111' keeps only lower 4 Bits
    high_nibbles = images_flat >> 4   # Shift Bits right by 4 positions keeping only the higher 4 Bits
    
    images_nibbles = torch.cat([low_nibbles, high_nibbles], dim=2)
    return images_nibbles


def nibbles_to_bytes(images_nibbles: torch.Tensor, patch_size: list) -> torch.Tensor:
    """
    Convert a tensor the lower and upper 4 bits to images as uint8
    
    Args:
        images_nibbles (Tensor): [B, num, 2*d] where d=C*H*W first d are low nibbles, next d are high nibbles
        image_shape (list): Shape of a single image_patch as [H, W, C]
    Returns:
        images (Tensor): [B, num, H, W, C] in uint8
    """

    b, num, two_d = images_nibbles.shape
    h, w, c = patch_size
    d = two_d // 2
   
    low_nibbles  = images_nibbles[:, :, :d] # First d are low nibbles
    high_nibbles = images_nibbles[:, :, d:] # Next d are high nibbles
    
    images = (high_nibbles << 4) + low_nibbles  # Get bytes by moving high nibbles left by 4 and adding low nibbles
    images = torch.reshape(images, (b, num, h, w, c))
    return images



# Overall ====================================================================================
def block_image(images: torch.Tensor, block_size: list[int]) -> torch.Tensor:
    """
    Split a images into non-overlapping blocks.

    Args:
        images (torch.Tensor): Images of shape [B, C, H, W] or [C, H, W]
        block_size (list[int]): Number of blocks in height and width as [blocks_h, blocks_w]

    Returns:
       Blocked_image (torch.Tensor): Images split into blocks as [B, num_blocks, C, block_h, block_w]
    """
    
    if images.ndim == 3:
        images = images.unsqueeze(0)
    
    if images.ndim != 4:
        raise ValueError(f"Expected images with shape [B, C, H, W], got {tuple(images.shape)}")

    b, c, h, w = images.shape
    bh, bw = block_size

    if bh <= 0 or bw <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")

    if h % bh != 0 or w % bw != 0:
        raise ValueError(f"Image size {(h, w)} is not divisible by block size {(bh, bw)}. Pad or resize the image first.")

    num_blocks_h = h // bh
    num_blocks_w = w // bw
    num_blocks = num_blocks_h * num_blocks_w

    x = images.permute(0, 2, 3, 1)                                  # [B, C, H, W] -> [B, H, W, C]
    x = x.reshape(b, num_blocks_h, bh, num_blocks_w, bw, c)         # [B, H, W, C] -> [B, nH, bH, nW, bW, C]
    x = x.permute(0, 1, 3, 2, 4, 5)                                 # [B, nH, bH, nW, bW, C] -> [B, nH, nW, bH, bW, C]
    x = x.reshape(b, num_blocks, bh, bw, c)                         # [B, nH, nW, bH, bW, C] -> [B, N, bH, bW, C]
    x = x.permute(0, 1, 4, 2, 3).contiguous()                       # [B, N, bH, bW, C] -> [B, N, C, bH, bW]
    return x


def unblock_image(blocks: torch.Tensor, image_size: list[int]) -> torch.Tensor:
    """
    Reconstruct a blocked images.

    Args:
        blocks (torch.Tensor): Image blocks of shape [B, num_blocks, C, block_h, block_w] or [num_blocks, C, block_h, block_w]
        image_size: Original image height and width as  [H, W]

    Returns:
        images (torch.Tensor): Reconstructed Images of shape [B, C, H, W]
    """
    
    if blocks.ndim == 4:
        blocks = blocks.unsqueeze(0)
    
    if blocks.ndim != 5:
        raise ValueError(f"Expected blocks with shape [B, num_blocks, C, block_h, block_w], got {tuple(blocks.shape)}")

    b, num_blocks, c, bh, bw = blocks.shape
    h, w = image_size

    if bh <= 0 or bw <= 0:
        raise ValueError(f"Invalid block shape {(bh, bw)}")

    if h % bh != 0 or w % bw != 0:
        raise ValueError(f"Image size {(h, w)} is not divisible by block size {(bh, bw)}")

    num_blocks_h = h // bh
    num_blocks_w = w // bw
    expected_num_blocks = num_blocks_h * num_blocks_w
    
    if num_blocks != expected_num_blocks:
        raise ValueError(f"Got num_blocks={num_blocks}, but image_size={image_size} and block shape={(bh, bw)} imply {expected_num_blocks} blocks")

    x = blocks.permute(0, 1, 3, 4, 2)                               # [B, N, C, bH, bW] -> [B, N, bH, bW, C]
    x = x.reshape(b, num_blocks_h, num_blocks_w, bh, bw, c)         # [B, N, bH, bW, C] -> [B, nH, nW, bH, bW, C]
    x = x.permute(0, 1, 3, 2, 4, 5)                                 # [B, nH, nW, bH, bW, C] -> [B, nH, bH, nW, bW, C]
    x = x.reshape(b, h, w, c)                                       # [B, nH, bH, nW, bW, C] -> [B, H, W, C]
    x = x.permute(0, 3, 1, 2).contiguous()                          # [B, H, W, C] -> [B, C, H, W]
    return x



# Learnable Image Encryption Components =======================================================
def shuffle_blocks(images: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
    """
    Rearranges image blocks according to the provided key tensor which specifies the new order of the blocks
    
    Args:
        images (torch.Tensor): Blocked Images as [B, N, C, H, W]
        key (torch.Tensor): Permutation order as [N]
    Returns:
        images_res (torch.Tensor): Images with shuffled blocks as [B, N, C, H, W]
    """
    return images[:, key]


def shuffle_pixels(images: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
    """
    Rearranges pixels inside an image block according to the provided key tensor which specifies the new order of the pixels
    
    Args:
        images (torch.Tensor): Blocked Images as [B, N, C, H, W]
        key (torch.Tensor): Permutation order as [N, C*H*W]
    Returns:
        images_res (torch.Tensor): Images with shuffled pixels [B, N, C, H, W]
    """
    
    b, n, c, h, w = images.shape
    pixels_per_block = c * h * w
    
    key_expanded = key.unsqueeze(0).expand(b, -1, -1)  # [N, C*H*W] -> [B, N, C*H*W]
    images = images.reshape(b, n, pixels_per_block)    # [B, N, C, H, W] -> [B, N, C*H*W]
    
    images_res = torch.gather(images, dim=2, index=key_expanded)
    images_res = images_res.reshape(b, n, c, h, w)     # [B, N, C*H*W] -> [B, N, C, H, W]

    return images_res


def shuffle_pixel_nibbles(images: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
    """
    Rearranges pixel nibbles inside an image block according to the provided key tensor which specifies the new order of the pixels
    
    Args:
        images (torch.Tensor): Blocked Images as [B, N, C, H, W]
        key (torch.Tensor): Permutation order as [N, C*H*W]
    Returns:
        images_res (torch.Tensor): Images with shuffled pixels [B, N, C, H, W]
    """
    b, _, c, h, w = images.shape
    
    images = images.permute(0, 1, 3, 4, 2)                  # [B, N, C, H, W] -> [B, N, H, W, C]
    images = bytes_to_nibbles(images)                       # [B, N, H, W, C] -> [N, N, H*W*C*2]
    
    key_expanded = key.unsqueeze(0).expand(b, -1, -1)       # [N, H*W*C*2] -> [B, N, H*W*C*2]
    
    images_res = torch.gather(images, dim=2, index=key_expanded)
    images_res = nibbles_to_bytes(images_res, [h, w, c])    # [N, N, H*W*C*2] -> [B, N, H, W, C]
    images_res = images_res.permute(0, 1, 4, 2, 3)          # [B, N, H, W, C] -> [B, N, C, H, W]
    return images_res


def rotate_blocks(images: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
    """
    Rotates each block by a given angle specified in the key tensor. The rotation is performed in 90-degree increments

    Args:
        images (torch.Tensor): Blocked Images as [B, N, C, H, W]
        key (torch.Tensor): Permutation order as [N] wit values between [1, 4]
    Returns:
        images_res (torch.Tensor): Images with rotated blocks [B, N, C, H, W]
    """
    
    images_res = torch.zeros_like(images)
    key = key - 1
    
    for k in range(4):
        mask = (key == k)
        if mask.any():
            images_res[:, mask] = torch.rot90(images[:, mask], k=k, dims=[3, 4])
    return images_res


def flip_blocks(images: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
    """
    FLips each block given the key tensor. 

    Args:
        images (torch.Tensor): Blocked Images as [B, N, C, H, W]
        key (torch.Tensor): Flips as [N] wit values in [0, 2]
    Returns:
        images_res (torch.Tensor): Images with flipped blocks [B, N, C, H, W]
    """
    
    images_res = images.clone()
    
    # Vertical Flip at key == 0
    mask = (key == 0)
    if mask.any():
        images_res[:, mask] = torch.flip(images[:, mask], dims=[3])
        
    # Horizontal Flip at key == 1
    mask = (key == 1)
    if mask.any():
        images_res[:, mask] = torch.flip(images[:, mask], dims=[4])

    # No Flips at key == 2
    return images_res


def np_transform(images: torch.Tensor, key: torch.Tensor, L: int=8) -> torch.Tensor:
    """
    Inverts pixel value where key == 1. 

    Args:
        images (torch.Tensor): Blocked Images as [B, N, C, H, W]
        key (torch.Tensor): key [1, 1, C, H, W]
        L (int, optional): The number of bits, defaults to 8
    Returns:
        images_res (torch.Tensor): Images with inverted pixel values [B, N, C, H, W]  
    """
    
    b, n, _, _, _ = images.shape
    
    if key.dim() == 5:
        key_ = key.repeat(b, n, 1, 1, 1)
    else:
        key_ = key.unsqueeze(0).repeat(b, 1, 1, 1, 1)

    images = (images * (1 - key_)) + ((images ^ (2**L - 1)) * key_)
    return images


def np_transform_nibbles(images: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
    """
    Invert pixel nibbles where key == 1. 

    Args:
        images (torch.Tensor): Blocked Images as [B, N, C, H, W]
        key (torch.Tensor): key [1, 1, C, H, W]
    Returns:
        images_res (torch.Tensor): Images with inverted pixel nibbles values [B, N, C, H, W]
    """

    b, n, c, h, w = images.shape
    images = images.permute(0, 1, 3, 4, 2)                        # [B, N, C, H, W] -> [B, N, H, W, C]
    images = bytes_to_nibbles(images).to(torch.int16)             # [B, N, H, W, C] -> [B, N, H*W*C*2]
    
    images[:, :, key] = (15 - images[:, :, key])  # Nibbles are 0 - 15 so invert by 15 - x 
    
    images = nibbles_to_bytes(images.to(torch.uint8), [h, w, c])  # [B, N, H*W*C*2] -> [B, N, H, W, C]
    images = images.permute(0, 1, 4, 2, 3)                        # [B, N, H, W, C] -> [B, N, C, H, W]
    return images


def colour_shuffle(images: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
    """
    Shuffles RGB channels of image blocks according to the key  

    Args:
        images (torch.Tensor): Blocked Images as [B, N, C, H, W]
        key (torch.Tensor): key [N] with values in {0,1,2,3,4,5}
    Returns:
        images_res (torch.Tensor): Images with shuffled RGB channels [B, N, C, H, W]
    """
    
    b, _, _, h, w = images.shape
    
    perms = torch.tensor([
        [0, 1, 2], #RGB
        [0, 2, 1], #RBG
        [1, 0, 2], #GRB
        [1, 2, 0], #GBR
        [2, 0, 1], #BRG
        [2, 1, 0], #BGR
    ], device=images.device, dtype=torch.long)
    
    channel_idx = perms[key]                                                # [N] -> [N, 3]
    channel_idx = channel_idx.view(1, -1, 3, 1, 1).expand(b, -1, -1, h, w)  # [N, 3]  -> [B, N, 3, H, W]

    images = torch.gather(images, dim=2, index=channel_idx)
    return images



# Locally Orderless Images (LOI) =============================================================
def normalize_image(image: torch.Tensor) -> torch.Tensor:
    """
    Normalizes a float image to range [0, 1]

    Args:
        image (torch.Tensor): Image potentially not in range [0, 1]
    Returns:
        image (torch.Tensor): Image in range [0, 1]
    """

    min_v = image.min()
    max_v = image.max()
    
    if min_v >= 0.0 and max_v <= 1.0:
        # Range is [0, 1] -> ok
        pass
    elif min_v >= -1.0 and max_v <= 1.0:
        # Range is [-1, 1] -> Normalize to [0, 1]
        image = (image + 1.0) / 2.0
    elif min_v >= 0.0 and max_v <= 255.0:
        # Range is [0, 255] -> Normalize to [0, 1]
        image = image / 255.0
    else:
        raise ValueError(f"Unsupported input range [{min_v.item():.4f}, {max_v.item():.4f}], expected [0, 1], [-1, 1], or [0, 255]")
    
    return image.clamp(0.0, 1.0)


def gen_orderless(images: torch.Tensor, block_size: list[int], num_bins: int=256) -> torch.Tensor:
    """
    Converts a batch of images to locally orderless representation using histograms.
    
    Args:
        - images (torch.Tensor): Input images (B, C, H, W) with values inside [0, 1]
        - block_size (list): Size of local blocks [BH, BW]
        - num_bins (int): Number of histogram bins, defaults to 256
    Returns:
        - all_hists (torchTensor): Histogram for each image block [B, N, C, num_bins]
    """
    
    b, c, _, _ = images.shape
    bh, bw = block_size
    
    # Quantize to integer bins [0, num_bins-1]
    images = (images * (num_bins -1)).round().clamp(0, num_bins - 1).long()
    
    # Split into Blocks
    blocks = block_image(images, block_size)                # [B, C, H, W] -> [B, N, C, BH, BW]
    num_blocks = blocks.shape[1]
    blocks = torch.reshape(blocks, [b*num_blocks*c, bh*bw]) # [B*N*C, BH*BW]
    
    # Histograms via Bincount with offsets
    offsets = torch.arange(blocks.shape[0], device=blocks.device, dtype=blocks.dtype).unsqueeze(1) * num_bins
    hist = torch.bincount((blocks + offsets).reshape(-1), minlength=blocks.shape[0] * num_bins)
    
    return hist.view(b, num_blocks, c, num_bins)


def render_orderless(all_hists: torch.Tensor, block_size: list[int], image_size: list[int]) -> torch.Tensor:
    """
    Constructs Orderless Images given histograms from image Blocks
    
    Args:
        - all hists (Tensor): Histogram for each image block [B, N, C, num_bins]
        - patch_size (list[int]): Size of local blocks [BH, BW]
        - image_size (list[int]): Size or Orderless images [H, W]
    Returns:
        - orderless_images (tensor): Orderless Images [B, C, H, W]
    """
    
    b, n, c, num_bins = all_hists.shape
    bh, bw = block_size
    h, w = image_size
    
    blocks_h = h // bh
    blocks_w = w // bw
    pixels_per_block = bh * bw
    
    # Use histograms as Probability distributions to sample from
    probs = all_hists.view(b * n * c, num_bins)
    probs = probs + 1e-8
    probs = probs / probs.sum(dim=1, keepdim=True)
    
    # Sample Pixels for each patch/channel
    samples = torch.multinomial(probs, num_samples=pixels_per_block, replacement=True)
    samples = samples.view(b, n, c, bh, bw) # [B*N*C, BH*BW] -> [B, N, C, BH, BW]
    
    # Reassemble to images
    samples = samples.view(b, blocks_h, blocks_w, c, bh, bw)
    samples = samples.permute(0, 3, 1, 4, 2, 5).contiguous()
    samples = samples.view(b, c, h, w)
    
    # Back to [0 - 1]
    samples = samples.float() / (num_bins - 1)
    return samples
    