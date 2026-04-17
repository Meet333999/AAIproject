"""
Demo Script - Quick Demonstration
==================================
Generates a sample noisy image, runs the model (or shows architecture), 
and produces visual output showing the denoising pipeline.

Usage:
    python demo.py
"""

import os
import sys
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.generator import Generator
from models.discriminator import Discriminator
from utils.dataset import DenoisingDataset
from utils.visualization import tensor_to_numpy


def demo_architecture():
    """Print model architecture summary"""
    print("=" * 60)
    print("  GAN Image Denoising - Architecture Demo")
    print("=" * 60)

    gen = Generator()
    disc = Discriminator()

    g_params = sum(p.numel() for p in gen.parameters())
    d_params = sum(p.numel() for p in disc.parameters())

    print(f"\n[Generator] U-Net Architecture")
    print(f"  Parameters: {g_params:,}")
    print(f"  Input:  [B, 3, 256, 256] (noisy RGB image)")
    print(f"  Output: [B, 3, 256, 256] (denoised RGB image)")

    print(f"\n[Discriminator] PatchGAN Architecture")
    print(f"  Parameters: {d_params:,}")
    print(f"  Input:  [B, 6, 256, 256] (noisy + target concatenated)")
    print(f"  Output: [B, 1, 30, 30] (patch-level predictions)")

    print(f"\n[Total] {g_params + d_params:,} parameters")

    # Test forward pass
    x = torch.randn(1, 3, 256, 256)
    with torch.no_grad():
        gen_out = gen(x)
        disc_out = disc(x, gen_out)
    print(f"\n[Test Forward Pass]")
    print(f"  Generator:     {x.shape} -> {gen_out.shape}")
    print(f"  Discriminator: {x.shape} + {gen_out.shape} -> {disc_out.shape}")

    return gen


def demo_noise_types():
    """Demonstrate different noise types on a sample image"""
    print("\n[Demo] Generating noise type comparison...")

    # Create a sample image
    img = Image.new('RGB', (256, 256))
    pixels = img.load()
    for y in range(256):
        for x in range(256):
            r = int(100 + 100 * np.sin(x / 20))
            g = int(100 + 100 * np.cos(y / 20))
            b = int(150 + 50 * np.sin((x + y) / 30))
            pixels[x, y] = (r, g, b)

    from torchvision import transforms
    transform = transforms.Compose([transforms.ToTensor()])
    clean_tensor = transform(img)

    noise_types = ['gaussian', 'salt_pepper', 'poisson', 'speckle']
    fig, axes = plt.subplots(1, 5, figsize=(25, 5))

    axes[0].imshow(clean_tensor.permute(1, 2, 0).numpy())
    axes[0].set_title("Clean Image", fontsize=14, fontweight='bold')
    axes[0].axis("off")

    for i, noise_type in enumerate(noise_types):
        dataset = DenoisingDataset.__new__(DenoisingDataset)
        dataset.noise_type = noise_type
        dataset.sigma = 25
        dataset.noise_amount = 0.05
        noisy = dataset.add_noise(clean_tensor)
        axes[i + 1].imshow(noisy.permute(1, 2, 0).numpy())
        axes[i + 1].set_title(f"{noise_type.replace('_', ' ').title()}\nNoise", fontsize=14)
        axes[i + 1].axis("off")

    plt.suptitle("Noise Types Handled by the GAN Denoising Model", fontsize=16, fontweight='bold')
    plt.tight_layout()
    save_path = os.path.join("results", "noise_types_demo.png")
    os.makedirs("results", exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


def demo_inference(checkpoint_path=None):
    """Run inference if checkpoint exists"""
    if checkpoint_path and os.path.exists(checkpoint_path):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gen = Generator().to(device)
        ckpt = torch.load(checkpoint_path, map_location=device)
        gen.load_state_dict(ckpt['generator_state_dict'])
        gen.eval()
        print(f"\n[Inference] Loaded model from {checkpoint_path}")
        print(f"  Best PSNR: {ckpt.get('psnr', 'N/A')}")
    else:
        print("\n[Info] No checkpoint found. Train the model first with: python train.py")


if __name__ == "__main__":
    gen = demo_architecture()
    demo_noise_types()
    demo_inference("checkpoints/best_model.pth")
    print("\n[Done] Demo complete! Check 'results/' for output images.")
