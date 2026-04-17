"""
Test / Evaluation Script
========================
Load trained model and evaluate on test images.

Usage:
    python test.py --checkpoint checkpoints/best_model.pth --test_dir dataset/test/
"""

import os
import sys
import argparse
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.generator import Generator
from utils.dataset import DenoisingDataset
from utils.metrics import evaluate_batch
from utils.visualization import plot_comparison


def test():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--test_dir", type=str, default="dataset/test")
    parser.add_argument("--output_dir", type=str, default="results/test_output")
    parser.add_argument("--noise_type", type=str, default="gaussian")
    parser.add_argument("--sigma", type=int, default=25)
    parser.add_argument("--image_size", type=int, default=256)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    # Load model
    generator = Generator().to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    generator.load_state_dict(checkpoint['generator_state_dict'])
    generator.eval()
    print(f"[Loaded] Model from {args.checkpoint} (PSNR: {checkpoint.get('psnr', 'N/A')})")

    # Dataset
    dataset = DenoisingDataset(args.test_dir, args.image_size, args.noise_type, args.sigma)
    loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False)

    total_psnr = 0.0
    total_ssim = 0.0

    with torch.no_grad():
        for i, (noisy, clean) in enumerate(loader):
            noisy, clean = noisy.to(device), clean.to(device)
            denoised = generator(noisy)
            metrics = evaluate_batch(denoised, clean)

            total_psnr += metrics["psnr"]
            total_ssim += metrics["ssim"]

            plot_comparison(
                noisy, denoised, clean,
                save_path=os.path.join(args.output_dir, f"result_{i+1:03d}.png"),
                psnr_val=metrics["psnr"],
                ssim_val=metrics["ssim"]
            )
            print(f"  Image {i+1}: PSNR={metrics['psnr']:.2f} dB, SSIM={metrics['ssim']:.4f}")

    n = len(dataset)
    print(f"\n{'='*50}")
    print(f"  Average PSNR: {total_psnr/n:.2f} dB")
    print(f"  Average SSIM: {total_ssim/n:.4f}")
    print(f"  Results saved to {args.output_dir}")
    print(f"{'='*50}")


if __name__ == "__main__":
    test()
