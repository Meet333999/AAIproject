"""
Training Script for Image Denoising GAN
========================================
Trains Generator and Discriminator alternately on noisy/clean image pairs.

Usage:
    python train.py --epochs 100 --batch_size 8 --noise_type gaussian --sigma 25
"""

import os
import sys
import argparse
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.generator import Generator
from models.discriminator import Discriminator
from models.losses import GeneratorLoss, DiscriminatorLoss
from utils.dataset import get_dataloaders
from utils.metrics import evaluate_batch
from utils.visualization import plot_comparison, plot_training_curves


def parse_args():
    parser = argparse.ArgumentParser(description="Train Image Denoising GAN")
    parser.add_argument("--train_dir", type=str, default="dataset/train", help="Training images directory")
    parser.add_argument("--test_dir", type=str, default="dataset/test", help="Test images directory")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--image_size", type=int, default=256, help="Image size")
    parser.add_argument("--noise_type", type=str, default="gaussian",
                        choices=["gaussian", "salt_pepper", "poisson", "speckle", "mixed"])
    parser.add_argument("--sigma", type=int, default=25, help="Gaussian noise sigma")
    parser.add_argument("--lambda_pixel", type=float, default=100.0, help="L1 loss weight")
    parser.add_argument("--lambda_perceptual", type=float, default=10.0, help="Perceptual loss weight")
    parser.add_argument("--save_interval", type=int, default=10, help="Save checkpoint every N epochs")
    parser.add_argument("--sample_interval", type=int, default=5, help="Save sample images every N epochs")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    parser.add_argument("--results_dir", type=str, default="results")
    return parser.parse_args()


def train():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] Using: {device}")

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)

    # Data
    train_loader, test_loader = get_dataloaders(
        args.train_dir, args.test_dir, args.batch_size, args.image_size,
        args.noise_type, args.sigma
    )

    # Models
    generator = Generator().to(device)
    discriminator = Discriminator().to(device)

    # Losses
    g_criterion = GeneratorLoss(args.lambda_pixel, args.lambda_perceptual).to(device)
    d_criterion = DiscriminatorLoss()

    # Optimizers
    g_optimizer = Adam(generator.parameters(), lr=args.lr, betas=(0.5, 0.999))
    d_optimizer = Adam(discriminator.parameters(), lr=args.lr, betas=(0.5, 0.999))

    # Schedulers
    g_scheduler = CosineAnnealingLR(g_optimizer, T_max=args.epochs, eta_min=1e-6)
    d_scheduler = CosineAnnealingLR(d_optimizer, T_max=args.epochs, eta_min=1e-6)

    # Training history
    g_losses_history = []
    d_losses_history = []
    psnr_history = []
    best_psnr = 0.0

    print(f"\n{'='*60}")
    print(f"  GAN Image Denoising Training")
    print(f"  Noise: {args.noise_type} (sigma={args.sigma})")
    print(f"  Epochs: {args.epochs} | Batch: {args.batch_size} | LR: {args.lr}")
    print(f"  Generator params: {sum(p.numel() for p in generator.parameters()):,}")
    print(f"  Discriminator params: {sum(p.numel() for p in discriminator.parameters()):,}")
    print(f"{'='*60}\n")

    for epoch in range(1, args.epochs + 1):
        generator.train()
        discriminator.train()
        epoch_g_loss = 0.0
        epoch_d_loss = 0.0
        num_batches = 0

        for batch_idx, (noisy, clean) in enumerate(train_loader):
            noisy, clean = noisy.to(device), clean.to(device)
            batch_size = noisy.size(0)

            # Labels
            real_label = torch.ones(batch_size, 1, 30, 30, device=device)
            fake_label = torch.zeros(batch_size, 1, 30, 30, device=device)

            # =====================
            # Train Discriminator
            # =====================
            d_optimizer.zero_grad()
            
            generated = generator(noisy)
            pred_real = discriminator(noisy, clean)
            pred_fake = discriminator(noisy, generated.detach())
            d_loss = d_criterion(pred_real, pred_fake, real_label, fake_label)
            d_loss.backward()
            d_optimizer.step()

            # =====================
            # Train Generator
            # =====================
            g_optimizer.zero_grad()
            
            pred_fake_for_g = discriminator(noisy, generated)
            g_loss, loss_dict = g_criterion(pred_fake_for_g, generated, clean, real_label)
            g_loss.backward()
            g_optimizer.step()

            epoch_g_loss += g_loss.item()
            epoch_d_loss += d_loss.item()
            num_batches += 1

            g_losses_history.append(g_loss.item())
            d_losses_history.append(d_loss.item())

        # Update schedulers
        g_scheduler.step()
        d_scheduler.step()

        avg_g = epoch_g_loss / max(num_batches, 1)
        avg_d = epoch_d_loss / max(num_batches, 1)

        # Evaluate on test set
        generator.eval()
        total_psnr = 0.0
        total_ssim = 0.0
        test_count = 0

        with torch.no_grad():
            for noisy, clean in test_loader:
                noisy, clean = noisy.to(device), clean.to(device)
                denoised = generator(noisy)
                metrics = evaluate_batch(denoised, clean)
                total_psnr += metrics["psnr"]
                total_ssim += metrics["ssim"]
                test_count += 1

        avg_psnr = total_psnr / max(test_count, 1)
        avg_ssim = total_ssim / max(test_count, 1)
        psnr_history.append(avg_psnr)

        print(f"Epoch [{epoch}/{args.epochs}] | G_loss: {avg_g:.4f} | D_loss: {avg_d:.4f} | "
              f"PSNR: {avg_psnr:.2f} dB | SSIM: {avg_ssim:.4f}")

        # Save best model
        if avg_psnr > best_psnr:
            best_psnr = avg_psnr
            torch.save({
                'epoch': epoch,
                'generator_state_dict': generator.state_dict(),
                'discriminator_state_dict': discriminator.state_dict(),
                'g_optimizer': g_optimizer.state_dict(),
                'd_optimizer': d_optimizer.state_dict(),
                'psnr': best_psnr,
            }, os.path.join(args.checkpoint_dir, "best_model.pth"))
            print(f"  ★ New best model saved (PSNR: {best_psnr:.2f} dB)")

        # Save sample images
        if epoch % args.sample_interval == 0:
            with torch.no_grad():
                for noisy, clean in test_loader:
                    noisy, clean = noisy.to(device), clean.to(device)
                    denoised = generator(noisy)
                    plot_comparison(
                        noisy, denoised, clean,
                        save_path=os.path.join(args.results_dir, f"epoch_{epoch:03d}.png"),
                        title=f"Epoch {epoch}",
                        psnr_val=avg_psnr,
                        ssim_val=avg_ssim
                    )
                    break

        # Save checkpoint
        if epoch % args.save_interval == 0:
            torch.save({
                'epoch': epoch,
                'generator_state_dict': generator.state_dict(),
                'discriminator_state_dict': discriminator.state_dict(),
                'g_optimizer': g_optimizer.state_dict(),
                'd_optimizer': d_optimizer.state_dict(),
                'psnr': avg_psnr,
            }, os.path.join(args.checkpoint_dir, f"checkpoint_epoch_{epoch}.pth"))

    # Save final training curves
    plot_training_curves(
        g_losses_history, d_losses_history, psnr_history,
        save_path=os.path.join(args.results_dir, "training_curves.png")
    )
    print(f"\n{'='*60}")
    print(f"  Training Complete!")
    print(f"  Best PSNR: {best_psnr:.2f} dB")
    print(f"{'='*60}")


if __name__ == "__main__":
    train()
