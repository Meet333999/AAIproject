# GAN-Based Image Denoising for Real Scene Images

## Advanced Artificial Intelligence Project

### Overview
This project implements a **Generative Adversarial Network (GAN)** for removing unwanted noise from real-world scene images. The model uses a U-Net based Generator with PatchGAN Discriminator architecture, trained on synthetically noised versions of the BSD68/CBSD68 and custom datasets.

### Architecture

#### Generator (U-Net with Skip Connections)
- **Encoder**: 4 downsampling blocks with Conv2d → BatchNorm → LeakyReLU
- **Bottleneck**: 512-channel feature extraction
- **Decoder**: 4 upsampling blocks with ConvTranspose2d → BatchNorm → ReLU + skip connections
- **Output**: Tanh activation for normalized pixel values

#### Discriminator (PatchGAN)
- 4-layer convolutional network outputting a patch-level real/fake map
- Uses spectral normalization for training stability
- Instance normalization for better generalization

#### Loss Functions
- **Adversarial Loss**: Binary Cross-Entropy (BCE)
- **Pixel-wise Loss**: L1 Loss (weighted λ=100)
- **Perceptual Loss**: VGG-16 feature matching
- **Total Generator Loss**: L_adv + λ·L1 + μ·L_perceptual

### Noise Types Handled
1. **Gaussian Noise** (σ = 15, 25, 50)
2. **Salt & Pepper Noise**
3. **Poisson (Shot) Noise**
4. **Speckle Noise**
5. **Mixed Noise** (combination of above)

### Project Structure
```
GAN_Image_Denoising_Project/
├── README.md                  # This file
├── models/
│   ├── generator.py           # U-Net Generator architecture
│   ├── discriminator.py       # PatchGAN Discriminator
│   └── losses.py              # Custom loss functions
├── utils/
│   ├── dataset.py             # Dataset class with noise injection
│   ├── metrics.py             # PSNR, SSIM evaluation metrics
│   └── visualization.py       # Result plotting utilities
├── dataset/
│   └── prepare_dataset.py     # Download and prepare training data
├── train.py                   # Main training script
├── test.py                    # Evaluation and inference script
├── demo.py                    # Quick demo with sample images
├── results/                   # Output directory for results
└── checkpoints/               # Saved model weights
```

### Requirements
- Python 3.8+
- PyTorch >= 1.12
- torchvision
- Pillow
- matplotlib
- numpy
- scikit-image (optional, for SSIM)

### Quick Start

```bash
# 1. Prepare the dataset (downloads sample images + generates noisy pairs)
python dataset/prepare_dataset.py

# 2. Train the model
python train.py --epochs 100 --batch_size 8 --noise_type gaussian --sigma 25

# 3. Test / Evaluate
python test.py --checkpoint checkpoints/best_generator.pth --test_dir dataset/test/

# 4. Quick demo
python demo.py
```

### Training Details
| Parameter | Value |
|-----------|-------|
| Optimizer | Adam (β1=0.5, β2=0.999) |
| Learning Rate | 2e-4 (with cosine annealing) |
| Batch Size | 8 |
| Image Size | 256×256 |
| Epochs | 100-200 |
| GPU | NVIDIA GPU recommended |

### Evaluation Metrics
- **PSNR** (Peak Signal-to-Noise Ratio): Higher is better (target > 28 dB)
- **SSIM** (Structural Similarity Index): Higher is better (target > 0.85)
- **Visual Quality**: Side-by-side comparisons

### References
1. Goodfellow et al., "Generative Adversarial Nets", NeurIPS 2014
2. Isola et al., "Image-to-Image Translation with Conditional Adversarial Networks" (pix2pix), CVPR 2017
3. Ronneberger et al., "U-Net: Convolutional Networks for Biomedical Image Segmentation", MICCAI 2015
4. Chen & Pock, "Trainable Nonlinear Reaction Diffusion", IEEE TPAMI 2017

### License
Academic use only - Advanced AI Course Project
