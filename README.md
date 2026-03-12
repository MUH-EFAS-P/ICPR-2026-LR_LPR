# ICPR-2026-LR_LPR

ICPR 2026 Low-Resolution License Plate Recognition — V6 Alpha Star
End-to-end multi-frame OCR pipeline for recognising license plates from low-resolution (14px height) surveillance footage. Achieves 69% full-plate accuracy on the ICPR 2026 benchmark.
Architecture
Spatial Transformer Network → ResNet34 backbone (stride-modified) → Attention Fusion (5 frames) → PixelShuffle SR Head → 2-layer BiLSTM → CTC Loss
Key Design Decisions

5 LR frames per track fused via learned soft-attention scoring — model weights sharpest frames automatically
STN affine rectification handles plate skew and perspective distortion before feature extraction
Stride reduction in ResNet34 layer3/layer4 preserves spatial resolution for sequence decoding
HR frame doubling — degraded HR frames added as synthetic training samples, effectively doubling dataset size to ~36k samples
Differential learning rates — pretrained backbone at 0.1× LR, new heads at 1.0× LR
Degradation augmentation (blur, noise, JPEG compression, downscale) simulates real surveillance conditions
AMP mixed precision + persistent DataLoader workers for T4 GPU efficiency

Requirements

Python 3.10, PyTorch 2.x, albumentations ≥ 1.3, torchvision
Google Colab T4 or better
Training data, blind test data, annotations in track folder format

Limitations
Feature-space SR fusion is the primary accuracy ceiling — multi-frame detail is fused after ResNet34 has already compressed raw pixels into abstract representations, discarding sub-pixel inter-frame information available at 14px resolution. Addressed in V8

competition webpage: https://icpr26lrlpr.github.io/
competition leaderboard: https://www.codabench.org/competitions/12259/#/results-tab
