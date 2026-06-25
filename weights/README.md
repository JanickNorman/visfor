# Model Weights

This directory holds optional pre-trained model weights that upgrade the system from FALLBACK to LOADED status.

## Files

| File | Size | Purpose |
|------|------|---------|
| `resnet50_noise.pth` | ~100 MB | Custom ResNet-50 fine-tuned on image forgery datasets (CASIA, Columbia). If absent, uses ImageNet pretrained weights. |
| `isolation_forest.pkl` | ~1 MB | IsolationForest fitted on real receipt data. If absent, model is fitted on synthetic priors at startup. |

## Downloading / Generating

```bash
# Generate isolation_forest.pkl from synthetic data (no real data needed):
python scripts/seed_isolation_forest.py

# Download/verify torchvision ResNet-50 ImageNet weights (auto-cached by torchvision):
python scripts/download_weights.py
```

## System Requirements for PDF support

macOS:
```bash
brew install poppler
```

Linux:
```bash
apt-get install -y poppler-utils
```
