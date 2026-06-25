"""
Pre-download torchvision ResNet-50 ImageNet weights so first startup is instant.
Weights are cached by torchvision in ~/.cache/torch/hub/.
"""
import sys

try:
    import torchvision.models as models
    print("Downloading ResNet-50 ImageNet weights via torchvision…")
    _ = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    print("Done. Weights cached at ~/.cache/torch/hub/")
except ImportError:
    print("torchvision not installed. Install with: pip install torchvision")
    sys.exit(1)
