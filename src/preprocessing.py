"""
Le but ici est de transformer une image en tenseur
"""

from torchvision import transforms

IMAGE_SIZE = 128

base_transform = transforms.Compose([
    transforms.Grayscale(
        num_output_channels=1
    ),
    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        antialias=True
    ),
    transforms.ToTensor()
])