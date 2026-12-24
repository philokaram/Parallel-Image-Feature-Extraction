import cudafeatures
import numpy as np
from PIL import Image

# Load image
image = Image.open("../../images/t.bmp").convert("RGB")

# Convert to NumPy
image = np.array(image, dtype=np.uint8)

# Extract features using CUDA
features = cudafeatures.extract_features(image)

print("\nExtracted Features:")

names = [
    "Width",
    "Height",
    "Mean_R",
    "Mean_G",
    "Mean_B",
    "Mean_Gray",
    "Std_Gray"
]

for name, value in zip(names, features):
    print(f"{name}: {value}")