import os
import numpy as np
import pandas as pd

from PIL import Image
import cudafeatures


def extract_folder(folder):

    results = []

    for filename in os.listdir(folder):

        if not filename.lower().endswith(".bmp"):
            continue

        path = os.path.join(folder, filename)

        image = Image.open(path).convert("RGB")

        image = np.asarray(image,dtype=np.uint8)

        features = cudafeatures.extract_features(image)

        results.append([filename, *features])

        print("Processed:", filename)

    columns = [
        "Filename",
        "Width",
        "Height",
        "Mean_R",
        "Mean_G",
        "Mean_B",
        "Mean_Gray",
        "Std_Gray"
    ]

    return pd.DataFrame(results, columns=columns)


# Extract all images
df = extract_folder("../../images")

print("\nFeature Dataset:")
print(df)

# Save CSV
df.to_csv("features.csv", index=False)

print("\nCSV saved successfully!")