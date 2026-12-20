import torch

from PIL import Image
from torch.utils.data import Dataset

class BreastCancerDataset(Dataset):
    def __init__(self, dataframe, transform=None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        row = self.dataframe.iloc[idx]

        with Image.open(row["image_path"]) as img:
            image = img.convert("RGB")

        label = torch.tensor(
            row["label"],
            dtype=torch.float32
        )

        if self.transform:
            image = self.transform(image)

        return image, label