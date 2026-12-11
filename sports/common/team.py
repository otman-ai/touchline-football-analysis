from collections.abc import Generator, Iterable
from typing import TypeVar

import cv2
import numpy as np
import supervision as sv
from sklearn.cluster import KMeans
from tqdm import tqdm

V = TypeVar("V")

SIGLIP_MODEL_PATH = "google/siglip-base-patch16-224"


def create_batches(
    sequence: Iterable[V], batch_size: int
) -> Generator[list[V], None, None]:
    """
    Generate batches from a sequence with a specified batch size.

    Args:
        sequence (Iterable[V]): The input sequence to be batched.
        batch_size (int): The size of each batch.

    Yields:
        Generator[List[V], None, None]: A generator yielding batches of the input
            sequence.
    """
    batch_size = max(batch_size, 1)
    current_batch = []
    for element in sequence:
        if len(current_batch) == batch_size:
            yield current_batch
            current_batch = []
        current_batch.append(element)
    if current_batch:
        yield current_batch


class TeamClassifier:
    """
    A classifier that uses a pre-trained SiglipVisionModel for feature extraction,
    UMAP for dimensionality reduction, and KMeans for clustering.
    """

    def __init__(self, device: str = "cpu", batch_size: int = 32):
        """
        Initialize the TeamClassifier with device and batch size.

        Args:
            device (str): The device to run the model on ('cpu' or 'cuda').
            batch_size (int): The batch size for processing images.
        """
        self.device = device
        self.batch_size = batch_size
        import torch
        import umap
        from transformers import AutoProcessor, SiglipVisionModel

        self.torch = torch
        self.features_model = SiglipVisionModel.from_pretrained(SIGLIP_MODEL_PATH).to(
            device
        )
        self.processor = AutoProcessor.from_pretrained(SIGLIP_MODEL_PATH)
        self.reducer = umap.UMAP(n_components=3)
        self.cluster_model = KMeans(n_clusters=2)

    def extract_features(self, crops: list[np.ndarray]) -> np.ndarray:
        """
        Extract features from a list of image crops using the pre-trained
            SiglipVisionModel.

        Args:
            crops (List[np.ndarray]): List of image crops.

        Returns:
            np.ndarray: Extracted features as a numpy array.
        """
        crops = [sv.cv2_to_pillow(crop) for crop in crops]
        batches = create_batches(crops, self.batch_size)
        data = []
        with self.torch.no_grad():
            for batch in tqdm(batches, desc="Embedding extraction"):
                inputs = self.processor(images=batch, return_tensors="pt").to(
                    self.device
                )
                outputs = self.features_model(**inputs)
                embeddings = self.torch.mean(
                    outputs.last_hidden_state, dim=1
                ).cpu().numpy()
                data.append(embeddings)

        return np.concatenate(data)

    def fit(self, crops: list[np.ndarray]) -> None:
        """
        Fit the classifier model on a list of image crops.

        Args:
            crops (List[np.ndarray]): List of image crops.
        """
        crops = [crop for crop in crops if crop.size != 0]
        if not crops:
            raise ValueError("Cannot fit team classifier without a non-empty crop")

        data = self.extract_features(crops)
        projections = self.reducer.fit_transform(data)
        self.cluster_model.fit(projections)

    def predict(self, crops: list[np.ndarray]) -> np.ndarray:
        """
        Predict the cluster labels for a list of image crops.

        Args:
            crops (List[np.ndarray]): List of image crops.

        Returns:
            np.ndarray: Predicted cluster labels.
        """
        if len(crops) == 0:
            return np.array([])

        if any(crop.size == 0 for crop in crops):
            raise ValueError("Cannot predict teams for empty crops")

        data = self.extract_features(crops)
        projections = self.reducer.transform(data)
        return self.cluster_model.predict(projections)


class ColorKMeansTeamClassifier:
    """Cluster player crops by kit color without a pretrained vision model."""

    def __init__(self):
        self.cluster_model = KMeans(n_clusters=2, n_init=10, random_state=42)

    @staticmethod
    def _features(crops: list[np.ndarray]) -> np.ndarray:
        features = []
        for crop in crops:
            if crop.size == 0:
                continue
            # The upper part of the bounding box is more likely to contain the shirt.
            height, width = crop.shape[:2]
            upper = crop[
                int(height * 0.15):max(int(height * 0.15) + 1, int(height * 0.6)),
                int(width * 0.2):max(int(width * 0.2) + 1, int(width * 0.8)),
            ]
            hsv = cv2.cvtColor(upper, cv2.COLOR_BGR2HSV)
            histogram = cv2.calcHist(
                [hsv], [0, 1, 2], None, [18, 4, 4], [0, 180, 0, 256, 0, 256]
            )
            histogram = cv2.normalize(histogram, histogram).flatten()
            features.append(histogram)
        if not features:
            raise ValueError("Cannot fit team classifier without a non-empty crop")
        return np.asarray(features, dtype=np.float32)

    def fit(self, crops: list[np.ndarray]) -> None:
        features = self._features(crops)
        if len(features) < 2:
            raise ValueError("At least two player crops are needed to cluster teams.")
        self.cluster_model.fit(features)

    def predict(self, crops: list[np.ndarray]) -> np.ndarray:
        if not crops:
            return np.array([], dtype=int)
        if any(crop.size == 0 for crop in crops):
            raise ValueError("Cannot predict teams for empty crops")
        return self.cluster_model.predict(self._features(crops))
