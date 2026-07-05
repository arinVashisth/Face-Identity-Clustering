import os
from config import *
import numpy as np
from embeddings import FaceEmbedder
from clustering import FaceCluster
from confidence import ConfidenceCalculator
from sklearn.preprocessing import normalize
from evaluation import Evaluator
from report import ReportGenerator
from utils import banner
from visualization import ClusterVisualizer
from dashboard import *


dataset = DATASET_PATH

embedder = FaceEmbedder()

embeddings = []
filenames = []



banner("Generating Face Embeddings")

for image_name in os.listdir(dataset):

    image_path = os.path.join(dataset, image_name)

    embedding = embedder.get_embedding(image_path)

    if embedding is None:
        print(f"{image_name} -> No face found")
        continue

    embeddings.append(embedding)
    filenames.append(image_name)

    print(f"{image_name} -> Embedding Shape: {embedding.shape}")

embeddings = np.array(embeddings)
embeddings = normalize(embeddings, norm="l2")
np.save(EMBEDDINGS_FILE, embeddings)
np.save(FILENAMES_FILE, filenames)

print("\nSaved embeddings successfully!")
print("Embedding Matrix Shape:", embeddings.shape)

cluster = FaceCluster()

labels = cluster.cluster_faces()

calculator = ConfidenceCalculator(
    embeddings,
    filenames,
    labels
)

calculator.calculate()
evaluator = Evaluator(
    filenames,
    labels
)

metrics = evaluator.evaluate()

report = ReportGenerator(
    embeddings,
    labels,
    "../confidence_scores.csv",
    metrics
)

report.generate()

visualizer = ClusterVisualizer()

visualizer.create_gallery()

dashboard = Dashboard()
dashboard.generate()