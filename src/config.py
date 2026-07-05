"""
Project Configuration
"""

# -------------------------
# Dataset Paths
# -------------------------

DATASET_PATH = "../dataset"
OUTPUT_PATH = "../output"

EMBEDDINGS_FILE = "../embeddings.npy"
FILENAMES_FILE = "../filenames.npy"

CONFIDENCE_CSV = "../confidence_scores.csv"

# -------------------------
# Face Recognition
# -------------------------

MODEL_NAME = "buffalo_l"

DETECTION_SIZE = (640, 640)

MIN_FACE_AREA = 2000

MIN_FACE_CONFIDENCE = 0.50

# -------------------------
# Clustering
# -------------------------

DBSCAN_EPS = 0.62

MIN_SAMPLES = 1

COSINE_METRIC = "cosine"