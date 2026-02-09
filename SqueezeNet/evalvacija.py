#!/usr/bin/env python3
"""
Evaluation script for sclera recognition model
Computes EER, VER@FAR, AUC following the SBVPI paper methodology
Adapted for your specific data structure and pkl model file
"""

import os
import sys
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np
from sklearn.metrics import roc_curve, auc
from tqdm import tqdm
import matplotlib.pyplot as plt
import importlib
from collections import defaultdict

# ==================== CONFIGURATION ====================
ROOT = Path(__file__).absolute().parent
MODEL_PATH = ROOT / 'squeezenet.py'  # Must match training!
WEIGHTS_PATH = ROOT / 'exts' / 'squeezenet-gaze-best.pkl'
TEST_DIR = ROOT / 'sbvpi/testiranje'
IMAGE_SIZE = 400
COLOUR_MODE = 'RGB'
BATCH_SIZE = 32
NUM_WORKERS = 4
GAZE_MODEL = True  # Set to True if alpha < 1 in training (yours was 0.95, so gaze=True)
NUM_CLASSES_TRAINED = 120  # ⚠️ IMPORTANT: Must match the number used during training!
DEVICE = 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'

print(f"Using device: {DEVICE}")


# =======================================================


class SimpleImageDataset(Dataset):
    """Dataset for loading images"""

    def __init__(self, image_paths, labels, transform):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert(COLOUR_MODE)
        image = self.transform(image)
        return image, self.labels[idx]


def load_model(model_path, weights_path, num_classes, device):
    """
    Load the trained model from .pkl file
    This matches EXACTLY how your training script loads the model
    """
    print(f"\nLoading model...")
    print(f"  Model definition: {model_path}")
    print(f"  Weights file: {weights_path}")

    if not weights_path.exists():
        raise FileNotFoundError(f"Weights file not found: {weights_path}")

    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    # Import model module (matching your training code)
    sys.path.insert(0, str(model_path.parent))
    model_module = importlib.import_module(model_path.stem)

    # Build model - EXACTLY matching your _load_model function
    channels = len(COLOUR_MODE)
    size = IMAGE_SIZE
    gaze = GAZE_MODEL

    # Try the same getters as your training script
    getters = ('build_model', 'get_model', 'model', 'build', 'MODEL') + \
              (*model_path.parent.parts, model_path.stem)

    model = None
    for getter in getters:
        if hasattr(model_module, getter):
            print(f"  Found getter: {getter}")
            model_fn = getattr(model_module, getter)

            # Try the exact same signatures as your training script
            try:
                # Try signature 1: (num_classes, image_size, gaze=...)
                model = model_fn(num_classes, (channels, size, size), gaze=gaze)
                print(f"  ✓ Loaded with signature: {getter}(num_classes, image_size, gaze=True)")
                break
            except TypeError as e:
                try:
                    # Try signature 2: (num_classes, image_size) - no gaze
                    model = model_fn(num_classes, (channels, size, size))
                    print(f"  ✓ Loaded with signature: {getter}(num_classes, image_size)")
                    break
                except TypeError:
                    try:
                        # Try signature 3: (n_classes=..., image_size=..., gaze=...)
                        model = model_fn(n_classes=num_classes,
                                         image_size=(channels, size, size),
                                         gaze=gaze)
                        print(f"  ✓ Loaded with signature: {getter}(n_classes=..., image_size=..., gaze=...)")
                        break
                    except TypeError:
                        continue

    if model is None:
        raise RuntimeError(
            f"No suitable model builder found in {model_path}\n"
            f"Make sure your squeezenet.py has one of: build_model, get_model, model, build"
        )

    # Load weights from .pkl
    print(f"  Loading weights...")
    state_dict = torch.load(weights_path, map_location='cpu')
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()

    print(f"✓ Model loaded successfully")
    print(f"  Model type: {type(model).__name__}")
    print(f"  Number of classes: {num_classes}")
    print(f"  Gaze component: {gaze}")

    return model


def parse_filename(filename):
    """
    Parse filename to extract gaze direction
    Example: 100L_l_1.jpg -> gaze='l'
    """
    parts = filename.stem.split('_')
    if len(parts) >= 2:
        return parts[1]  # 'l', 'r', 's', or 'u'
    return None


def collect_test_images(test_dir):
    """
    Collect all images from test directory organized by subject
    Returns: dict mapping subject_id -> {gaze_dir: [image_paths]}
    """
    test_dir = Path(test_dir)
    if not test_dir.exists():
        raise FileNotFoundError(f"Test directory not found: {test_dir}")

    subjects = {}
    subject_dirs = sorted([d for d in test_dir.iterdir() if d.is_dir()])

    print(f"\nCollecting test images from: {test_dir}")
    print(f"Found {len(subject_dirs)} subjects")

    for subject_dir in subject_dirs:
        subject_id = subject_dir.name

        # Organize images by gaze direction
        gaze_images = defaultdict(list)
        for img in subject_dir.iterdir():
            if img.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                gaze = parse_filename(img)
                if gaze:
                    gaze_images[gaze].append(str(img))

        if gaze_images:
            # Convert to regular dict and sort
            subjects[subject_id] = {k: sorted(v) for k, v in gaze_images.items()}
            total_images = sum(len(v) for v in subjects[subject_id].values())
            print(f"  {subject_id}: {total_images} images across {len(subjects[subject_id])} gaze directions")

    return subjects


def create_gallery_probe_split(subjects):
    """
    Split images into gallery and probe sets following SBVPI paper:
    - Gallery: 1 image per gaze direction (4 total per subject)
    - Probe: All remaining images
    """
    gallery = {}
    probe = {}

    print(f"\nCreating gallery/probe split...")

    for subject_id, gaze_dict in subjects.items():
        gallery_images = []
        probe_images = []

        # For each gaze direction, take first image for gallery, rest for probe
        for gaze, images in gaze_dict.items():
            if len(images) > 0:
                gallery_images.append(images[0])  # First image -> gallery
                probe_images.extend(images[1:])  # Rest -> probe

        # Only include subjects with enough images
        if len(gallery_images) >= 2 and len(probe_images) >= 1:
            gallery[subject_id] = gallery_images
            probe[subject_id] = probe_images
        else:
            print(f"  Warning: Skipping {subject_id} (insufficient images)")

    total_gallery = sum(len(v) for v in gallery.values())
    total_probe = sum(len(v) for v in probe.values())

    print(f"  Gallery: {len(gallery)} subjects, {total_gallery} images")
    print(f"  Probe: {len(probe)} subjects, {total_probe} images")

    return gallery, probe


def extract_embeddings(model, image_paths, labels, device, batch_size=32):
    """Extract feature embeddings from the model"""
    from torchvision import transforms

    # Same transforms as training
    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    dataset = SimpleImageDataset(image_paths, labels, transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS)

    all_embeddings = []
    all_labels = []

    with torch.no_grad():
        for images, lbls in tqdm(loader, desc="  Extracting embeddings"):
            images = images.to(device)

            # Forward pass
            outputs = model(images)

            # Handle gaze model (returns tuple of (id_output, gaze_output))
            if GAZE_MODEL and isinstance(outputs, tuple):
                outputs = outputs[0]  # Take only identity output

            # Use logits as embeddings (or extract from earlier layer if needed)
            embeddings = outputs.cpu().numpy()

            all_embeddings.append(embeddings)
            all_labels.extend(lbls.numpy())

    embeddings = np.vstack(all_embeddings)
    labels = np.array(all_labels)

    return embeddings, labels


def compute_cosine_similarity(features1, features2):
    """Compute cosine similarity between two sets of features"""
    # Normalize
    features1_norm = features1 / (np.linalg.norm(features1, axis=1, keepdims=True) + 1e-8)
    features2_norm = features2 / (np.linalg.norm(features2, axis=1, keepdims=True) + 1e-8)

    # Compute similarity
    similarity = np.dot(features1_norm, features2_norm.T)
    return similarity


def evaluate_verification(gallery_embeddings, probe_embeddings, gallery_labels, probe_labels):
    """
    Perform verification evaluation
    Returns genuine and impostor scores
    """
    print("\nEvaluating verification...")

    # Compute all pairwise similarities
    similarities = compute_cosine_similarity(probe_embeddings, gallery_embeddings)

    genuine_scores = []
    impostor_scores = []

    # For each probe, compare with all gallery images
    for probe_idx, probe_label in enumerate(probe_labels):
        for gallery_idx, gallery_label in enumerate(gallery_labels):
            score = similarities[probe_idx, gallery_idx]

            if probe_label == gallery_label:
                # Same subject (genuine)
                genuine_scores.append(score)
            else:
                # Different subject (impostor)
                impostor_scores.append(score)

    genuine_scores = np.array(genuine_scores)
    impostor_scores = np.array(impostor_scores)

    print(f"  Genuine comparisons: {len(genuine_scores):,}")
    print(f"  Impostor comparisons: {len(impostor_scores):,}")
    print(f"  Genuine score: mean={genuine_scores.mean():.4f}, std={genuine_scores.std():.4f}")
    print(f"  Impostor score: mean={impostor_scores.mean():.4f}, std={impostor_scores.std():.4f}")

    return genuine_scores, impostor_scores


def compute_eer(genuine_scores, impostor_scores):
    """Compute Equal Error Rate"""
    # Prepare labels: 1 for genuine, 0 for impostor
    y_true = np.concatenate([np.ones(len(genuine_scores)), np.zeros(len(impostor_scores))])
    y_scores = np.concatenate([genuine_scores, impostor_scores])

    # Compute ROC curve
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)

    # FRR = 1 - TPR
    frr = 1 - tpr

    # Find EER (where FPR = FRR)
    eer_idx = np.nanargmin(np.absolute(fpr - frr))
    eer = fpr[eer_idx]
    eer_threshold = thresholds[eer_idx]

    return eer, eer_threshold, fpr, tpr, thresholds


def compute_metrics(genuine_scores, impostor_scores):
    """Compute all verification metrics"""
    print("\nComputing metrics...")

    eer, eer_threshold, fpr, tpr, thresholds = compute_eer(genuine_scores, impostor_scores)

    # Compute AUC
    roc_auc = auc(fpr, tpr)

    # Compute VER @ specific FARs (following the paper)
    ver_at_0001_far = np.interp(0.001, fpr, tpr)  # VER @ 0.1% FAR
    ver_at_001_far = np.interp(0.01, fpr, tpr)  # VER @ 1% FAR

    metrics = {
        'EER': eer,
        'EER_threshold': eer_threshold,
        'AUC': roc_auc,
        'VER@0.1%FAR': ver_at_0001_far,
        'VER@1%FAR': ver_at_001_far,
        'FPR': fpr,
        'TPR': tpr,
        'thresholds': thresholds
    }

    return metrics


def plot_roc_curve(metrics, save_path='roc_curve.png'):
    """Plot ROC curve"""
    plt.figure(figsize=(10, 8))

    plt.plot(metrics['FPR'], metrics['TPR'], 'b-', linewidth=2,
             label=f"ROC curve (AUC = {metrics['AUC']:.4f})")
    plt.plot([0, 1], [0, 1], 'r--', linewidth=1, label='Random classifier')

    # Mark EER point
    eer = metrics['EER']
    plt.scatter([eer], [1 - eer], c='red', s=150, zorder=5,
                label=f"EER = {eer:.4f} ({eer * 100:.2f}%)", marker='o', edgecolors='black', linewidth=2)

    plt.xlabel('False Accept Rate (FAR)', fontsize=14, fontweight='bold')
    plt.ylabel('True Accept Rate (TAR / VER)', fontsize=14, fontweight='bold')
    plt.title('ROC Curve - Sclera Verification', fontsize=16, fontweight='bold')
    plt.legend(fontsize=11, loc='lower right')
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ ROC curve saved to: {save_path}")
    plt.close()


def plot_score_distributions(genuine_scores, impostor_scores, eer_threshold, save_path='score_distributions.png'):
    """Plot genuine and impostor score distributions"""
    plt.figure(figsize=(12, 6))

    # Plot histograms
    plt.hist(impostor_scores, bins=50, alpha=0.7, label='Impostor', color='red', density=True, edgecolor='black')
    plt.hist(genuine_scores, bins=50, alpha=0.7, label='Genuine', color='green', density=True, edgecolor='black')

    # Add EER threshold line
    plt.axvline(eer_threshold, color='black', linestyle='--', linewidth=2, label=f'EER Threshold = {eer_threshold:.3f}')

    plt.xlabel('Similarity Score', fontsize=14, fontweight='bold')
    plt.ylabel('Density', fontsize=14, fontweight='bold')
    plt.title('Score Distributions: Genuine vs Impostor', fontsize=16, fontweight='bold')
    plt.legend(fontsize=12, loc='upper right')
    plt.grid(True, alpha=0.3, linestyle='--')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Score distributions saved to: {save_path}")
    plt.close()


def print_results(metrics):
    """Print formatted results"""
    print("\n" + "=" * 70)
    print(" " * 20 + "EVALUATION RESULTS")
    print("=" * 70)
    print(f"\nEqual Error Rate (EER):           {metrics['EER']:.4f}  ({metrics['EER'] * 100:.2f}%)")
    print(f"  └─ Threshold at EER:            {metrics['EER_threshold']:.4f}")
    print(f"\nArea Under Curve (AUC):           {metrics['AUC']:.4f}")
    print(f"\nVerification Rate @ 0.1% FAR:     {metrics['VER@0.1%FAR']:.4f}  ({metrics['VER@0.1%FAR'] * 100:.2f}%)")
    print(f"Verification Rate @ 1% FAR:       {metrics['VER@1%FAR']:.4f}  ({metrics['VER@1%FAR'] * 100:.2f}%)")
    print("=" * 70)

    print("\n" + "=" * 70)
    print("COMPARISON WITH SBVPI PAPER (Table 5 - CNN model)")
    print("=" * 70)
    print(f"{'Metric':<25} {'Paper':<15} {'Your Model':<15} {'Difference'}")
    print("-" * 70)

    paper_results = {
        'EER': 0.144,
        'VER@0.1%FAR': 0.178,
        'VER@1%FAR': 0.451,
        'AUC': 0.933
    }

    for metric_name, paper_value in paper_results.items():
        your_value = metrics[metric_name]
        diff = your_value - paper_value
        sign = "+" if diff > 0 else ""
        print(f"{metric_name:<25} {paper_value:<15.4f} {your_value:<15.4f} {sign}{diff:.4f}")

    print("=" * 70)

    # Interpretation
    if metrics['EER'] < 0.20:
        quality = "Excellent"
    elif metrics['EER'] < 0.30:
        quality = "Good"
    elif metrics['EER'] < 0.40:
        quality = "Fair"
    else:
        quality = "Needs improvement"

    print(f"\nModel Quality: {quality}")
    print("=" * 70 + "\n")


def main():
    print("=" * 70)
    print(" " * 15 + "SCLERA RECOGNITION EVALUATION")
    print("=" * 70)

    # 1. Collect test images
    subjects = collect_test_images(TEST_DIR)

    if len(subjects) == 0:
        raise ValueError("No subjects found in test directory!")

    # 2. Create gallery/probe split
    gallery, probe = create_gallery_probe_split(subjects)

    if len(gallery) == 0 or len(probe) == 0:
        raise ValueError("Insufficient data for gallery/probe split!")

    # 3. Prepare data
    # Create label mapping
    subject_to_label = {subj_id: idx for idx, subj_id in enumerate(sorted(gallery.keys()))}
    num_test_subjects = len(subject_to_label)

    print(f"\nNumber of test subjects: {num_test_subjects}")
    print(f"Model was trained with: {NUM_CLASSES_TRAINED} classes")

    # Gallery data
    gallery_paths = []
    gallery_labels = []
    for subj_id, images in gallery.items():
        label = subject_to_label[subj_id]
        gallery_paths.extend(images)
        gallery_labels.extend([label] * len(images))

    # Probe data
    probe_paths = []
    probe_labels = []
    for subj_id, images in probe.items():
        label = subject_to_label[subj_id]
        probe_paths.extend(images)
        probe_labels.extend([label] * len(images))

    # 4. Load model
    print("\n3. Loading model...")
    # ⚠️ CRITICAL: Use the number of classes the model was TRAINED with (120), not test set size (100)!
    model = load_model(MODEL_PATH, WEIGHTS_PATH, NUM_CLASSES_TRAINED, DEVICE)

    # 5. Extract embeddings
    print("\nExtracting gallery embeddings...")
    gallery_embeddings, _ = extract_embeddings(model, gallery_paths, gallery_labels, DEVICE, BATCH_SIZE)

    print("Extracting probe embeddings...")
    probe_embeddings, _ = extract_embeddings(model, probe_paths, probe_labels, DEVICE, BATCH_SIZE)

    # 6. Evaluate
    genuine_scores, impostor_scores = evaluate_verification(
        gallery_embeddings, probe_embeddings,
        gallery_labels, probe_labels
    )

    # 7. Compute metrics
    metrics = compute_metrics(genuine_scores, impostor_scores)

    # 8. Print results
    print_results(metrics)

    # 9. Generate plots
    print("\nGenerating plots...")
    plot_roc_curve(metrics, save_path=ROOT / 'roc_curve.png')
    plot_score_distributions(genuine_scores, impostor_scores,
                             metrics['EER_threshold'],
                             save_path=ROOT / 'score_distributions.png')

    print("\n" + "=" * 70)
    print("✓ EVALUATION COMPLETE")
    print("=" * 70 + "\n")

    return metrics


if __name__ == '__main__':
    metrics = main()