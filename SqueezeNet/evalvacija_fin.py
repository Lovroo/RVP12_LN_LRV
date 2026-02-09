#!/usr/bin/env python3
import torch, numpy as np, importlib, sys
from pathlib import Path
from PIL import Image
from torchvision import transforms
from sklearn.metrics import roc_curve

ROOT = Path(__file__).parent
DEVICE = 'mps' if torch.backends.mps.is_available() else 'cpu'

# Load model (match training script exactly)
sys.path.insert(0, str(ROOT))
model_module = importlib.import_module('squeezenet')
model_fn = getattr(model_module, 'build_model')
# Try different call patterns
try:
    model = model_fn(120, (3,400,400), gaze=True)
    print("✓ Loaded with: build_model(120, (3,400,400), gaze=True)")
except TypeError:
    try:
        model = model_fn(120, (3,400,400))
        print("✓ Loaded with: build_model(120, (3,400,400))")
    except TypeError:
        model = model_fn(n_classes=120, image_size=(3,400,400), gaze=True)
        print("✓ Loaded with: build_model(n_classes=120, image_size=(3,400,400), gaze=True)")

model.load_state_dict(torch.load(ROOT/'exts/squeezenet-gaze-best.pkl', map_location='cpu'))
model.to(DEVICE).eval()

# Transform pipeline
tfm = transforms.Compose([transforms.Resize((400,400)), transforms.ToTensor(),
                          transforms.Normalize([0.485,0.456,0.406], [0.229,0.224,0.225])])

# Extract embeddings
def emb(paths):
    embs = []
    with torch.no_grad():
        for i, p in enumerate(paths):
            if i % 50 == 0:
                print(f"  Processing {i}/{len(paths)}...", end='\r')
            out = model(tfm(Image.open(p).convert('RGB')).unsqueeze(0).to(DEVICE))
            embs.append(out[0].cpu().numpy())
    print(f"  Processing {len(paths)}/{len(paths)}... Done!")
    return np.vstack(embs)

# Collect images: gallery=first 4, probe=rest
subjects = {d.name: sorted(d.glob('*.jpg')) for d in (ROOT/'sbvpi/testiranje').iterdir() if d.is_dir()}
gallery = {s: imgs[:4] for s, imgs in subjects.items() if len(imgs)>=5}
probe = {s: imgs[4:] for s, imgs in subjects.items() if len(imgs)>=5}

# Prepare data
gal_p, gal_l = sum([list(imgs) for imgs in gallery.values()], []), sum([[i]*len(imgs) for i,(s,imgs) in enumerate(gallery.items())], [])
pro_p, pro_l = sum([list(imgs) for imgs in probe.values()], []), sum([[i]*len(imgs) for i,(s,imgs) in enumerate(probe.items())], [])

print(f"Gallery: {len(gal_p)}, Probe: {len(pro_p)}")

# Get features
gal_e, pro_e = emb(gal_p), emb(pro_p)

# Cosine similarity
sim = (pro_e/np.linalg.norm(pro_e,axis=1,keepdims=True)) @ (gal_e/np.linalg.norm(gal_e,axis=1,keepdims=True)).T

# Genuine/impostor scores
gen, imp = [], []
for i,pl in enumerate(pro_l):
    for j,gl in enumerate(gal_l):
        (gen if pl==gl else imp).append(sim[i,j])
gen, imp = np.array(gen), np.array(imp)

print(f"Genuine: {len(gen)} (mean={gen.mean():.4f}), Impostor: {len(imp)} (mean={imp.mean():.4f})")

# EER
fpr, tpr, th = roc_curve(np.concatenate([np.ones(len(gen)), np.zeros(len(imp))]), np.concatenate([gen, imp]))
eer = fpr[np.argmin(np.abs(fpr-(1-tpr)))]
print(f"EER: {eer:.4f} ({eer*100:.2f}%) at threshold {th[np.argmin(np.abs(fpr-(1-tpr)))]:.4f}")

# Test thresholds
for t in [0.90, 0.92, 0.94, 0.96, 0.98]:
    print(f"Threshold {t:.2f}: FAR={(imp>=t).mean():.4f}, FRR={(gen<t).mean():.4f}")