#!/usr/bin/env python3
import torch, numpy as np, importlib, sys
from pathlib import Path
from PIL import Image
from torchvision import transforms
from sklearn.metrics import roc_curve
import pickle


DEVICE = 'mps' if torch.backends.mps.is_available() else 'cpu'
scleranet = importlib.import_module('scleranet')
model_funkcija = getattr(scleranet, 'build_model')
model = model_funkcija(n_classes=120, gaze=True)
sd = torch.load('exts/scleranet/scleranet-gaze-best.pkl', map_location='cpu')
model.load_state_dict(sd)
model.to(DEVICE).eval()

tramsformacija = transforms.Compose([transforms.Resize((400,400)), transforms.ToTensor(), transforms.Normalize([0.485,0.456,0.406], [0.229,0.224,0.225])])
def embeding(paths):
    embs = []
    with torch.no_grad():
        for i, path in enumerate(paths):
            out = model(tramsformacija(Image.open(path).convert('RGB')).unsqueeze(0).to(DEVICE))
            embs.append(out[0].cpu().numpy())
    return np.vstack(embs)

counter = 0
galerija_oseb = []
galerija_oseb_id = []
probe = []
probe_id = []
for x in Path('sbvpi/testiranje/').iterdir():
    imgs = sorted(x.glob("*.jpg"))
    for i in range(len(imgs)):
        if i in [0,4,8,12]:
            galerija_oseb.append(imgs[i])
            galerija_oseb_id.append(counter)
        else:
            probe.append(imgs[i])
            probe_id.append(counter)
    counter = counter+1
eer_rezultati = []
izracuni_podobnosti_verificirani_array = []
izracuni_podobnosti_zavrnjeni_array = []


for x in range(5):
    osebe_start = x * 20
    osebe_end = (x + 1) * 20
    osebe_v_skupini = set(range(osebe_start, osebe_end))

    gal_idx = [i for i, gid in enumerate(galerija_oseb_id) if gid in osebe_v_skupini]
    prb_idx = [i for i, pid in enumerate(probe_id) if pid in osebe_v_skupini]

    garlerija_oseb_izracun = embeding([galerija_oseb[i] for i in gal_idx])
    probe_izracun = embeding([probe[i] for i in prb_idx])
    galerija_oseb_id_skupina = [galerija_oseb_id[i] for i in gal_idx]
    probe_id_skupina = [probe_id[i] for i in prb_idx]

    # kosinusna podobnost
    matrika_podobnosti = (probe_izracun / np.linalg.norm(probe_izracun, axis=1, keepdims=True)) @ \
                         (garlerija_oseb_izracun / np.linalg.norm(garlerija_oseb_izracun, axis=1, keepdims=True)).T

    izracuni_podobnosti_verificirani = []
    izracuni_podobnosti_zavrnjeni = []

    for i, pl in enumerate(probe_id_skupina):
        for j, gl in enumerate(galerija_oseb_id_skupina):
            if pl == gl:
                izracuni_podobnosti_verificirani.append(matrika_podobnosti[i, j])
            else:
                izracuni_podobnosti_zavrnjeni.append(matrika_podobnosti[i, j])

    izracuni_podobnosti_verificirani_array.append(np.array(izracuni_podobnosti_verificirani).mean())
    izracuni_podobnosti_zavrnjeni_array.append(np.array(izracuni_podobnosti_zavrnjeni).mean())

    oznake = np.concatenate([np.ones(len(izracuni_podobnosti_verificirani)),
                             np.zeros(len(izracuni_podobnosti_zavrnjeni))])
    ocene = np.concatenate([izracuni_podobnosti_verificirani, izracuni_podobnosti_zavrnjeni])

    fpr, tpr, pragi = roc_curve(oznake, ocene)
    frr = 1 - tpr
    indeks_eer = np.argmin(np.abs(fpr - frr))
    eer = fpr[indeks_eer]
    eer_rezultati.append((eer))
    prag_eer = pragi[indeks_eer]


print("Povprečje in std za EER za 5 skupin, vsaka z 20 oseb ")
print("Povprečje verificirani:", np.array(izracuni_podobnosti_verificirani_array).mean())
print("Povprečje zavrnjeni:",   np.array(izracuni_podobnosti_zavrnjeni_array).mean())
print(f"Standardna deviacija EER: {np.array(eer_rezultati).std():.4f}")
