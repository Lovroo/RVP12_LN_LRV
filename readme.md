# SBVPI – Sclera biometrika: kratek README

### Navodila
Kako priti do rezultatov spodaj in kako pognati datoteke?
1. Vse datoteke so v mapi SqueezeNet. 
2. Prvo je treba naučiti model. Za to, potrebujemo dodati mapo sbvpi v mapo SqueezeNet. Lahko pa seveda uporabimo že naučene modele  v .pkl datotekah.  
3. Nato se požene datoteka za učenje določenega modela - refactoredSqueezeNetBrezSegmentacija(_1_1).py, ResNet34BrezSegmentacije.py ali ScleraNetBrezSegmentacije.py
4. Za izračun EER se požene datoteka eval_prva(_1_1).py, eval_prva_ResNet34.py ali eval_prva_ScleraNet.py
5. Za končni izračun standardne deviacije se pa še požene datoteka evalvacija_std(_1_1).py, evalvacija_std_resnet.py ali pa evalvacija_std_scleranet.py

Opombe:
- Kjer ni zapisano 1_1, pomeni da je uporabljena verzija SqueezeNeta 1.0
- Izhodne datoteke učenja modelov, so v direktoriju exts

## Rezultati
Legenda: ValAcc (%), Epochs, EER, Prag@EER, Verificirani mean±std, Zavrnjeni mean±std, Std(EER)

| Model          | Validacijska točnost | Epochi |  EER   | Prag@EER | Std EER |
|----------------|:--------------------:|:------:|:------:|:--------:|:-------:|
| SqueezeNet 1.0 |        89.86%        |   60   | 0.1871 |  0.9500  | 0.0159  |
| SqueezeNet 1.1 |        88.35%        |   60   | 0.1793 |  0.9541  | 0.0132  
| ScleraNet      |        68.91%        |   70   | 0.2306 |  0.9406  | 0.0138  
| ResNet‑34       |        98.18%        |   55   | 0.3057 |  0.9972  | 0.0246  

### Opombe
- ScleraNet mi ni uspelo bolje natrenirati, če sem treniral dlje, je mojemu računalniku zmanjkalo spomina.
- Std(EER) je izračunan čez 5 skupin
