import os
from collections import Counter

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Rectangle
from ultralytics import YOLO

# Vérification de la presence de GPU
if torch.cuda.is_available():
    print("Presence de GPU")
    gpu = torch.cuda.get_device_name()
    print(gpu)
else:
    print("Absence de GPU")

print("Let's Go")

# chargement du modele importer
modele = YOLO("yolov8n.pt")
print("Chargement du modele avec succès")

# importation de la photo
ma_photo = "my_image.png"

# gestion des  erreurs d'importation
if not os.path.exists(ma_photo):
    print("Erreur")
else:
    print(f"Importation de {ma_photo} en cours")

#Les vehicules concernés:
VEHICULES = {
    'motorcycle': {'nom': 'Moto', 'couleur': (255, 165, 0)},     # Orange
    'car':        {'nom': 'Voiture', 'couleur': (0, 200, 220)},   # Cyan
    'bicycle':    {'nom': 'Vélo', 'couleur': (0, 220, 100)},      # Vert
    'bus':        {'nom': 'Bus', 'couleur': (220, 50, 50)},       # Rouge
    'truck':      {'nom': 'Camion', 'couleur': (180, 100, 255)},  # Violet
}

resultat = modele(ma_photo)
mon_compteur = Counter()
mes_vehicules = []

for box in resultat[0].boxes:
    classe_id = int(box.cls[0])
    nom_en = modele.names[classe_id]
    confiance = float(box.conf[0])
    coords = box.xyxy[0].cpu().numpy().astype(int)
    if nom_en in VEHICULES:
        info = VEHICULES[nom_en]
        mon_compteur[info["nom"]] += 1
        mes_vehicules.append(
            {
                "nom": info["nom"],
                "nom_en": nom_en,
                "couleur": info["couleur"],
                "confiance": confiance,
                "coords": coords,
            }
        )

#Annotons l'image
mon_image=cv2.cvtColor(cv2.imread(ma_photo),cv2.COLOR_BGR2RGB)
for v in mes_vehicules:
    x1, y1, x2, y2 = v['coords']
    cv2.rectangle(mon_image, (x1, y1), (x2, y2), v['couleur'], 3)
    label = f"{v['nom']} {v['confiance']:.0%}"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(mon_image, (x1, y1 - th - 10), (x1 + tw + 5, y1), v['couleur'], -1)
    cv2.putText(mon_image, label, (x1 + 3, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

#affichons maintenant

plt.figure(figsize=(14,9))
plt.imshow(mon_image)
plt.axis('off')
plt.show()