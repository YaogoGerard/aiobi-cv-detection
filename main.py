import os
from collections import Counter

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Rectangle
from ultralytics import YOLO

# Installation et preparation
# Vérification de la presence du GPU

if torch.cuda.is_available():
    gpu = f"GPU disponible {torch.cuda.get_device_name(0)}"
else:
    gpu = "Pas de GPU"

print(gpu)
print(f"OpenCV : {cv2.__version__}")
print("Tout est prêt ! 🚀")

# Charger une image de rue
nom_fichier = "vietnam_motor.png"
print(f"Chargement de l'image locale : {nom_fichier} ...")
image = cv2.imread(nom_fichier)

if image is None:
    print("Impossible de charger l'image")
else:
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w = image.shape[:2]

# Détection en une ligne de code
modele = YOLO("yolov8n.pt")  # chargement du model(nano)
print("Modèle YOLOv8 chargé ! ✅")
print(f"Ce modèle peut reconnaître {len(modele.names)} types d'objets.")
print(f"Exemples : {', '.join(list(modele.names.values())[:10])}...")

resultats = modele(nom_fichier)
image_annotee = resultats[0].plot()
image_annotee_rgb = cv2.cvtColor(image_annotee, cv2.COLOR_BGR2RGB)

# Comprendre les résultats
detections = resultats[0]
for i, box in enumerate(detections.boxes):
    classe_id = int(box.cls[0])
    nom_objet = modele.names[classe_id]
    confiance = float(box.conf[0])
    coords = box.xyxy[0].cpu().numpy().astype(int)
    print(
        f"{i + 1:>3} | {nom_objet:<15} | {confiance:>9.1%} | ({coords[0]}, {coords[1]}, {coords[2]}, {coords[3]})"
    )
print(f"\nTotal : {len(detections.boxes)} objets détectés")
# gardons les elements qui nous interessent

VEHICULES = {
    "motorcycle": {"nom": "Moto", "couleur": (255, 165, 0)},  # Orange
    "car": {"nom": "Voiture", "couleur": (0, 200, 220)},  # Cyan
    "bicycle": {"nom": "Vélo", "couleur": (0, 220, 100)},  # Vert
    "bus": {"nom": "Bus", "couleur": (220, 50, 50)},  # Rouge
    "truck": {"nom": "Camion", "couleur": (180, 100, 255)},  # Violet
}

compteur = Counter()
vehicules_detectes = []
for box in detections.boxes:
    classe_id = int(box.cls[0])
    nom_en = modele.names[classe_id]
    confiance = float(box.conf[0])
    coords = box.xyxy[0].cpu().numpy().astype(int)

    if nom_en in VEHICULES:
        info = VEHICULES[nom_en]
        compteur[info["nom"]] += 1
        vehicules_detectes.append(
            {
                "nom": info["nom"],
                "nom_en": nom_en,
                "couleur": info["couleur"],
                "confiance": confiance,
                "coords": coords,
            }
        )
print("=" * 40)
print("  COMPTAGE DES VÉHICULES")
print("=" * 40)
for nom, count in compteur.most_common():
    emoji = {
        "Moto": "🏍️",
        "Voiture": "🚗",
        "Vélo": "🚲",
        "Bus": "🚌",
        "Camion": "🚛",
    }.get(nom, "🚘")
    print(f"  {emoji} {nom:10s} : {count}")
print("=" * 40)
print(f"  TOTAL      : {sum(compteur.values())} véhicules")
print("=" * 40)

image_custom = image_rgb.copy()

for v in vehicules_detectes:
    x1, y1, x2, y2 = v["coords"]
    couleur = v["couleur"]
    label = f"{v['nom']} {v['confiance']:.0%}"
    # Dessiner le rectangle
    cv2.rectangle(image_custom, (x1, y1), (x2, y2), couleur, 3)

    # Fond du texte
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(image_custom, (x1, y1 - th - 10), (x1 + tw + 5, y1), couleur, -1)
    cv2.putText(
        image_custom,
        label,
        (x1 + 3, y1 - 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 0, 0),
        2,
    )

# Ajouter le résumé en haut de l'image
resume = " | ".join([f"{nom}: {count}" for nom, count in compteur.most_common()])
cv2.rectangle(image_custom, (0, 0), (len(resume) * 13 + 20, 35), (0, 0, 0), -1)
cv2.putText(
    image_custom, resume, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
)

plt.figure(figsize=(14, 8))
plt.imshow(image_custom)
plt.title("Détection personnalisée : chaque type de véhicule a sa couleur")
plt.axis("off")
plt.show()

# legend
print("Légende :")
for nom_en, info in VEHICULES.items():
    r, g, b = info["couleur"]
    print(f"  ■ {info['nom']:10s} = RGB({r}, {g}, {b})")


# Analyser plusieurs images
# Liste d'images locales à comparer
images_test = {
    "vietnam_motor.png": "Scène Moto Vietnam",
    "scene_vietnam.png": "Scène Circuit Vietnam",
}
resultats_comparaison = {}
fig, axes = plt.subplots(1, len(images_test), figsize=(8 * len(images_test), 7))
if len(images_test) == 1:
    axes = [axes]

for ax, (fichier, label) in zip(axes, images_test.items()):
    if not os.path.exists(fichier):
        print(f"⚠️ {fichier} non trouvé, ignoré.")
        continue

    # Détection
    res = modele(fichier, verbose=False)
    img_annotee = cv2.cvtColor(res[0].plot(), cv2.COLOR_BGR2RGB)

    # Compter les véhicules
    c = Counter()
    for box in res[0].boxes:
        nom_en = modele.names[int(box.cls[0])]
        if nom_en in VEHICULES:
            c[VEHICULES[nom_en]["nom"]] += 1

    resultats_comparaison[label] = c

    # Afficher
    ax.imshow(img_annotee)
    resume = ", ".join([f"{n}: {v}" for n, v in c.most_common()])
    ax.set_title(f"{label}\n{resume if resume else 'Aucun véhicule'}", fontsize=12)
    ax.axis("off")

plt.tight_layout()
plt.show()


# Graphique comparatif
if len(resultats_comparaison) > 0:
    # Préparer les données
    tous_types = sorted(set().union(*[set(c.keys()) for c in resultats_comparaison.values()]))
    x = np.arange(len(tous_types))
    largeur = 0.35
    couleurs_barres = ['#F59E0B', '#06B6D4', '#10B981', '#EF4444', '#A855F7']

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor('#1a1a2e')
    ax.set_facecolor('#1a1a2e')

    for i, (label, c) in enumerate(resultats_comparaison.items()):
        valeurs = [c.get(t, 0) for t in tous_types]
        offset = (i - len(resultats_comparaison)/2 + 0.5) * largeur
        bars = ax.bar(x + offset, valeurs, largeur, label=label,
                      color=couleurs_barres[i % len(couleurs_barres)], edgecolor='white', linewidth=0.5)
        for bar, val in zip(bars, valeurs):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                        str(val), ha='center', va='bottom', color='white', fontsize=12, fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels(tous_types, fontsize=12, color='white')
    ax.set_ylabel('Nombre détecté', fontsize=12, color='white')
    ax.set_title('Comparaison des véhicules détectés', fontsize=14, color='white', fontweight='bold')
    ax.tick_params(colors='white')
    ax.legend(fontsize=10, facecolor='#2a2a4e', edgecolor='white', labelcolor='white')
    ax.spines['bottom'].set_color('white')
    ax.spines['left'].set_color('white')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.show()
else:
    print("Pas assez de données pour comparer.")

# Mon tour ! Testez avec ma propre photo

ma_photo="my_image.png"

# detections
mes_resultats = modele(ma_photo)

# Compter les véhicules
mon_compteur = Counter()
mes_vehicules = []

for box in mes_resultats[0].boxes:
    classe_id = int(box.cls[0])
    nom_en = modele.names[classe_id]
    confiance = float(box.conf[0])
    coords = box.xyxy[0].cpu().numpy().astype(int)

    if nom_en in VEHICULES:
        info = VEHICULES[nom_en]
        mon_compteur[info['nom']] += 1
        mes_vehicules.append({
            'nom': info['nom'],
            'couleur': info['couleur'],
            'confiance': confiance,
            'coords': coords
        })
        # Annoter l'image
        mon_image = cv2.cvtColor(cv2.imread(ma_photo), cv2.COLOR_BGR2RGB).copy()

        for v in mes_vehicules:
            x1, y1, x2, y2 = v['coords']
            cv2.rectangle(mon_image, (x1, y1), (x2, y2), v['couleur'], 3)
            label = f"{v['nom']} {v['confiance']:.0%}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(mon_image, (x1, y1 - th - 10), (x1 + tw + 5, y1), v['couleur'], -1)
            cv2.putText(mon_image, label, (x1 + 3, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        # Afficher le résultat
plt.figure(figsize=(14, 9))
plt.imshow(mon_image)
plt.title("Vos résultats ! 🎉", fontsize=16)
plt.axis('off')
plt.show()

# Rapport
print("\n" + "=" * 40)
print("  VOS RÉSULTATS")
print("=" * 40)
for nom, count in mon_compteur.most_common():
    emoji = {'Moto': '🏍️', 'Voiture': '🚗', 'Vélo': '🚲', 'Bus': '🚌', 'Camion': '🚛'}.get(nom, '🚘')
    print(f"  {emoji} {nom:10s} : {count}")
print(f"  {'':10s}   -----")
print(f"  TOTAL      : {sum(mon_compteur.values())} véhicules")
print("=" * 40)

# On utilise l'image d'exemple
image_src = cv2.cvtColor(cv2.imread(nom_fichier), cv2.COLOR_BGR2RGB)

if len(vehicules_detectes) > 0:
    nb_afficher = min(8, len(vehicules_detectes))
    cols = min(4, nb_afficher)
    rows = (nb_afficher + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    if rows == 1 and cols == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    for i in range(nb_afficher):
        v = vehicules_detectes[i]
        x1, y1, x2, y2 = v['coords']
        crop = image_src[y1:y2, x1:x2]
        axes[i].imshow(crop)
        axes[i].set_title(f"{v['nom']} ({v['confiance']:.0%})", fontsize=11)
        axes[i].axis('off')

    # Cacher les axes vides
    for j in range(nb_afficher, len(axes)):
        axes[j].axis('off')

    plt.suptitle("Chaque véhicule isolé automatiquement", fontsize=14)
    plt.tight_layout()
    plt.show()
else:
    print("Aucun véhicule détecté dans cette image.")


# Idée : compter les véhicules de chaque côté de la route

image_zones = image_rgb.copy()
milieu = w // 2

gauche = Counter()
droite = Counter()

for v in vehicules_detectes:
    x1, y1, x2, y2 = v['coords']
    centre_x = (x1 + x2) // 2
    if centre_x < milieu:
        gauche[v['nom']] += 1
    else:
        droite[v['nom']] += 1

# Dessiner la ligne de séparation
cv2.line(image_zones, (milieu, 0), (milieu, h), (255, 255, 0), 3)
cv2.putText(image_zones, "GAUCHE", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 0), 3)
cv2.putText(image_zones, "DROITE", (milieu + 20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 0), 3)

plt.figure(figsize=(14, 8))
plt.imshow(image_zones)
plt.title("Analyse par zone : comptage gauche vs droite")
plt.axis('off')
plt.show()

print(f"GAUCHE : {dict(gauche) if gauche else 'aucun véhicule'}")
print(f"DROITE : {dict(droite) if droite else 'aucun véhicule'}")
print(f"\n→ Application : comptage de trafic par voie à un carrefour de Ouaga !")

# Créer 4 "frames" en zoomant progressivement
fig, axes = plt.subplots(1, 4, figsize=(20, 4))

zooms = [
    (0, 0, w, h),
    (w//8, h//8, 7*w//8, 7*h//8),
    (w//4, h//4, 3*w//4, 3*h//4),
    (3*w//8, 3*h//8, 5*w//8, 5*h//8),
]

for ax, (x1, y1, x2, y2) in zip(axes, zooms):
    crop = image_rgb[y1:y2, x1:x2]
    # Sauvegarder temporairement pour YOLO
    cv2.imwrite("temp_zoom.jpg", cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
    res = modele("temp_zoom.jpg", verbose=False)
    annotee = cv2.cvtColor(res[0].plot(), cv2.COLOR_BGR2RGB)
    nb = len(res[0].boxes)
    ax.imshow(annotee)
    ax.set_title(f"{nb} objets", fontsize=11)
    ax.axis('off')

plt.suptitle("Détection à différents niveaux de zoom", fontsize=14)
plt.tight_layout()
plt.show()

os.remove("temp_zoom.jpg")
print("Le même modèle fonctionne à n'importe quel niveau de zoom !")
print("Et en vidéo : il traite chaque image une par une, plusieurs fois par seconde.")