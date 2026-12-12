# Rapport — SmartPark AI (module de vision)

> Squelette à adapter. Les chiffres sont mesurés sur la démonstration fournie.

## 1. Contexte et objectif

SmartPark AI est un module de vision par ordinateur destiné à enrichir une application
existante de gestion et de réservation de parkings. Objectif : détecter automatiquement
l'état de chaque place (libre / occupée) à partir d'une image ou d'un flux vidéo, compter
les places libres, calculer le taux d'occupation et transmettre le résultat à
l'application via une API.

## 2. Périmètre retenu

- Une caméra fixe, places prédéfinies une seule fois par caméra (polygones en JSON).
- **Stratégie B** du CDC : détection des véhicules par YOLO puis intersection avec les
  places (IoU), au lieu d'un classifieur binaire par place (stratégie A).
- Le prototype est autonome : l'application SmartPark existante n'étant pas accessible,
  l'intégration est simulée par une API FastAPI documentée (`/docs`), avec le schéma
  d'échange que le backend pourra consommer.

## 3. Données

- Démontration : une scène de parking (image 1792×1024) et une courte vidéo dérivée.
- Dataset cible : PKLot (12 416 images, ~695 900 places annotées, 3 parkings, conditions
  ensoleillées/pluvieuses/nuageuses). Non utilisé pour l'entraînement dans ce prototype
  (temps limité) : le modèle YOLOv8n-Seg pré-entraîné sur COCO est utilisé tel quel.
- À documenter dans la version finale : conversion des annotations PKLot (rectangles de
  places occupées) en boîtes/masques de véhicules, découpage train/val/test, statistiques.

## 4. Méthode

1. **Détection** : YOLOv8n-Seg (COCO), classes `car`, `truck`, `bus`, `motorcycle`,
   confiance ≥ 0.35. NMS class-agnostique + dédoublonnage IoU (> 0.55) pour éviter qu'un
   même véhicule soit détecté deux fois sous deux classes.
2. **État des places** (stratégie B) : pour chaque véhicule, recouvrement avec chaque
   place prédéfinie (polygone) — IoU et taux de recouvrement. Occupée si `IoU ≥ 0.30` ou
   `recouvrement ≥ 50 %` de la place.
3. **Stationnement incorrect (§6.3)** : si un même véhicule recouvre ≥ 35 % de deux
   places → les deux sont occupées + alerte. Pas d'alerte pour `truck`/`bus` (tolérance
   grande taille, §7.4).
4. **Stabilité temporelle (§7.2)** : un changement d'état doit être confirmé sur 5
   frames consécutives ; état `transition` entre-temps.
5. **Indicateurs** : nombre de places libres/occupées, taux d'occupation, temps
   d'inférence, liste des alertes.

Justification des seuils (mesures sur la scène) :

- Boîtes englobantes seules : recouvrement naturel d'une place voisine jusqu'à ~30 %
  sur les rangées obliques → d'où l'usage des **masques de segmentation**.
- Seuil double stationnement 20–25 % (CDC) : trop bas pour cette scène (faux positifs à
  29 %) → réglé à 35 %, tout en restant loin du cas réel mesuré (~50 % par place).

## 5. Architecture et API

- `smartpark_vision/detector.py` : détection, IoU, alertes, filtre temporel, rendu.
- `tools/auto_slots.py` : génération des places (rangées, inclinaison, places vides).
- `tools/slot_picker.py` : édition manuelle des places (JSON).
- `demo.py` : traitement image/vidéo → fichiers annotés + JSON + statistiques.
- `api/main.py` : FastAPI + SQLite.

| Endpoint | Rôle |
|---|---|
| `GET /health` | état du service, caméra, modèle, nombre de places |
| `POST /vision/frame` | image → statut des places + image annotée + historique |
| `GET /parkings/{id}/availability` | dernier état connu |
| `GET /history` / `GET /history/stats` | historique et moyennes d'occupation |

Exemple de statut retourné :

```json
{
  "camera_id": "cam1", "total": 20, "free": 2, "occupied": 18,
  "occupancy_rate": 0.9, "vehicles_detected": 19,
  "double_parking": [],
  "slots": [{"id": 1, "label": "S01", "state": "occupied", "iou": 0.62,
             "coverage": 0.71, "vehicle_class": "car"}]
}
```

## 6. Résultats

| Indicateur | Valeur |
|---|---|
| Places configurées | 20 (18 occupées, 2 libres) |
| Taux d'occupation | 90,0 % |
| Véhicules détectés | 19 (18 voitures + 1 faux positif isolé) |
| Temps d'inférence (CPU) | ~280 ms/image (régime établi) |
| Débit vidéo | ~2,7 images/s (lecture + écriture incluses) |
| Faux positifs double stationnement (scène normale) | 0 |
| Scénario test (place coupée en deux) | alerte S16–S17, 19/21 occupées |

Illustrations : `results/cam1_annotated.jpg`, `results/cam1_double_annotated.jpg`,
`results/cam1_annotated.mp4`.

## 7. Cas particuliers du CDC (§7)

| Cas | Statut |
|---|---|
| Ombre / objet non-véhicule | Traité par construction (détection sémantique, pas de soustraction de fond) |
| Véhicules collés | NMS class-agnostique + dédoublonnage ; segmentation pour séparer les formes |
| Flickering | Filtre temporel 5 frames + état `transition` |
| Véhicule sur 2 places | Règle d'alerte démontrée (§6.3) |
| Grande taille (van/camion) | Exception d'alerte pour `truck`/`bus` |
| Occlusion partielle | Détectée même à ~50 % cachée (berline derrière le camion, `data/parking5.png`) |
| Multi-caméras | Non implémenté (config prévue par `camera_id`) |
| Zones réservées | Place PMR `type: "reserved"` : compteur `reserved_free` + couleur bleue |
| Changement de site | Fine-tuning PKLot + quelques images locales (perspective) |

Plusieurs cas sont reproduits dans une même image de validation (`data/parking4.png`,
image de synthèse générée pour la démo) ; commande :

```bash
python demo.py --config configs/parking4_slots.json --source data/parking4.png --out results --conf 0.3
```

→ 2 libres / 12, alerte S05–S06 uniquement. Zooms : `results/cas_double.jpg`
(berline à cheval sur deux places), `results/cas_van.jpg` (van occupé sans alerte),
`results/cas_allee.jpg` (piéton, chariot et cône ignorés ; places vides conservées).

Deux scènes dédiées complètent ces cas :

```bash
python demo.py --config configs/parking5_slots.json --source data/parking5.png --out results --conf 0.3
python demo.py --config configs/parking6_slots.json --source data/parking6.png --out results --conf 0.3
```

- `data/parking5.png` (occlusion + gros véhicules + moto) → 0 libre / 7, aucune alerte :
  berline à demi cachée détectée (S01), camion non alerté, moto comptée occupée
  (règle : détection majoritairement dans la place). Zooms : `results/cas_occlusion.jpg`,
  `results/cas_moto.jpg`.
- `data/parking6.png` (zone réservée) → 2 libres / 8, `PMR libre : 1/1`, place handicapé
  vide dessinée en bleu. Zoom : `results/cas_pmr.jpg`.

## 8. Limites et perspectives

- Fine-tuning sur PKLot et évaluation (précision, rappel, mAP50, matrice de confusion).
- Suivi multi-objets (SORT/DeepSORT) pour l'historique entrées/sorties.
- Migration SQLite → PostgreSQL, intégration réelle à l'application (réservation,
  carte Google Maps).
- Comparaison quantitative avec la baseline « comptage de pixels » (`../parking_counter/`).

## 9. Démonstration (5 minutes)

1. `python demo.py --source data/cam1.png` → 2 libres / 20, 90 %.
2. `python demo.py --source data/cam1.png --config configs/cam1_double.json` → alerte
   S16–S17.
3. `python demo.py --config configs/parking4_slots.json --source data/parking4.png --conf 0.3`
   → cas du CDC : alerte S05–S06, van, piéton/cône, ombres.
4. `python demo.py --config configs/parking5_slots.json --source data/parking5.png --conf 0.3`
   → occlusion (berline derrière le camion), camion sans alerte, moto comptée.
5. `python demo.py --config configs/parking6_slots.json --source data/parking6.png --conf 0.3`
   → zone réservée PMR libre (compteur dédié, couleur bleue).
6. `python demo.py --source data/cam1.mp4 --stride 15` → vidéo annotée + filtrage temporel.
7. `uvicorn api.main:app --reload` → `/docs`, `POST /vision/frame`, `/history/stats`.
