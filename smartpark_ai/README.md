# SmartPark AI — Module de vision (MVP démontrable)

Détection automatique de l'occupation des places de parking à partir d'une image ou
d'une vidéo : YOLOv8 **détecte et segmente** les véhicules, puis chaque place prédéfinie
est classée **libre / occupée** par calcul d'IoU (stratégie B du cahier des charges).
Le module expose une API FastAPI et conserve un historique des détections.

## Architecture

```
smartpark_ai/
├── configs/cam1_slots.json      # 20 places (18 voitures + 2 vides) - caméra 1
├── configs/cam1_double.json     # même scène + scénario "véhicule sur 2 places"
├── data/cam1.png, cam1.mp4      # image et vidéo de démonstration
├── smartpark_vision/
│   └── detector.py              # YOLO-seg + IoU + double stationnement + filtrage temporel
├── tools/
│   ├── auto_slots.py            # génère les places à partir des véhicules détectés
│   └── slot_picker.py           # ajuste les places à la souris (éditeur JSON)
├── demo.py                      # image ou vidéo -> fichiers annotés + JSON + stats
├── api/main.py                  # API FastAPI + historique SQLite
└── results/                     # sorties (images/vidéos annotées, JSON, historique.db)
```

## Correspondance avec le cahier des charges

| Exigence CDC | Implémentation |
|---|---|
| §2.1 Acquérir images/vidéos | `demo.py --source` : image ou vidéo (`cv2.VideoCapture`) |
| §6.1 Détection véhicules (YOLO) | `ParkingDetector.detect` — YOLOv8-seg COCO (car/truck/bus/motorcycle) |
| §6.2 Stratégie B (IoU) | `analyze()` — recouvrement place (polygone) / véhicule (masque ou boîte) |
| §6.3 Véhicule sur 2 places | recouvrement ≥ `--double-ratio` sur ≥ 2 places → alerte |
| §2.1 Comptage + taux d'occupation | champs `free`, `occupied`, `occupancy_rate` du statut JSON |
| §2.1 Visualisation | places vertes/rouges, alerte orange, panneau compteur, contours véhicules |
| §7.2 Anti-flickering | `TemporalFilter` : confirmation sur N frames + état `transition` |
| §7.4 Taille des véhicules | pas d'alerte 2 places pour `truck`/`bus` |
| §2.1 API | FastAPI : `/vision/frame`, `/parkings/{id}/availability`, `/history`, `/history/stats` |
| §2.1 Historique / statistiques | table SQLite `detections` + moyennes d'occupation par jour |
| §7.3 Places réservées | champ `type` dans la config (règle métier à brancher) |
| §7.1 Doublons inter-classes | NMS class-agnostique + dédoublonnage IoU des détections |

Choix techniques notables (à expliquer dans le rapport) :

- **Segmentation** (`yolov8n-seg`) plutôt que boîtes seules : sur des rangées en
  perspective, les boîtes englobantes débordent sur les places voisines (mesuré jusqu'à
  30 % de recouvrement). Le masque réel du véhicule élimine ces faux positifs.
  Si un modèle de détection simple est utilisé, le code retombe automatiquement sur l'IoU
  des boîtes.
- **Règle d'occupation** : IoU ≥ 0.30 *ou* recouvrement ≥ 50 % de la place (un gros
  véhicule sur une petite place a un IoU faible mais est bien garé).
- **Règle double stationnement** : recouvrement ≥ 35 % sur au moins 2 places. Le seuil du
  CDC (20–25 %) provoquait des faux positifs sur cette scène (débordement naturel mesuré
  jusqu'à 29 % sur les rangées obliques) ; 35 % laisse une marge et reste très en dessous
  du cas réel (~50 % par place).

## Installation

```bash
cd smartpark_ai
pip install -r requirements.txt
```

Les modèles `yolov8n-seg.pt` (~7 Mo) sont téléchargés automatiquement au premier lancement.

## Utilisation

### 1. Configurer les places d'une caméra (déjà fait pour la démo)

```bash
python tools/auto_slots.py data/cam1.png configs/cam1_slots.json
python tools/slot_picker.py data/cam1.png configs/cam1_slots.json   # clic gauche / droit, q
```

`auto_slots.py` détecte les rangées, incline les places selon les lignes peintes et
insère les places vides situées entre deux voitures. `slot_picker.py` permet d'ajuster
(ajouter les places vides en bout de rangée, corriger une place).

### 2. Lancer la détection

```bash
python demo.py --source data/cam1.png                          # image  -> results/cam1_annotated.jpg
python demo.py --source data/cam1.mp4 --stride 15              # vidéo  -> results/cam1_annotated.mp4
python demo.py --source data/cam1.png --config configs/cam1_double.json   # scénario §6.3
```

Options : `--conf 0.35`, `--iou 0.3`, `--double-ratio 0.35`, `--temporal 5`
(frames de confirmation), `--stride N` (1 frame sur N).

### 3. API

```bash
uvicorn api.main:app --reload
```

- Documentation interactive : http://127.0.0.1:8000/docs
- `GET /health`
- `POST /vision/frame` — upload d'une image, renvoie le statut + image annotée
- `GET /parkings/{parking_id}/availability` — dernier état connu
- `GET /history?limit=20` et `GET /history/stats`

```bash
curl -X POST -F "file=@data/cam1.png" http://127.0.0.1:8000/vision/frame
```

## Résultats mesurés (CPU, image 1792×1024)

| Indicateur | Valeur |
|---|---|
| Places configurées | 20 (18 occupées, 2 libres) — scénario test : 21 |
| Taux d'occupation | 90,0 % |
| Véhicules détectés | 19 (18 voitures + 1 faux positif isolé, sans effet sur les places) |
| Temps d'inférence | ~280 ms/image en régime établi (~1,7 s au premier appel, échauffement) |
| Débit vidéo | ~2,7 images/s avec lecture/écriture (`--stride 15`) |
| Faux positifs « 2 places » sur scène normale | 0 |
| Alerte sur scénario test | oui (S16–S17), 19/21 occupées |
| Filtrage temporel | changement d'état confirmé après 5 frames |

## Limites et perspectives (rapport final)

- **Dataset / entraînement** : modèle YOLOv8n-Seg pré-entraîné sur COCO, sans fine-tuning.
  Le fine-tuning sur PKLot (annotations converties en boîtes/masques de voitures) et les
  métriques précision/rappel/mAP50 sont la prochaine étape. Le faux positif observé
  illustre l'intérêt du fine-tuning.
- **Comparaison des stratégies** : la méthode « comptage de pixels » du tutoriel CVZone
  (dossier `../parking_counter/`) sert de baseline ; à comparer dans le rapport.
- **Tracking** (SORT/DeepSORT) : non implémenté ; utile pour l'historique entrées/sorties.
- **Base de données** : SQLite pour le prototype ; migration PostgreSQL en production.
- **Multi-caméras** : prévu par la config (`camera_id`) ; **zones réservées** : champ
  `type: "reserved"` géré par le détecteur (compteur et couleur bleue dédiés).

## Note sur le scénario de test `cam1_double.json`

Une place de la démo a été volontairement coupée en deux : la voiture se retrouve à
cheval sur S16 et S17, ce qui déclenche l'alerte « stationnement sur 2 places » du §6.3.
C'est un scénario de démonstration de la règle, pas une erreur de configuration.

## Scénario de validation des cas du CDC (`data/parking4.png`)

Image de synthèse (générée pour la démo) qui regroupe plusieurs cas du §7 :

| Cas CDC | Visible sur | Fichier |
|---|---|---|
| Véhicule sur 2 places (§6.3) | berline à cheval sur S05–S06, polygones orange + barre d'alerte | `results/cas_double.jpg` |
| Grande taille (van) | van blanc occupé dans sa place, aucune alerte | `results/cas_van.jpg` |
| Objets non-véhicules | piéton + chariot dans l'allée et cône orange ignorés | `results/cas_allee.jpg` |
| Allée sans places | aucune place configurée dans l'allée → pas de faux comptage | `results/cas_allee.jpg` |
| Ombres | fortes ombres portées, aucun faux positif | tous |
| Places libres/occupées | 2 libres (dont une avec cône), 10 occupées | `results/parking4_annotated.jpg` |

Commande :

```bash
python demo.py --config configs/parking4_slots.json --source data/parking4.png --out results --conf 0.3
```

→ `Libres : 2/12 — 83 %`, alerte `S05–S06` uniquement. Le flickering (filtre temporel)
est couvert par la démo vidéo (`cam1.mp4`).

## Scénario occlusion + gros véhicules + moto (`data/parking5.png`)

Image de synthèse : camion qui masque à moitié une berline, moto garée dans sa place,
4 voitures alignées. Aucune place vide.

| Cas CDC | Visible sur | Fichier |
|---|---|---|
| Occlusion partielle (§7) | berline argentée à demi cachée par le camion, tout de même détectée (S01) | `results/cas_occlusion.jpg` |
| Grande taille (camion) | camion blanc occupé, aucune alerte « 2 places » | `results/parking5_annotated.jpg` |
| Petits véhicules (moto) | moto comptée occupée dans sa place (règle « détection majoritairement dans la place ») | `results/cas_moto.jpg` |

Commande :

```bash
python demo.py --config configs/parking5_slots.json --source data/parking5.png --out results --conf 0.3
```

→ `Libres : 0/7 — 100 %`, aucune alerte.

## Scénario zone réservée PMR (`data/parking6.png`)

Place handicapé peinture bleue + panneau, vide ; une autre place vide ; 6 voitures.

Commande :

```bash
python demo.py --config configs/parking6_slots.json --source data/parking6.png --out results --conf 0.3
```

→ `Libres : 2/8 — 75 %`, `PMR libre : 1/1` (place réservée dessinée en bleu, champ
`type: "reserved"` du JSON). Zoom : `results/cas_pmr.jpg`.
