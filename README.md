# SmartPark AI

Module de vision par ordinateur pour la gestion d'un parking : détection des véhicules
par segmentation (YOLOv8n-seg), décision libre/occupée place par place (IoU + couverture),
alerte de double stationnement, filtre temporel en vidéo, rendu annoté et API FastAPI.

Projet GI2 — Mariam Miledi.

## Contenu du dépôt

- `smartpark_ai/` — le prototype complet :
  - `smartpark_vision/detector.py` : cœur du pipeline (détection, décision, alerte, rendu)
  - `demo.py` : démonstration en ligne de commande (image ou vidéo)
  - `api/main.py` : API FastAPI + historique SQLite
  - `configs/` : places calibrées pour chaque scène (JSON)
  - `tools/` : génération (`auto_slots.py`) et édition (`slot_picker.py`) des places
  - `data/` et `results/` : images de démonstration et sorties annotées
  - `docs/Rapport_SmartPark_AI.docx` : rapport détaillé du projet
  - `presentation/SmartPark_AI_Soutenance.pptx` : support de soutenance (26 slides)
  - `COMMANDES_DEMO.md` : toutes les commandes de la démonstration
- `parking_counter/` — baseline « comptage de pixels » conservée pour comparaison.

## Lancer la démonstration

```bash
cd smartpark_ai
pip install -r requirements.txt
python demo.py --source data/cam1.png
```

Résultat attendu : 2 places libres sur 20, soit 90 % d'occupation, aucune alerte.

Autres scènes (cas du cahier des charges) :

```bash
python demo.py --config configs/parking4_slots.json --source data/parking4.png --conf 0.3
python demo.py --config configs/parking5_slots.json --source data/parking5.png --conf 0.3
python demo.py --config configs/parking6_slots.json --source data/parking6.png --conf 0.3
python demo.py --source data/cam1.mp4 --stride 15
```

API :

```bash
python -m uvicorn api.main:app --reload
```

Puis ouvrir http://127.0.0.1:8000/docs

## Résultats mesurés

| Scène | Places | Libres | Taux | Alerte |
|---|---|---|---|---|
| cam1 | 20 | 2 | 90,0 % | aucune |
| parking4 (cas du CDC) | 12 | 2 | 83,3 % | S05–S06 |
| parking5 (occlusion, moto) | 7 | 0 | 100 % | aucune |
| parking6 (PMR) | 8 | 2 | 75,0 % | PMR libre 1/1 |

Le modèle `yolov8n-seg.pt` n'est pas versionné : il est téléchargé automatiquement
par Ultralytics au premier lancement (connexion Internet requise une fois).
