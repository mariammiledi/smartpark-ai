# SmartPark AI — Commandes de démonstration

Suivi de projet — 4 décembre 2026 — Mariam Miledi

Toutes les commandes s'exécutent **dans le dossier `smartpark_ai`**.
Au premier lancement du terminal (PowerShell), se placer dans le dossier :

```powershell
cd "C:\Users\Miledi\Documents\Qoder\2026-12-03\64e985d1\smartpark_ai"
```

Vérifier qu'on est au bon endroit : `ls` doit montrer `demo.py`, `configs`, `data`, `results`…

---

## 0. Avant de commencer (une seule fois)

**Vérifier Python :**

```bash
python --version
```

Résultat attendu : `Python 3.10` ou plus.

**Installer les dépendances (si ce n'est pas déjà fait) :**

```bash
pip install -r requirements.txt
```

> Le modèle `yolov8n-seg.pt` est déjà dans le dossier : pas besoin d'Internet pour la démo.
> Le premier lancement est plus lent (~10 s), les suivants ~3 s par image.

---

## 1. Scène principale : caméra cam1 → 2 places libres sur 20

```bash
python demo.py --source data/cam1.png
```

Résultat attendu :

```
Config : configs/cam1_slots.json (20 places) | modele : yolov8n-seg
Places libres    : 2/20
Places occupees  : 18
Taux d'occupation: 90.0%
Vehicules detectes: 19
Image annotee : results\cam1_annotated.jpg
```

Afficher l'image :

```bash
python -c "import os; os.startfile(os.path.abspath('results/cam1_annotated.jpg'))"
```

À montrer : places vertes = libres, rouges = occupées, panneau « Libres : 2/20 ».


---

## 3. Cas du cahier des charges : `parking4.png`

```bash
python demo.py --config configs/parking4_slots.json --source data/parking4.png --conf 0.3
```

Résultat attendu :

```
Places libres    : 2/12
Taux d'occupation: 83.3%
ALERTE stationnement sur 2 places : S05 et S06
```

Afficher l'image complète :

```bash
python -c "import os; os.startfile(os.path.abspath('results/parking4_annotated.jpg'))"
```

Puis les zooms (un par cas du CDC) :

```bash
python -c "import os; os.startfile(os.path.abspath('results/cas_double.jpg'))"
python -c "import os; os.startfile(os.path.abspath('results/cas_van.jpg'))"
python -c "import os; os.startfile(os.path.abspath('results/cas_allee.jpg'))"
```

À dire au professeur :
- `cas_double.jpg` : berline à cheval sur 2 places → alerte.
- `cas_van.jpg` : van (grand véhicule) → occupé mais **pas** d'alerte.
- `cas_allee.jpg` : piéton + chariot + cône orange ignorés, allée sans places.

---

## 4. Scène occlusion + camion + moto : `parking5.png`

```bash
python demo.py --config configs/parking5_slots.json --source data/parking5.png --conf 0.3
```

Résultat attendu :

```
Places libres    : 0/7
Taux d'occupation: 100.0%
```

(pas de ligne ALERTE)

Afficher :

```bash
python -c "import os; os.startfile(os.path.abspath('results/parking5_annotated.jpg'))"
python -c "import os; os.startfile(os.path.abspath('results/cas_occlusion.jpg'))"
python -c "import os; os.startfile(os.path.abspath('results/cas_moto.jpg'))"
```

À dire : la berline à moitié cachée derrière le camion est quand même détectée ;
le camion n'est pas alerté ; la moto est comptée dans sa place.

---

## 5. Scène zone réservée PMR : `parking6.png`

```bash
python demo.py --config configs/parking6_slots.json --source data/parking6.png --conf 0.3
```

Résultat attendu :

```
Places libres    : 2/8
Taux d'occupation: 75.0%
```

Le panneau de l'image affiche aussi `PMR libre : 1/1` (place handicapé en bleu).

Afficher :

```bash
python -c "import os; os.startfile(os.path.abspath('results/parking6_annotated.jpg'))"
python -c "import os; os.startfile(os.path.abspath('results/cas_pmr.jpg'))"
```

---

## 6. Vidéo : filtrage temporel (anti-clignotement)

```bash
python demo.py --source data/cam1.mp4 --stride 15
```

Durée : environ 30 secondes (8 images traitées sur 120).

Résultat attendu :

```
Frames traitees : 8 | FPS moyen : ...
Video annotee : results\cam1_annotated.mp4
```

Lire la vidéo :

```bash
python -c "import os; os.startfile(os.path.abspath('results/cam1_annotated.mp4'))"
```

À dire : un changement d'état n'est validé qu'après 5 images consécutives identiques
(évite le clignotement des places).

---

## 7. API + Swagger (optionnel mais très apprécié)

**1) Lancer le serveur** (laisser ce terminal ouvert pendant la démo) :

```bash
python -m uvicorn api.main:app --reload
```

Résultat attendu : `Uvicorn running on http://127.0.0.1:8000`

**2) Ouvrir dans le navigateur :**

```
http://127.0.0.1:8000/docs
```

**3) Tester le point de santé** : `GET /health` → « Try it out » → « Execute »
→ réponse : `{"status":"ok","camera_id":"cam1","model":"yolov8n-seg","slots":20}`

**4) Envoyer une image** : `POST /vision/frame` → « Try it out » →
choisir le fichier `data/cam1.png` → « Execute »
→ la réponse contient `"annotated_url": "/static/annotated_....jpg"`

**5) Voir l'image annotée** : ouvrir dans le navigateur
`http://127.0.0.1:8000/static/annotated_....jpg` (remplacer par le nom reçu).
Alternative en ligne de commande (autre terminal) :

```bash
curl -X POST http://127.0.0.1:8000/vision/frame -F "file=@data/cam1.png"
```

**6) Disponibilité** : `GET /parkings/cam1/availability` → « Execute »
→ `{"total":20,"free":2,...}`

> ⚠️ Faire le POST (étape 4) **avant** la disponibilité, sinon réponse 404.

**7) Historique** :
- `GET /history?limit=20` → liste des dernières analyses
- `GET /history/stats` → `day`, `detections`, `avg_occupancy_rate`, `avg_free`

**8) Arrêter le serveur** : `Ctrl + C` dans le terminal uvicorn.

---

## 8. (Option) Changer de site : photo réelle `parking3.jpg`

```bash
python demo.py --config configs/parking3_slots.json --source data/parking3.jpg --conf 0.3
```

Résultat : `5/33 libres` mais des alertes **fausses** (S29–S30) dues à la perspective
très diagonale des rangées.

À dire : c'est exactement la limite documentée → il faut un fine-tuning (PKLot) ou
un ajustement manuel des places (`tools/slot_picker.py`) pour un nouveau site.
Photo : Tel Aviv, par Dolev, Wikimedia Commons, licence CC BY-SA 3.0.

---

## 9. Ouvrir le dossier des résultats

```bash
python -c "import os; os.startfile(os.path.abspath('results'))"
```

---

## Récapitulatif des chiffres attendus

| Démo | Commande (résumé) | Libres | Occupation | Alerte |
|---|---|---|---|---|
| cam1 | `demo.py --source data/cam1.png` | 2/20 | 90 % | — |
| cam1_double | `--config configs/cam1_double.json` | 2/21 | 90,5 % | S16–S17 |
| parking4 | `--config configs/parking4_slots.json --conf 0.3` | 2/12 | 83 % | S05–S06 |
| parking5 | `--config configs/parking5_slots.json --conf 0.3` | 0/7 | 100 % | — |
| parking6 | `--config configs/parking6_slots.json --conf 0.3` | 2/8 | 75 % | PMR 1/1 |
| parking3 | `--config configs/parking3_slots.json` | 5/33 | 85 % | S29–S30 (faux, limite) |

---

## En cas de problème

| Message | Solution |
|---|---|
| `Source introuvable` | Tu n'es pas dans le dossier `smartpark_ai`. Fais `cd` vers lui. |
| `No module named ...` | `pip install -r requirements.txt` |
| Le port 8000 est occupé | `python -m uvicorn api.main:app --port 8001` puis `http://127.0.0.1:8001/docs` |
| L'image ne s'ouvre pas | Ouvre `results/` dans l'Explorateur et double-clique le fichier |
| Réponse 404 sur availability | Faire d'abord `POST /vision/frame` |
