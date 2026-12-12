# Détection et classification de déchets marins dans les images sous-marines

**Sujet 2 — Projet Vision par Ordinateur**

---

## 1. Introduction

Les déchets marins menacent la biodiversité et les activités côtières ; la majorité coule et
s'accumule sur les fonds sous-marins, hors de vue et mal quantifiée. La surveillance par
plongeurs est coûteuse et mal adaptée aux grandes profondeurs ou aux eaux turbides. Une
détection automatisée à partir d'images sous-marines permettrait de quantifier et localiser
cette pollution à grande échelle.

Cependant, les images sous-marines sont dégradées : absorption différente des couleurs avec la
profondeur (dominance bleu/vert), faible contraste, turbidité. **Question du projet :**
l'amélioration de l'image améliore-t-elle *vraiment* la détection automatique des déchets ?

Le travail comporte trois volets : (1) sélection d'un modèle de détection, (2) mise en œuvre de
deux prétraitements, (3) entraînement du même modèle sur trois jeux d'images (brut, méthode 1,
méthode 2).

## 2. Données

| | TrashCan 1.0 | Underwater Plastic Pollution |
|---|---|---|
| Source | Kaggle `mexwell/trashcan-1-0` | Kaggle `arnavs19/underwater-plastic-pollution-detection` |
| Format | COCO (`material_version`) | YOLO |
| Apport | déchets réels en mer profonde | déchets plastiques annotés |

Les deux jeux ont été fusionnés en un seul dataset YOLO à **7 classes de matière** :
`plastic, metal, fabric, fishing_gear, paper, rubber, other` (harmonisation : chaque classe
source est mappée vers la matière correspondante ; les classes animale/plante/rov de TrashCan
sont abandonnées et deviennent du fond, soit des négatifs pour le détecteur).

| Split | Images | Origine |
|---|---|---|
| train | 9 636 | TrashCan train + UPP train |
| val | 2 205 | TrashCan val + UPP valid |
| test | 501 | UPP test uniquement |

**Limites documentées :**
- le jeu de test ne contient que des images UPP : la généralisation à TrashCan n'est pas
  mesurée sur le test ;
- déséquilibre fort des classes (metal : 267 instances dans le test, vs plastic : 1 129) ;
- hétérogénéité des deux sources (qualité, taille, style d'annotation) ;
- certaines images sont très turbides ou mal éclairées, ce qui est justement le cas d'étude.

## 3. Prétraitements (cœur du projet)

Deux méthodes d'amélioration d'image, appliquées **sans changer la géométrie** (les labels sont
recopiés à l'identique) :

1. **CLAHE** (*Contrast Limited Adaptive Histogram Equalization*) sur le canal L de l'espace
   LAB (clipLimit = 3.0, grille 8×8) : augmente le contraste localement sans faire dériver les
   couleurs, adapté aux zones sombres/halo des images sous-marines.
2. **Balance des blancs** par hypothèse *gray-world* : les moyennes des trois canaux sont
   égalisées, ce qui corrige la dominante bleutée.

Justification : ce sont les deux méthodes classiques et rapides citées par le sujet ; elles
ciblent les deux défauts principaux (contraste faible, dominante de couleur). Une troisième
voie (égalisation d'histogramme globale) a été écartée car plus agressive et propice aux
artefacts.

![Montage brut / CLAHE / balance des blancs](results/preprocess_montage.jpg)
*Figure 1 — colonnes : brut | CLAHE | balance des blancs.*

## 4. Modèle de détection

**YOLOv8n** (Ultralytics, 3,1 M paramètres, 8,6 GFLOPs à 640 px).

Justification : architecture récente et état de l'art en détection temps réel, entraînée sur
COCO (transfert d'apprentissage), suffisamment légère pour être entraînable sur GPU Kaggle
(T4) en ~40 min par variante, et suffisamment puissante pour une preuve de concept. Le même
modèle, exactement identique, est entraîné dans les trois conditions.

## 5. Protocole expérimental

- **3 entraînements** : `raw`, `clahe`, `wb` — même modèle, mêmes hyperparamètres ;
- 30 époques, image 640, batch 16, patience 20 ;
- **seed fixe à 0** dans les trois cas → la comparaison est honnête (même initialisation,
  même ordre des données) ;
- **data augmentation** : celle par défaut de YOLO (mosaic, flip horizontal, HSV), appliquée
  uniquement sur le train ;
- évaluation sur le **même jeu de test** (501 images) : mAP50, mAP50-95, precision, recall,
  et mAP50 par classe ;
- tout est exécutable de bout en bout dans un notebook Kaggle auto-suffisant (les scripts
  `src/*.py` sont écrits par des cellules `%%writefile`).

## 6. Résultats

### 6.1 Résultat global (jeu de test)

| variante | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|
| **brut** | 0.6745 | 0.4261 | **0.7013** | 0.6214 |
| **CLAHE** | **0.6756** | **0.4325** | 0.6516 | **0.6393** |
| **balance des blancs** | 0.6550 | 0.4133 | 0.6538 | 0.6179 |

![Comparaison](results/comparison.png)
*Figure 2 — gauche : les 4 métriques sur le jeu de test ; droite : courbes d'apprentissage (val).*

### 6.2 mAP50 par classe

| classe | brut | CLAHE | balance des blancs |
|---|---|---|---|
| plastic | 0.7847 | 0.7615 | **0.7870** |
| metal | 0.2822 | 0.2846 | **0.3764** |
| fabric | **0.7327** | 0.6879 | 0.6401 |
| fishing_gear | 0.7436 | **0.7965** | 0.7034 |
| paper | **0.6830** | 0.6668 | 0.6268 |
| rubber | 0.8209 | **0.8566** | 0.7961 |

*(La classe `other` n'a pas assez d'instances dans le test pour être fiable.)*

### 6.3 Analyse

1. **CLAHE ≈ brut.** L'écart global est de l'ordre de 0.001 en mAP50 (0.6756 vs 0.6745) et
   +0.006 en mAP50-95 : aucune différence pratique. CLAHE améliore légèrement le rappel
   (0.639 vs 0.621) et le fishing_gear (+5 points) mais dégrade fabric (−4.5) et plastic (−2).
   **Le prétraitement ne nuit pas, mais n'apporte rien de mesurable globalement.**
2. **La balance des blancs dégrade** : −2 points de mAP50 et −1.3 de mAP50-95. Elle aide
   marginalement les classes rares à dominante colorée (metal +9 points) mais fait chuter
   fabric (−9), fishing_gear (−4) et rubber (−2.5). L'égalisation des canaux supprime des
   indices colorés que le modèle utilisait.
3. **Verdict : l'amélioration d'image n'améliore pas vraiment la détection.** La question
   posée par le sujet trouve une réponse nuancée et honnête : le gain n'existe pas à l'échelle
   globale ; il existe par classe, et le prétraitement peut même nuire.

Ce résultat est cohérent avec la littérature : les réseaux modernes apprennent leurs propres
normalisations (BN, entrées standardisées) et sont déjà robustes à la dominante bleue ; un
prétraitement agressif retire de l'information plutôt que d'en ajouter.

## 7. Analyse qualitative (XAI recommandé)

![Prédictions](results/predictions_compare.png)
*Figure 3 — mêmes images de test, colonnes : modèle brut / modèle CLAHE / modèle balance des blancs.*

Points observés :
- les détections de **plastic** (bouteilles, sacs) sont stables quelle que soit la variante ;
- CLAHE fait ressortir des détails sur les images sombres → quelques déchets de fond
  supplémentaires détectés (cohérent avec le rappel plus élevé) ;
- la balance des blancs « pâlit » les scènes : certaines détections de fabric/rubber
  disparaissent (cohérent avec la baisse de recall) ;
- les erreurs restantes sont majoritairement des **fonds confondus avec des déchets** et des
  objets partiels, quel que soit le prétraitement.

Matrices de confusion (dans le zip) : `results/{raw,clahe,wb}/confusion_matrix_normalized.png`.

## 8. Bonus : généralisation sur un jeu externe

### 8.1 Le jeu suggéré est inexploitable

Le jeu annoncé comme troisième jeu (UW-Garbage-Debris, Kaggle
`siddharth2305ego/underwater-garbagedebris`) a été téléchargé puis vérifié par empreinte
MD5 : il est **intégralement contenu dans notre dataset fusionné** (3628/3628 images
d'entraînement, 1001/1001 de validation et 501/501 de test identiques — même source
Roboflow). L'utiliser reviendrait à retester sur nos propres données.

### 8.2 Jeu retenu : `shivamb/underwater-trash-detection`

| | |
|---|---|
| Source | Kaggle `shivamb/underwater-trash-detection` (2021) |
| Contenu | 7 684 images de vidéos ROV (480×360), classes `bio` / `plastic` / `rov` |
| Conversion | seule `plastic` (leur id 0 = notre classe 0) conservée ; `bio` et `rov` deviennent du fond |
| Test utilisé | 1 144 images, **937 boîtes plastic**, 286 images sans déchet |
| Indépendance | vérifiée par MD5 : 7 images sur 1 144 (0,6 %) partagées avec notre dataset |

Protocole identique à l'étude principale : chaque modèle évalué sur la variante
correspondante du jeu externe (`src/bonus_prepare.py`, `src/bonus_eval.py`).

### 8.3 Résultats

| variante | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|
| brut | 0.5103 | 0.1927 | 0.6480 | 0.4653 |
| CLAHE | 0.5432 | 0.2168 | 0.6609 | 0.4950 |
| **balance des blancs** | **0.5672** | **0.2235** | **0.6676** | **0.5080** |

### 8.4 Analyse

1. **Chute absolue attendue** : 0.67 → 0.51-0.57 mAP50. Le décalage de domaine est réel
   (caméra ROV, résolution faible, taxonomie réduite à une classe).
2. **Le classement s'inverse** : sur ce jeu externe, la balance des blancs est la meilleure
   variante (+5.7 points de mAP50 sur le brut) alors qu'elle était la moins bonne sur notre
   test interne (−2 points). La CLAHE passe aussi de « neutre » à +3.3 points.
3. **Interprétation** : les modèles entraînés sur images améliorées transfèrent mieux vers
   un domaine plus dégradé et dominé par le bleu ; sur notre test, proche de la
   distribution d'entraînement, l'avantage disparaît. **L'effet du prétraitement dépend du
   décalage entre entraînement et déploiement** — ni universellement utile, ni
   universellement nuisible.

Limites du bonus : une seule classe évaluée (plastic), images de vidéo corrélées,
échantillon de 1 144 images.

## 9. Limites et perspectives

- Le test principal ne porte que sur UPP ; le bonus (section 8) ouvre un jeu externe mais
  sur une seule classe — étendre à 7 classes demanderait un jeu externe annoté en matière.
- Une seule seed : les écarts < 1 point ne sont pas séparés du bruit d'entraînement ; une
  moyenne sur 3 seeds rendrait la conclusion plus solide.
- Seuls deux prétraitements classiques testés ; une approche apprise (autoencodeur de
  dégradation, réseau de restauration) pourrait changer la donne.
- Le modèle est léger (YOLOv8n) : une version plus grande (s/m) pourrait exploiter
  davantage le prétraitement.

## 10. Conclusion

Une chaîne complète de détection de déchets marins a été construite : fusion de deux datasets
publics, 7 classes de matière, YOLOv8n entraîné trois fois dans des conditions strictement
comparables (même seed, mêmes hyperparamètres) sur images brutes, CLAHE et balance des blancs.

**Réponse à la question posée : non, l'amélioration d'image n'améliore pas vraiment la
détection automatique des déchets dans notre protocole.** La CLAHE est neutre (±0.1 point de
mAP50), la balance des blancs est négative (−2 points), bien que certaines classes y gagnent.
Le prétraitement n'est pas un bonus gratuit : il déplace les performances d'une classe à
l'autre sans améliorer le global. **Le bonus nuance ce verdict** : sur un jeu externe plus
dégradé, le classement s'inverse et les deux prétraitements deviennent favorables — leur
valeur dépend du décalage de domaine attendu en déploiement.

---

### Reproductibilité

- Notebook Kaggle : `kaggle.ipynb` (exécution de bout en bout, GPU T4)
- Scripts : `src/merge.py`, `src/preprocess.py`, `src/train.py`, `src/evaluate.py`,
  `src/figures.py`, `src/predict_compare.py`, `src/bonus_prepare.py`, `src/bonus_eval.py`
- Résultats : `results/summary.csv`, `results/bonus_summary.csv`,
  poids `results/*/weights/best.pt`, figures de ce rapport
- Commandes locales : `python src/evaluate.py`, `python src/figures.py`,
  `python src/predict_compare.py`, `python src/bonus_prepare.py && python src/bonus_eval.py`
