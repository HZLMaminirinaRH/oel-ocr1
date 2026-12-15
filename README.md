# oel-ocr

Moteur OCR expérimental en Rust pur pour le texte imprimé français, conçu pour Termux (`aarch64`) sans dépendance C/C++ externe.

## État actuel du projet

- **Fonctionnel et testé (`cargo test` : 8 tests unitaires OK, `rustfmt` et `clippy -D warnings` OK)** :
  - Lecture de manifestes TSV (`chemin_image` + tabulation + `transcription`) et normalisation Unicode NFC.
  - Alphabet français dédié (`src/alphabet.rs`) avec identifiant `0` réservé au blanc CTC (`CTC_BLANK_ID`).
  - Pipeline parallèle à mémoire bornée (`crossbeam-channel`, 2 travailleurs par défaut en local) avec écriture JSONL ordonnée.
  - Prétraitement des lignes en niveaux de gris, hauteur normalisée à `32 px` avec conservation du ratio et pixels `f32` dans `[0.0, 1.0]`.
  - Perte CTC explicite en log-espace (`src/ctc_loss.rs`), décodage glouton, décodage par faisceau (`beam_decode_log_probs`) et métriques CER / WER (`src/ctc.rs`).
  - Réseau `CNN 2D (Conv2d 1→32→64 + MaxPool2x2) + BiGRU(512, hidden_dim) + Linear + Adam` avec clipping global en Rust pur (`src/model.rs`, format `OEL2_MAGIC`), mélange par époque, décroissance douce du taux d'apprentissage, reprise (`load_or_new`) et export/chargement depuis PyTorch/Kaggle.
  - Workflows GitHub Actions : `.github/workflows/rust.yml` (`fmt`, `clippy -D warnings`, `test`, `build --release`) et `.github/workflows/train-fr.yml` (entraînement français paramétrable déclenché manuellement via `workflow_dispatch`).
- **Mesures actuelles (`oel-ocr` / `OEL2`, `hidden_dim = 128`, parité Kaggle sur `data/lines_vi/test.tsv`)** :
  - `oel_vi_run_08.bin` (`data_v2`, 600 train / 10 val / 10 test) : `val CER = 0.0392` ; `test` en **2519 ms** (**`CER 0.0466`**, **`WER 0.1911`**).
  - `oel_vi_run_12.bin` (`data_v2`, `ReduceLROnPlateau` + `Dropout(0.2)` + augmentation) : **`val CER = 0.0252`** ; `test` en **2472 ms** (`CER 0.0491`, **`WER 0.1863`**).
- **Mesures historiques initiales (28 nov. 2026, avant CNN 2D, corpus 156 train / 20 val / 20 test, `lr = 0.005`, `hidden_dim = 96`, faisceau largeur 4)** :
  - Reprise d'entraînement : **190,78 s** (perte CTC moyenne passant de `44,6073` à `36,4554` sur cette passe).
  - `train` (156 images) : **7968 ms** (`CER 0.2032`, `WER 0.6492`).
  - `val` (20 images) : **1017 ms** (`CER 0.2722`, `WER 0.7256`).
  - `test` (20 images) : **1010 ms** (`CER 0.2871`, `WER 0.7382`).
  - Référence Tesseract `5.5.4` (`-l fra --psm 7`) relevée précédemment sur le split initial de 8 images : `val` en **2821 ms** (`CER 0.0000`, `WER 0.0000`) et `test` en **2777 ms** (`CER 0.0000`, `WER 0.0000`).
- **En cours / à renforcer** :
  - Poursuite de l'affinage de la précision française sur `val` et `test` (corpus, entraînement / reprise) et comparaison actualisée face à Tesseract.
- **Non encore implémenté** :
  - Prise en charge des documents PDF volumineux page par page (file bornée, reprise après interruption, écriture progressive).

## Feuille de route

1. [x] Pipeline parallèle TSV -> PNG -> JSONL ordonné et encodage CTC français.
2. [x] Prétraitement des lignes (niveaux de gris, hauteur `32 px`, ratio conservé, normalisation).
3. [x] Décodage glouton CTC, décodage par faisceau et calcul des métriques CER / WER.
4. [x] Génération d'un corpus synthétique français séparé (`train`, `val`, `test` sans chevauchement).
5. [x] Moteur CTC et modèle `CNN 2D + BiGRU + Adam` (`OEL2`) en Rust pur + parité validée avec Kaggle/PyTorch (`vi` : `CER 0.0466`, `WER 0.1863`).
6. [ ] Extension et affinement multilingue (`fr`, etc.) si nécessaire.
7. [ ] Prise en charge des PDF volumineux (900+ pages, 100 % pur Rust) : (1) `lopdf` + `image[jpeg]` page par page, (2) segmentation page → lignes dans `oel-ocr-core`, (3) sous-commandes `infer`/`pdf` + API réutilisable.

## Utilisation (Termux / Linux)

```bash
# Vérifier le formatage, Clippy et les tests unitaires
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test

# Entraîner ou reprendre l'entraînement depuis data/model.weights si présent (epochs lr hidden_dim)
cargo run --release -- train 2 data/lines/train.tsv data/model.weights 25 0.005 96

# Évaluer et produire un rapport JSONL avec CER et WER moyens
cargo run --release -- eval 2 data/lines/val.tsv data/val-eval.jsonl data/model.weights
## Stratégie d'entraînement et feuille de route

* **Langues actives (`es`, `de`, `pl`, `cs`, `tr`, `vi`, `fr`) :** l'entraînement est piloté manuellement via `workflow_dispatch` à chaque évolution du corpus, de la boucle d'entraînement ou des hyperparamètres (`epochs`, `lr`, `hidden_dim`).
* **Planification automatique (`schedule`) :** différée tant que les hyperparamètres ne sont pas stabilisés (CER/WER encore élevés sur `val`/`test`), afin d'éviter des exécutions répétées coûteuses en minutes CI. Une fréquence espacée (hebdomadaire ou quotidienne légère) ne sera envisagée qu'après stabilisation.
* **Métriques et rapports :** les artefacts des runs sont téléchargés dans `~/storage/downloads/oel-ocr-metrics` et synthétisés en rapport `.txt` via `python3 scripts/summarize_metrics.py --run-id <id>`.
* **Étape 7 (PDF) :** historiquement reportée jusqu'à validation de la convergence ligne ; seuil désormais franchi sur `vi` (`CER test = 0.0466`, voir feuille de route PDF en fin de document).

## Feuille de route & Benchmarks

### Avancées acquises
- **Arrêt anticipé & checkpointing (`--val`, `--patience`)** : implémentés dans `src/main.rs` et activés dans `.github/workflows/train-multi.yml`, avec sauvegarde automatique des poids sur le meilleur `Val CER` et arrêt anticipé dès que la validation cesse de progresser.
- **Archivage des poids & diagnostic des espaces/mots** : `model.weights` est inclus dans les artefacts CI de `train-multi.yml`, et `scripts/summarize_metrics.py` calcule `d_espaces`, `tx_esp_exc`, `d_mots`, `infl_mots` et `cer_sans_esp` sur les sorties JSONL.
- **Pipeline d'entraînement et d'évaluation en Rust** : entraînement CTC / GRU bidirectionnelle en pur Rust (`cargo run --release -- train ...`) et agrégation des métriques via `scripts/summarize_metrics.py` vers `~/storage/downloads/oel-ocr-metrics`.
- **Variations synthétiques ciblées sur `train` (`scripts/gen_synth_lang.sh`)** : repli de police optionnel et légères perturbations visuelles (flou léger, bruit gaussien atténué) réservées au split `train` tout en conservant `val` et `test` intacts.
- **Décodage CTC & plancher LR (`src/ctc.rs`, `src/main.rs`)** : `beam_decode_log_probs_with_penalties` (`0.35` après blanc, `0.45` sur répétition espacée sur une fenêtre de 3 symboles précédents) et plancher de `eff_lr` (`1.0 - 0.5 * progress`).
- **Base complète des 7 langues (`hidden_dim=192`, `epochs=60`, `lr=0.005`)** :
  - **`de` (run `45736952835`)** : `Train CER = 0.1762` (`WER = 0.6199`), `Val CER = 0.2572` (`WER = 0.7508`), `Test CER = 0.2758` (`WER = 0.8071`), écart `Test - Train = +0.0996`.
  - **`fr` (run `45722733051`)** : `Train CER = 0.7044` (`WER = 1.3671`), `Val CER = 0.6808` (`WER = 1.4298`), `Test CER = 0.6891` (`WER = 1.5304`), écart `Test - Train = -0.0153`.
  - **`es` (run `45714264169`)** : `Train CER = 0.5446` (`WER = 1.0401`), `Val CER = 0.7037` (`WER = 1.1452`), `Test CER = 0.6889` (`WER = 1.0220`), écart `Test - Train = +0.1443`.
  - **`vi` (run `45733183856`)** : `Train CER = 0.5514` (`WER = 1.0335`), `Val CER = 0.6831` (`WER = 1.1556`), `Test CER = 0.7038` (`WER = 1.0786`), écart `Test - Train = +0.1524`.
  - **`tr` (run `45749549902`)** : `Train CER = 0.6554` (`WER = 1.1405`), `Val CER = 0.6871` (`WER = 1.1550`), `Test CER = 0.7352` (`WER = 1.0250`), écart `Test - Train = +0.0797`.
  - **`cs` (run `45746455787`)** : `Train CER = 0.5274` (`WER = 0.9621`), `Val CER = 0.7434` (`WER = 1.0500`), `Test CER = 0.7832` (`WER = 1.0033`), écart `Test - Train = +0.2558`.
  - **`pl` (run `45744680088`)** : `Train CER = 0.8082` (`WER = 1.0078`), `Val CER = 0.7955` (`WER = 1.0000`), `Test CER = 0.8220` (`WER = 1.0000`), écart `Test - Train = +0.0138`.
- **Suivi post-ajustements (`hidden_dim=192`)** :
  - **`cs` (run `45756533850`, `lr=0.005`)** : `Train CER = 0.6664` (`WER = 0.9600`), `Val CER = 0.7730` (`WER = 1.0300`), `Test CER = 0.7861` (`WER = 1.0083`), écart `Test - Train = +0.1197`.
  - **`pl` (run `45759693319`, `epochs=80`, `lr=0.005`)** : `Train CER = 0.8478` (`WER = 1.0160`), `Val CER = 0.8578` (`WER = 1.0000`), `Test CER = 0.8449` (`WER = 1.0000`), écart `Test - Train = -0.0029`.
  - **`pl` (run `45798875921`, `epochs=80`, `lr=0.01`, pén. `0.25`)** : `Train CER = 0.7766` (`WER = 1.8098`), `Val CER = 0.7731` (`WER = 1.7200`), `Test CER = 0.7881` (`WER = 1.7340`), écart `Test - Train = +0.0115`.
  - **`pl` (run `45809291425`, `epochs=80`, `lr=0.01`, pén. `0.35` / `0.65`, index `-2`)** : `Train CER = 0.7687` (`WER = 2.5130`), `Val CER = 0.7627` (`WER = 2.5450`), `Test CER = 0.7758` (`WER = 2.6474`), écart `Test - Train = +0.0071`.
  - **`pl` (run `45816257886`, `epochs=80`, `lr=0.01`, pén. `0.35` / `0.65`, fenêtre `3`)** : `Train CER = 0.7231` (`WER = 0.9831`), `Val CER = 0.7635` (`WER = 1.1000`), `Test CER = 0.8122` (`WER = 1.0424`), écart `Test - Train = +0.0891` (point de référence de comparaison pour le décodage).
  - **`pl` (run `45821319305`, `epochs=80`, `lr=0.01`, pén. `0.35` / `0.45`, fenêtre `3`)** : `Train CER = 0.7090` (`WER = 1.0004`), `Val CER = 0.7436` (`WER = 1.0389`), `Test CER = 0.7784` (`WER = 0.9857`), écart `Test - Train = +0.0695` (`Test CER <= 0.78` et `Test WER < 1.0`).

### Protocole de diagnostic & d'itération
1. **Gel des données et du protocole d'évaluation** : conserver les mêmes découpages `train`/`val`/`test`, la même normalisation Unicode et des espaces, la même règle de tokenisation `WER` et le même appariement ligne par ligne entre références et prédictions. Comparer les métriques en priorité au sein d'une même langue (les scores `cs` et `pl` ne sont pas directement comparables si les corpus ou conventions diffèrent).
2. **Réserve stricte du split `test` et traces par ligne** : utiliser `val` pour trier les réglages et garder `test` intact jusqu'au choix final. Conserver pour chaque essai les hypothèses brutes et les erreurs ligne par ligne (et pas uniquement les moyennes agrégées).
3. **Variation d'une seule variable à la fois depuis un checkpoint de référence** : prendre un checkpoint donné (par exemple `45816257886` comme point de comparaison pour le décodage) et faire varier d'abord uniquement le décodeur (glouton vs faisceau, puis pénalité d'espace/répétition seule) sur la validation avant de modifier l'entraînement (`lr`, `epochs`, architecture ou données).
4. **Diagnostic ciblé des espaces, mots et `CER` hors espaces** : suivre `d_espaces`, `d_mots`, `tx_esp_exc`, `infl_mots` et `cer_sans_esp` sur les lignes à fort `WER`. Si l'excès d'espaces/mots domine, le décodage est en cause ; si `cer_sans_esp` reste élevé, le problème relève des données, de l'alignement CTC, de l'alphabet ou de l'apprentissage.
5. **Lecture critique de l'écart et des niveaux d'erreur absolus** : surveiller l'écart `train`/`val`/`test` pour repérer un sous-apprentissage ou un biais de split, et garder à l'esprit qu'un `CER` autour de `0.70`–`0.80` et un `WER` autour de `1.0` traduisent des erreurs importantes : vérifier d'abord la fidélité de la métrique, l'alignement CTC et l'apprentissage avant de chercher des gains de quelques centièmes.

### Étapes logiques à suivre
1. **Inspecter les erreurs ligne par ligne (`cer_sans_esp`, `d_espaces`, `d_mots`) sur `pl`** en partant du checkpoint de référence `45816257886` (puis en comparant `45821319305`) afin de distinguer la part due aux espaces de celle due à la reconnaissance des caractères/diacritiques.
2. **Consolider la convergence sur les langues à diacritiques (`pl`, `cs`, `vi`, `tr`)** sans dégrader `de`.
3. **Support direct des PDF (étape 7)** : strictement reporté tant que la convergence au niveau ligne n'est pas probante sur l'ensemble des langues d'entraînement actuelles.


## État d'avancement — Pipeline & stabilisation `pl` (Novembre 2026)

* **Outillage unifié :** `scripts/summarize_metrics.py` (rapports détaillés et `spacing_word_diagnostics`) et `scripts/compile_runs.py` (compilation multi-runs `.txt` dans `~/storage/downloads/oel-ocr-metrics/`) partagent la même logique d'extraction.
* **Décodage & corpus `pl` :** réglage de pénalité CTC beam search à `0.45` et corpus synthétique `pl` élargi sans chevauchement (`152` train / `25` val / `25` test) via `gen_pl()` dans `scripts/gen_synth_lang.sh`.
* **Diagnostic `pl` (`hidden_dim=192`, `epochs=150`) :**
  * `lr=0.01` (`run 45952536822`) : blocage répétitif (`CER` ~`0.77–0.78`, `WER` ~`1.62–1.66`).
  * `lr=0.003` (`run 45961392417`) : levée du blocage mono-motif et baisse notable des erreurs (`train` `CER=0.6449` / `WER=1.1872`, `val` `CER=0.7350` / `WER=1.2269`, `test` `CER=0.7300` / `WER=1.2585`, écart `Test - Train = +0.0850`).
* **Prochaine étape :** porter l'évaluation et les mesures probantes sur `vi` (forte richesse de diacritiques) ; prise en charge directe des PDF (étape 7) différée jusqu'à convergence ligne validée sur les langues d'entraînement.

## Voie recommandée & Ordre d'exécution pragmatique

### Voie recommandée : hyperparamètres, données et cibles réalistes

| Axe | Réglage / action recommandé | Cible attendue (`CER` / `WER`) | Justification technique |
| :--- | :--- | :--- | :--- |
| **Architecture (`hidden_dim`)** | `192` (plutôt que `96` par défaut dans `train-multi.yml`) | `train CER < 0.25`, `val/test CER` en baisse régulière | `96` est trop étroit pour des séquences multilingues d'environ 40 caractères ; `192` offre un meilleur compromis capacité / temps CPU. |
| **Taux d'apprentissage (`lr`)** | `0.003` (plutôt que `0.01`) | Courbe `CER` / `loss` stable sans rebonds d'un run à l'autre | `0.01` sur ~150 exemples avec CTC est agressif et favorise l'instabilité ou l'effondrement vers des motifs courts ou répétés. |
| **Époques & `patience`** | `100` à `150` époques avec `patience = 35` (ou `40`) | Convergence effective avant arrêt anticipé | À `lr=0.003` sur ~150 lignes, `60` époques avec `patience=20` coupent souvent l'entraînement avant la stabilisation des diacritiques et espaces. |
| **Volume & diversité des lignes (`vi`, `pl`)** | Étendre le corpus `train` de ~150 à au moins `500–1 000+` lignes variées (phrases, chiffres, heures, ponctuation) | Réduction nette de l'écart `train` vs `test` et `len_ratio` proche de `0.90–1.00` | Plus de phrases distinctes limite le surapprentissage lexical sur ~800–1 000 mots et réduit les boucles syllabiques. |
| **Rendu & prétraitement (`1200x80` -> `480x32`)** | Aligner la difficulté visuelle de `val`/`test` avec `train` (ou modérer le flou/bruit tant que `N` est petit) | `WER` `< 0.50` sur `train` et `< 0.75–0.85` sur `val/test` avant Stage 7 | Évite un décalage de domaine artificiel entre l'entraînement bruité et l'évaluation nette. |

### Ordre d'exécution pragmatique

1. **Valider d'abord le couple `hidden_dim=192`, `lr=0.003` sur le corpus existant (`pl` et `vi`)** avec davantage d'époques (`120` époques, `--patience 35`) pour observer si `len_ratio` remonte au-dessus de `0.80` et si les répétitions (`a a e`, `hi đi`) diminuent.
2. **Enrichir les générateurs `gen_pl` et `gen_vi`** dans `scripts/gen_synth_lang.sh` (plus de lignes d'entraînement, meilleure variété de positions/tailles sans dégrader la lisibilité des diacritiques vietnamiens et polonais) tout en conservant `check_no_overlap`.
3. **Fixer un seuil de sortie de phase ligne** (par exemple `CER <= 0.15–0.20` et `WER <= 0.45` sur `train`, avec `val/test` en progression nette et `len_ratio ~ 0.95`) avant d'ouvrir l'étape 7 (PDF).

---

## Méthode de débogage prioritaire (`oel-ocr1`)

Avant toute recherche d'hyperparamètres ou entraînement long (notamment sur `vi` ou d'autres langues), valider le pipeline dans cet ordre :

1. **Cas de référence unique (3 à 5 lignes annotées) :** inclure caractères simples, espaces et au moins un caractère accentué (mettre `vi` en pause pendant ce diagnostic). Conserver pour chaque ligne : image, transcription cible, identifiants encodés, logits décodés, prédiction finale et représentations échappant les caractères invisibles.
2. **Tests unitaires isolés & surapprentissage sur mini-lot :**
   * **Encodeur :** vérifier `texte -> identifiants -> texte` sur la transcription normalisée.
   * **Décodeur CTC :** valider répétitions, blancs et espaces sur séquences synthétiques.
   * **Métriques & deltas :** vérifier `CER = 0` / `WER = 0` sur identique, cas d'insertion/suppression/substitution, et la convention de signe (`d_mots = prédiction - référence` ; négatif = moins de mots prédits).
   * **Mini-lot fixe :** vérifier une chute nette de la perte et du CER sur quelques lignes fixes ; en cas d'échec, auditer encodage des labels, longueurs CTC, `blank`, appariement image-texte ou boucle d'entraînement avant le décodage avancé.
3. **Inspection trame par trame :** sur une ligne en erreur, comparer les probabilités des classes pertinentes (`blank`, espace, caractères cibles) pour séparer un défaut amont (modèle/entrées) d'un défaut aval (mapping/décodage).
4. **Protocole d'évaluation gelé :** garder normalisation, décodeur et identifiants de lignes identiques ; rapporter les scores par ligne et les comptes d'insertions, suppressions et substitutions sans trancher sur de faibles écarts sur petits ensembles (`val`/`test`).
5. **Un seul paramètre à la fois :** comparer d'abord les décodeurs, puis la pénalité d'espaces, puis le taux d'apprentissage en conservant prédictions brutes et paramètres exacts.

* **Extraits compacts de diagnostic :** fournir systématiquement (1) une paire référence/prédiction brute, (2) la formule de `cer_sans_esp`, (3) la définition de `d_esp`/`d_mots`, et (4) le collapse CTC.
* **Périmètre & étape 7 (PDF) :** pas de benchmark comparatif avec `tesseract-ocr` (moteur Rust pur) ; la convergence ligne par ligne étant validée sur `vi` (`CER test = 0.0466`), l'étape 7 (PDF hors ligne) est désormais engagée.

## Stratégie de crate Rust réutilisable & publication

* **Isolation & périmètre :** extraire des briques petites, autonomes et testables sans le reste du moteur (ex. normalisation/encodage, décodage CTC, métriques CER/WER, validation de jeux de données). Exclure poids de modèles et grands corpus du paquet publié.
* **Qualité & reproductibilité :** fournir exemples reproductibles, tests (espaces, accents, répétitions CTC, prédictions vides), documentation des données (provenance, format, droits), métadonnées complètes dans `Cargo.toml` (description, licence, dépôt, README, mots-clés, catégories), guide méthodologique et politique de marque distincte de la licence du code.
* **Checklist avant publication (`crates.io`) :** exécuter `cargo fmt --all -- --check`, `cargo test --workspace`, `cargo clippy --all-targets -- -D warnings`, `cargo package --list` et `cargo publish --dry-run` avant toute publication initiale modeste avec changelog et tag Git correspondant.

## Évolution validée : Architecture `OEL2` & Parité Kaggle

* **Architecture pure Rust actuelle (`src/model.rs`, format `OEL2_MAGIC = 0x4F45_4C32_0000_0001`) :** le front-end historique par fenêtres 12x32 a été remplacé par `Conv2d(1, 32, 3, pad=1) + ReLU + MaxPool2x2 + Conv2d(32, 64, 3, pad=1) + ReLU + MaxPool2x2 + BiGRU(512, hidden_dim) + Linear + Adam`, tout en conservant `oel-ocr` 100 % pur Rust (zéro dépendance C/C++/Python à l'exécution).
* **Outillage Python/Kaggle (expérimentation & conversion uniquement) :** les entraînements GPU reproductibles sur `vi` sont isolés dans `~/oel-ocr-parity/kaggle_vi/` (`torch`, `numpy`, `pillow`) avec export des checkpoints PyTorch `.pt` vers le format binaire `OEL2` (réordonnancement des portes GRU `(r, z, n)` → `(z, r, n)` et projection de l'alphabet `vi` vers `oel-ocr-core::alphabet::symbols()`).
* **Parité mesurée sur `data/lines_vi/test.tsv` :**
  * `oel_vi_run_08.bin` (`HIDDEN=128`, `data_v2`) : `oel-ocr eval` → **`CER moyen = 0.0466`**, **`WER moyen = 0.1911`** (parité avec PyTorch `test_cer_line_mean = 0.046441`, 8/10 lignes identiques caractère pour caractère).
  * `oel_vi_run_12.bin` (`HIDDEN=128`, `ReduceLROnPlateau` + `Dropout(0.2)` + augmentation légère, `val_cer = 0.025210`) : `oel-ocr eval` → **`CER moyen = 0.0491`**, **`WER moyen = 0.1863`**.

## Feuille de route PDF hors ligne (900+ pages, 100 % pur Rust)

1. **Extraction PDF page par page en pur Rust :** ajouter `lopdf` (pur Rust) et activer `jpeg` dans `image` (décodage pur Rust) pour extraire les images embarquées page par page (mémoire constante `O(1 page)`), ainsi que le texte natif éventuel si la page n'est pas un scan.
2. **Segmentation page → lignes (`oel-ocr-core`) :** ajouter un segmenteur pur Rust (profil de projection horizontale + découpe des lignes blanches) pour transformer chaque image de page en bandes de texte prêtes pour `preprocess_line` (`HEIGHT = 32`).
3. **Sous-commande `infer` / `pdf` + API réutilisable :** exposer `CtcLineModel` et le pipeline PDF dans une crate réutilisable, avec une commande `oel-ocr pdf <travailleurs> <entree.pdf> <sortie.jsonl|txt> <poids.bin>` qui traite les pages en parallèle (`crossbeam-channel`) et écrit les résultats au fil de l'eau.
