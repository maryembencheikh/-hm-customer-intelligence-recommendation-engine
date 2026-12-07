# Audit et récupération du pipeline H&M — 2026-12-07

Ce document indique ce qui a été récupéré, comment, ce qui a été reconstruit
dans `src/hm_reco/`, et ce qui reste incertain ou manquant.

## 1. Constat initial

| Élément | État avant intervention |
|---|---|
| `notebooks/03_candidate_generation.ipynb` | **0 octet**, y compris dans le commit `19c6a51` |
| `notebooks/04_training_data.ipynb` | **0 octet**, y compris dans le commit `1df518d` |
| `notebooks/05_model_training.ipynb` | **0 octet** (non suivi par git) |
| `notebooks/07_production_pipeline.ipynb` | **0 octet** (non suivi par git) |
| `notebooks/02_temporal_split.ipynb` | 8 cellules enregistrées (incomplet) |
| `src/`, `scripts/`, `tests/`, `configs/`, `docs/` | vides (`.gitkeep`) |
| `models/`, `data/*` | vides en local : tout est sur Google Drive |
| `requirements.txt` | freeze Jupyter Windows en **UTF‑16**, avec `pywinpty` (impossible à installer sous Linux) |
| Fichier `s -ExecutionPolicy RemoteSigned) ; (& c…Activate.ps1)` | sortie `git diff` enregistrée par erreur par une commande PowerShell mal formée. **Non supprimé, en attente de votre accord.** |

## 2. Récupération des notebooks

**Source :** les sauvegardes « hot exit » de VS Code
(`%APPDATA%\Code\Backups\e292d9aa…\file\`). Les notebooks ont été exécutés
depuis VS Code sur un noyau Colab distant, mais leur contenu n'a jamais été
enregistré sur disque. VS Code conservait le contenu non enregistré.

| Notebook | Sauvegarde VS Code | Disque avant → après | Décision |
|---|---|---|---|
| 03_candidate_generation | 2026‑12‑05 20:12, 110 cellules | 0 → 922 723 o | restauré (seule source existante) |
| 04_training_data | 2026‑12‑07 10:07, 56 cellules | 0 → 303 538 o | restauré |
| 05_model_training | 2026‑12‑07 10:07, 32 cellules | 0 → 161 000 o | restauré |
| 07_production_pipeline | 2026‑12‑07 12:06, 6 cellules | 0 → 8 123 o | restauré |
| 02_temporal_split | 2026‑12‑05 09:28, 47 cellules | 17 115 → 207 636 o | restauré : contient les 8 cellules enregistrées |
| 01_data_understanding | 2026‑12‑04 20:54, 54 cellules | 245 095 → 301 304 o | restauré : contient les 39 cellules enregistrées |
| 06_production_recommendations | 2026‑12‑07 11:17, 24 cellules | 339 280 → 346 444 o | restauré : contient les 23 cellules enregistrées |
| 00_environment_check | 8 cellules | **inchangé** | non restauré : une cellule enregistrée manque dans la sauvegarde |

Une copie brute de toutes les sauvegardes est conservée dans
`.recovery/vscode_hot_exit_backups_2026-12-07/` (exclu de git).

> **À faire dans VS Code :** les onglets de ces notebooks contiennent encore
> le contenu non enregistré. Le disque contient désormais ce même contenu, donc
> « Revert » ou « Save » donnent le même résultat pour 01 à 07. Pour **00**,
> la version en mémoire et la version sur disque diffèrent : à vous de choisir.
> **Commitez les notebooks restaurés rapidement**, ils ne sont protégés que sur
> ce disque.

## 3. Composants reconstruits avec certitude

Le code de `src/hm_reco/` reprend le SQL des notebooks. Seuls les noms de
tables sont paramétrés, pour pouvoir traiter un seul client, une cohorte ou
tous les clients.

| Composant | Module | Source (notebook, cellule) |
|---|---|---|
| Fenêtres temporelles, cutoff de production 2020‑09‑22 | `config.py` | 04 c31, 07 c2 |
| Historique client/article (dernière date d'achat) | `data/sources.py::history_sql` | 04 c12 |
| Catalogue article → product_code | `data/sources.py::article_catalog_sql` | 02 c19 |
| Popularity (7 jours, top 100, articles achetés exclus, rang global conservé) | `candidates/popularity.py` | 03 c51 |
| Repurchase (récence, top 100) | `candidates/repurchase.py` | 03 c48, c55 |
| SPC (variantes non achetées des product_code achetés, top 10) | `candidates/spc.py` | 03 c49‑50 |
| Item‑CF (fenêtre 180 j, 10 seeds, co‑occurrence ≥ 3, similarité cosinus, 30 voisins, décroissance 0,15, top 100) | `candidates/itemcf.py` | 03 c83 |
| Fusion V2 (quotas 65/15/15/5, priorités 1→4, dédoublonnage, `candidate_rank` ≤ 100) | `candidates/fusion.py` | 03 c107‑108 |
| 17 features (SQL identique, NULL conservé pour `pair_days_since_last_purchase`) | `features/build.py` | 04 c36, c38, c50 |
| Cast FLOAT des features dans l'ordre du modèle | `features/build.py::model_input_sql` | 05 c16 |
| Contrat du modèle (ordre des features, best_iteration 146, 146 arbres) | `ranking/ranker.py` | 05 c16, c20, c29 ; 07 c4 |
| Tri final (score décroissant, puis `candidate_rank`) | `ranking/ranker.py::top_k` | 05 c22 |
| MAP@12 custom (0,031453) | `ranking/metrics.py` | 05 c22 |

Paramètres d'entraînement relevés (05 c20, pour référence uniquement, le
modèle n'est **pas** réentraîné) : lambdarank, `metric=map`, `eval_at=[12]`,
`learning_rate=0.05`, `num_leaves=31`, `min_data_in_leaf=100`,
`feature_fraction=0.8`, `bagging_fraction=0.8`, `bagging_freq=1`,
`lambda_l2=1.0`, `seed=42`, early stopping 100. Modèle entraîné avec
**LightGBM 4.6.0**. Les groupes sans positif ont été retirés du jeu
d'entraînement (05 c14 : 115 688 groupes, 10 873 049 lignes).

### Écarts délibérés par rapport aux notebooks

1. **Voisins Item‑CF à similarité égale** : `ORDER BY similarity DESC,
   candidate_article` au lieu de `ORDER BY similarity DESC`. Le notebook ne
   fixait pas l'ordre des ex æquo, donc le résultat changeait d'une exécution
   à l'autre. L'ordre retenu est l'un de ceux que le notebook pouvait produire.
2. **`customer_features`** est calculé seulement pour les clients présents dans
   les candidats. L'agrégation se fait par client, donc aucune valeur ne change.
3. **Popularity en production** suit la logique d'entraînement (03 c51 : achats
   exclus, ex æquo départagés par `article_id`). Elle **ne réutilise pas**
   `production_popularity.parquet` (06 c11), calculé sans exclusion et sans
   départage des ex æquo, donc différent de ce qu'a vu le modèle.

## 4. Logique incertaine : à décider ou à vérifier

| Point | Pourquoi c'est incertain | Traitement actuel |
|---|---|---|
| **Cohorte Item‑CF en production** | À l'entraînement, les co‑occurrences étaient calculées sur les clients ayant acheté pendant la semaine cible (environ 70 000). En production, il n'y a pas de semaine cible. | `scripts/build_production_artifacts.py` **exige** `--itemcf-cohort` (`last_week_buyers` ou `active_180d`). Pas de valeur par défaut. La décision vous revient. |
| Fichiers `w1_global_itemcf_pairs_batch_*` (724 fichiers sur le Drive) | Aucun code correspondant dans les notebooks récupérés. Expérience abandonnée ? | Ignorés, à ne pas supprimer sans vérification. |
| État actuel de `training_data/` et `features_w2…validation` sur le Drive | Les listings des notebooks se contredisent (05 et 06 ne montrent que `features_w1`, alors que 04 c50‑54 les reconstruit). | `check_parity.py` détecte ce qui est présent et ignore le reste. |
| Parité réelle du code porté | Les données et le modèle ne sont pas accessibles localement. | Script `check_parity.py` prêt, **non exécuté** sur les données réelles. |
| Rechargement du modèle sous LightGBM 4.7.0 (version locale) | Modèle absent en local. | `scripts/verify_model.py` prêt, **non exécuté** sur le vrai modèle. |
| Latence d'une recommandation à la demande | Les features parcourent les transactions sur 365 jours. | Non mesurée. |

## 5. Fichiers

**Récupérés :** `notebooks/01`, `02`, `03`, `04`, `05`, `06`, `07` (voir §2).

**Créés :**
- `src/hm_reco/` : `config.py`, `pipeline.py`, `engine.py`, `explain.py`, `data/sources.py`,
  `candidates/{popularity,repurchase,spc,itemcf,fusion}.py`, `features/build.py`,
  `ranking/{ranker,metrics}.py`
- `scripts/build_production_artifacts.py`, `scripts/check_parity.py`, `scripts/verify_model.py`
- `tests/` : 46 tests
- `pyproject.toml`, `requirements/dev.txt`, `docs/RECOVERY_AUDIT.md`

**Corrigés :**
- `requirements.txt` : UTF‑8, uniquement les dépendances d'exécution.
  L'ancien freeze est conservé dans `requirements/local-jupyter-freeze.txt`.
- `.gitignore` : ajout de `.recovery/`.
- `README.md`

**Toujours absents en local** (sur Google Drive uniquement) : `models/lightgbm_lambdarank.txt`,
`models/model_metadata.json`, `data/raw/*.csv`, tous les artefacts `data/interim/**`.

**Non créés volontairement :** `api/`, `app/`, `configs/` (pas encore de
contenu réel à y mettre), artefacts de production (à construire sur les
vraies données).

## 6. Actions restantes avant le développement du produit

1. Commiter les notebooks restaurés et le nouveau code.
2. Dans Colab (Drive monté), avec `HM_RECO_ROOT` pointant vers le dossier du projet sur le Drive :
   - `python scripts/verify_model.py`
   - `python scripts/check_parity.py --window VALIDATION --sample 2000 --map`.
     Résultat attendu : tous les contrôles OK et MAP@12 = 0,031453.
3. Choisir la cohorte Item‑CF de production, puis lancer
   `scripts/build_production_artifacts.py --itemcf-cohort <choix>`.
4. Copier en local (ou télécharger au démarrage) `models/` et `data/processed/production/`.
5. Construire le catalogue d'affichage à partir de `articles.csv` (les fichiers
   `article_catalog.parquet` et `articles_catalog.parquet` ne contiennent que
   `article_id` et `product_code`) et les profils clients de démonstration à
   partir de `customers.csv`.
6. Supprimer le fichier parasite à la racine (avec votre accord).
