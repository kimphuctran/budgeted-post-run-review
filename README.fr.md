# Sélection adaptative de cartes de contrôle avec un budget de réexamens

[English](README.md) · **Français** · [Nederlands](README.nl.md) · [Tiếng Việt](README.vi.md)

**Kim Phuc Tran · Quality and Reliability Engineering International · Article accepté en décembre 2026**

La méthode choisit une carte parmi celles qui ont été qualifiées, selon les probabilités attribuées aux différents régimes de fonctionnement. Après chaque séquence de surveillance, elle peut demander un retour pour actualiser ces probabilités ou conserver son budget pour une décision ultérieure.

## Comparer les stratégies

![Coûts et budget de réexamen](docs/images/replay-dashboard.png)

Après téléchargement, ouvrez le [rapport interactif](docs/replay-dashboard.html) dans un navigateur. Choisissez un schéma de données pour comparer les stratégies sans serveur. Pour recréer le rapport à partir d’une nouvelle simulation, exécutez les commandes suivantes.

```bash
python quick_replay.py --campaigns 100 --output runs/interface-example
python report_dashboard.py runs/interface-example
```

L’exemple compare neuf stratégies sur 100 campagnes appariées pour chacune des cinq tâches simulées. Les 500 campagnes comptent chacune 24 séquences et au plus quatre réexamens. Cette démonstration ne suffit pas à établir une supériorité statistiquement significative.

## Installation et essai rapide

Python 3.12 sert de référence. Les six paquets de base suffisent pour cet essai. L’étude complète mobilise d’autres dépendances indiquées dans `requirements_colab.txt` et certains calculs exigent un compilateur C++.

```bash
python -m pip install -r requirements.txt
python code/rl.py
python code/generate_banks.py --self-test
python quick_replay.py --campaigns 20
```

Cinq banques indépendantes sont fournies avec métadonnées et empreintes des archives. Elles couvrent les données continues univariées et multivariées, les lois binomiale et de Poisson univariées ainsi que les données multinomiales multivariées. Les modèles de sélection sont figés avant la lecture des données d’évaluation. Choisissez un nouveau dossier sous `runs/` à chaque essai. L’oracle qui connaît le régime latent sert uniquement de référence en simulation.

## Étude complète

Les phases d’étalonnage, de certification, de sélection et d’évaluation utilisent des entrées indépendantes. Le protocole principal comprend 40 tâches et 400 campagnes par tâche.

```bash
python code/generate_banks.py --workers 2 --resume
python code/run_study.py --prepare --self-test
python code/run_study.py --primary
python code/run_study.py --sensitivities
```

| Fichiers | Fonction |
|---|---|
| `code/charts.py`, `generate_banks.py` | Cartes et banques de données |
| `code/rl.py`, `run_study.py` | Planification et simulation des campagnes |
| `code/decision_explanations.py`, `feedback_adapter.py` | Explication des réexamens et retour d’information |
| `code/revision_*.py` | Études opérationnelles, phase I et apprentissage supervisé |
| `r2/spc_metrics/`, `r2/case_data/` | Changements permanents et fraisage NASA |

## Données et limites

Les extensions ont leurs propres entrées. Consultez les protocoles, l’aide des scripts et [DATA_ATTRIBUTION.txt](DATA_ATTRIBUTION.txt) pour préparer les données MetroPT, les mesures de segments de piston et les données NASA. Les observations brutes, les modèles entraînés et les résultats antérieurs ne sont pas fournis. Certains rapports demandent de relancer les études correspondantes.

La préparation du dépôt a inclus les autotests et 12 campagnes par tâche sur cinq tâches, sans relancer toute l’étude ni toutes les extensions.

Python 3.12.16 · NumPy 2.3.5 · SciPy 1.17.0 · pandas 2.2.3 · scikit-learn 1.8.0

## Référence

Tran, K. P. (in press). Budgeted post-run review for adaptive control-chart selection. *Quality and Reliability Engineering International*.
