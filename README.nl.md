# Adaptieve keuze van regelkaarten met een beperkt budget voor evaluaties

[English](README.md) · [Français](README.fr.md) · **Nederlands** · [Tiếng Việt](README.vi.md)

**Kim Phuc Tran · Quality and Reliability Engineering International · Aanvaard in december 2026**

De methode kiest een van de goedgekeurde regelkaarten op basis van de geschatte kansen op verschillende bedrijfsregimes. Na elke meetreeks kan ze feedback vragen om die kansen bij te stellen of het budget bewaren voor een latere beslissing.

## Strategieën vergelijken

![Kosten en resterend budget voor evaluaties](docs/images/replay-dashboard.png)

Download de bestanden en open het [interactieve rapport](docs/replay-dashboard.html) in een browser. Kies een gegevensschema om de strategieën te vergelijken. Er is geen server nodig. Met deze opdrachten maakt u een rapport voor een nieuwe simulatie.

```bash
python quick_replay.py --campaigns 100 --output runs/interface-example
python report_dashboard.py runs/interface-example
```

Het voorbeeld vergelijkt negen strategieën in 100 gepaarde campagnes per simulatietaak. De vijf taken leveren samen 500 campagnes op met elk 24 meetreeksen en maximaal vier evaluaties. Dit voorbeeld toont geen statistisch significant voordeel aan.

## Installatie en korte proef

Python 3.12 is de referentieversie. De zes basispakketten volstaan voor deze proef. De volledige studie gebruikt ook pakketten uit `requirements_colab.txt`. Voor de gecompileerde rekenkernen is een C++-compiler nodig.

```bash
python -m pip install -r requirements.txt
python code/rl.py
python code/generate_banks.py --self-test
python quick_replay.py --campaigns 20
```

De vijf onafhankelijke gegevensbanken bevatten metadata en controlegetallen voor de archieven. Ze omvatten univariate en multivariate continue gegevens, univariate binomiale en poissondata en multivariate multinomiale gegevens. De selectiemodellen liggen vast voordat de beoordeling begint. Kies bij elke herhaling een nieuwe map onder `runs/`. Het orakel dat het verborgen regime kent, dient uitsluitend als referentie in simulaties.

## Volledige studie

Kalibratie, certificering, selectie en beoordeling gebruiken onafhankelijke invoer. Het hoofdonderzoek omvat 40 taken en 400 campagnes per taak.

```bash
python code/generate_banks.py --workers 2 --resume
python code/run_study.py --prepare --self-test
python code/run_study.py --primary
python code/run_study.py --sensitivities
```

| Bestanden | Functie |
|---|---|
| `code/charts.py`, `generate_banks.py` | Regelkaarten en gegevensbanken |
| `code/rl.py`, `run_study.py` | Planning en campagnesimulatie |
| `code/decision_explanations.py`, `feedback_adapter.py` | Uitleg van evaluatiebesluiten en feedback |
| `code/revision_*.py` | Operationele studies, fase I en begeleid leren |
| `r2/spc_metrics/`, `r2/case_data/` | Blijvende verschuivingen en NASA-freesgegevens |

## Gegevens en beperkingen

De uitbreidingen vragen afzonderlijke invoer. Raadpleeg de protocollen, de hulpfuncties van de scripts en [DATA_ATTRIBUTION.txt](DATA_ATTRIBUTION.txt) voor de gegevens van MetroPT, zuigerveren en NASA. De ruwe waarnemingen, getrainde modellen en eerdere resultaten ontbreken. Voor sommige rapporten moet u de bijbehorende studie opnieuw uitvoeren.

Bij de voorbereiding zijn de zelftests en 12 campagnes per taak voor vijf taken uitgevoerd. De volledige studie en alle uitbreidingen zijn niet opnieuw uitgevoerd.

Python 3.12.16 · NumPy 2.3.5 · SciPy 1.17.0 · pandas 2.2.3 · scikit-learn 1.8.0

## Bronvermelding

Tran, K. P. (in press). Budgeted post-run review for adaptive control-chart selection. *Quality and Reliability Engineering International*.
