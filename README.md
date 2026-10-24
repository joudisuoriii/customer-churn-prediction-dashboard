# Customer Churn Prediction Dashboard

Ein interaktives Dashboard zur Vorhersage von Kundenabwanderung im Bankensektor. Es schätzt das Churn-Risiko einzelner Kunden und erklärt die Vorhersage mit SHAP.

## Quick Start

### 1. Repository herunterladen

```bash
git clone https://github.com/joudisuoriii/customer-churn-prediction-dashboard.git
cd customer-churn-prediction-dashboard
```

### 2. Umgebung einrichten

Voraussetzung: Python 3.12 und pip. Entwickelt wurde lokal mit Python 3.12.2; eine frische Installation wurde hier nicht erneut getestet.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 3. Datensatz bereitstellen

Lade den Datensatz [Bank Customer Churn Prediction auf Kaggle](https://www.kaggle.com/datasets/murilozangari/customer-churn-from-a-bank) herunter und lege die Datei `Churn_Modelling.csv` unter `data/Churn_Modelling.csv` ab. Die CSV-Datei wird nicht im Repository gespeichert. Weitere Hinweise: [data/README.md](data/README.md).

### 4. Modell erzeugen und Dashboard starten

Führe die Befehle aus dem Stammverzeichnis des Repositorys aus:

```bash
python save_final_model.py
streamlit run prototype/app.py
```

Das erste Skript erzeugt bei Bedarf `prototype/model/` und speichert dort die benötigten Modell-Dateien. Falls der Datensatz oder die erzeugten Modell-Dateien fehlen, kann das Dashboard nicht gestartet werden.

## So funktioniert das Dashboard

1. Gib die Daten eines Bankkunden ein, zum Beispiel Alter, Kredit-Score, Kontostand, Anzahl der Produkte und Aktivitätsstatus.
2. Klicke auf **„Abwanderungsrisiko berechnen“**.
3. Das Dashboard zeigt die prognostizierte Abwanderungswahrscheinlichkeit, eine Risikokategorie und eine lokale SHAP-Erklärung für diesen Kunden.

Die Risikokategorien im Prototyp sind:
- **Gering:** unter 30 %
- **Mittel:** 30 % bis unter 60 %
- **Hoch:** ab 60 %

Die Anwendung unterstützt die Entscheidungsfindung. Sie führt keine automatischen Kundenbindungsmaßnahmen aus.

## Datensatz

Verwendet wird der öffentliche Kaggle-Datensatz „Bank Customer Churn Prediction“ von Murilo Zangari. Er enthält 10.000 Datensätze:

- 7.963 Kunden ohne Abwanderung (79,63 %)
- 2.037 Kunden mit Abwanderung (20,37 %)

Quelle: [Kaggle – Bank Customer Churn Prediction](https://www.kaggle.com/datasets/murilozangari/customer-churn-from-a-bank)

## Modelle und Ergebnisse

Das Projekt umfasst folgende Schritte:

1. Explorative Datenanalyse (EDA) und Vorverarbeitung
2. Stratifizierter Train-Test-Split: 70 % Training und 30 % Test
3. Anwendung von SMOTE ausschließlich auf den Trainingsdaten
4. Training und Vergleich von logistischer Regression, Random Forest und XGBoost
5. Bewertung der Modelle und Integration der SHAP-Analyse in das Dashboard

| Modell | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistische Regression | 0.7257 | 0.4013 | 0.7054 | 0.5116 | 0.7912 |
| Random Forest | 0.8510 | 0.6507 | 0.5794 | 0.6130 | 0.8628 |
| XGBoost | 0.8610 | 0.6830 | 0.5925 | 0.6345 | 0.8807 |

XGBoost erzielt die höchsten Werte bei Accuracy, Precision, F1-Score und ROC-AUC und wurde für den Prototyp ausgewählt. Die logistische Regression hat den höchsten Recall, aber eine deutlich niedrigere Precision und einen niedrigeren F1-Score.

## SHAP-Erklärungen

SHAP (*SHapley Additive exPlanations*) hilft dabei, die Vorhersagen des Modells nachvollziehbarer zu machen:

- **Global:** Welche Merkmale sind über alle Kunden hinweg besonders wichtig?
- **Lokal:** Welche Merkmale tragen bei einem einzelnen Kunden zur konkreten Vorhersage bei?

Die globalen Analyseergebnisse liegen in `shap_results/`. Die lokale SHAP-Erklärung wird im Dashboard angezeigt.

## Installation und Ausführung

Alle Befehle in diesem Abschnitt werden aus dem Stammverzeichnis des Repositorys ausgeführt. Nach dem Einrichten der Umgebung und dem Ablegen des Datensatzes können die Analyse- und Auswertungsskripte in folgender Reihenfolge ausgeführt werden:

```bash
python churn_analysis.py
python ml_comparison.py
python save_final_model.py
python evaluate_model.py
python shap_analysis.py
```

`save_final_model.py` liest `data/Churn_Modelling.csv` und erstellt bei Bedarf den Ordner `prototype/model/`. Die Skripte `evaluate_model.py` und `shap_analysis.py` benötigen die von `save_final_model.py` erzeugten Modell-Dateien.

Zum Starten des Dashboards:

```bash
streamlit run prototype/app.py
```

Das Dashboard verwendet diese Dateien in `prototype/model/`:

- `final_xgboost.pkl`
- `final_transformer.pkl`
- `final_feature_names.pkl`

## Was machen die Skripte?

| Skript | Aufgabe | Erzeugte Dateien bzw. Ergebnisse |
|---|---|---|
| `churn_analysis.py` | Explorative Datenanalyse | Grafiken in `eda_results/`, z. B. `01_churn_verteilung.png` bis `05_kontostand_vs_churn.png` |
| `ml_comparison.py` | Modelle trainieren und vergleichen | `ml_results/modell_vergleich.csv` und Konfusionsmatrizen in `ml_results/` |
| `save_final_model.py` | Finales XGBoost-Modell und Vorverarbeitung speichern | `prototype/model/final_xgboost.pkl`, `final_transformer.pkl`, `final_feature_names.pkl` |
| `evaluate_model.py` | Finales Modell evaluieren | `prototype/confusion_matrix.png`, `prototype/roc_curve.png` |
| `shap_analysis.py` | Globale und lokale SHAP-Analyse | Grafiken und Werte in `shap_results/`, darunter `shap_summary.png`, `shap_feature_importance.png` und `shap_werte_testdatensatz.csv` |

## Projektstruktur

```text
.
├── churn_analysis.py
├── ml_comparison.py
├── save_final_model.py
├── evaluate_model.py
├── shap_analysis.py
├── requirements.txt
├── data/
│   └── README.md                 # Anleitung zum lokalen Datensatz
├── eda_results/                  # Ergebnisse der explorativen Datenanalyse
├── ml_results/                   # Ergebnisse des Modellvergleichs
├── shap_results/                 # SHAP-Grafiken und -Werte
└── prototype/
    ├── app.py                    # Streamlit-Dashboard
    ├── confusion_matrix.png
    ├── roc_curve.png
    └── model/                    # lokal erzeugte Modell-Dateien
```

Die Datendatei `data/Churn_Modelling.csv` und die erzeugten `.pkl`-Dateien werden nicht im Repository versioniert.

## Status

Der technische Prototyp umfasst Datenanalyse, Modellvergleich, XGBoost-Training, Evaluation, SHAP-Analyse und das Streamlit-Dashboard. Im Rahmen der Bachelorarbeit kann die Implementierung anhand methodischer Anforderungen und des Feedbacks der Betreuungsperson weiter angepasst werden.
