# IMDB Atsiliepimu Sentimentu Analize

Atsiliepimu analizes irankis - klasifikuoja IMDB filmu atsiliepimus i teigiamus/neigiamus, identifikuoja atsiliepimus reikalaujancius reakcijos ir palygina tris klasifikavimo modelius.

## Duomenu Rinkinys

Saltinis: https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews
Dydis: 50,000 atsiliepimu (25,000 teigamu + 25,000 neigiamu)
Stulpeliai: review (atsiliepimo tekstas), sentiment (positive/negative)

## Paleidimas

```
pip install numpy pandas matplotlib seaborn scikit-learn openpyxl
cd lab1
python sentiment_analysis.py
```

## Projekto Struktura

```
lab1/
├── sentiment_analysis.py
├── IMDB_Dataset.csv
├── README.md
├── plots/
│   ├── 01_sentiment_distribution.png
│   ├── 02_review_length.png
│   ├── 03_confusion_matrices.png
│   ├── 04_roc_curves.png
│   ├── 05_metrics_comparison.png
│   └── 06_response_reasons.png
└── analyzed_reviews.csv
├── .pkl failai po generacijos
```

## 1. Duomenu Paruosimas

CSV failas turi nestandartine struktura - pirmoji eilute yra Column1, Column2, o tikrasis header review, sentiment yra antroje. Skriptas praleidzia pirma eilute su skiprows=1 ir naudoja sep=';' nes CSV naudoja kabliataski kaip separatoriu.

EDA (Pradine Analize):
- Sentimentu pasiskirstymas - rinkinys subalansuotas (50/50)
- Atsiliepimu ilgio analize zodziais - histograma ir box plot
- Trukstamos reiksmes ir duplikatai

| Sentimentu pasiskirstymas | Atsiliepimu ilgis |
|:-:|:-:|
| ![](plots/01_sentiment_distribution.png) | ![](plots/02_review_length.png) |

Valymas:
- NaN ir duplikatu pasalinimas
- Teksto normalizavimas: mazosios raides, HTML zymiu, skaiciu, skyrybos pasalinimas
- Stop-zodziu filtravimas (not, no palikti - nesa sentimento informacija)
- Sentimento kodavimas: positive=1, negative=0

## 2. Modeliu Kurimas ir Mokymas

Vektorizavimas: TF-IDF su 15,000 pozymiu, unigramai + bigramai. Vektorizatorius mokomas tik ant treniruotes duomenu (no data leakage).

Trys modeliai su GridSearchCV optimizavimu:

| Modelis | Parametrai | Aprasymas |
|---|---|---|
| Logistine Regresija | C: [0.1, 1.0, 10.0] | Linijinis, greitas, interpretuojamas |
| Atsitiktiniai Miskai | n_estimators: [100, 200], max_depth: [50, 100] | Ensemble - balsuoja daug medziu |
| MLP Neuroninis Tinklas | hidden_layers: [(128,64), (256,128)], alpha: [0.0001, 0.001] | Sugauna nelinijines priklausomybes |

## 3. Reagavimo Butinybes Nustatymas

Atsiliepimas zymimas kaip reikalaujantis reakcijos jei atitinka bet kuri kriteriju:

| Kriterijus | Salyga |
|---|---|
| Stiprus neigiamas sentimentas | Modelio neg. tikimybe > 0.85 |
| Raktiniai zodziai | refund, broken, scam, dangerous, lawyer, worst, ir kt. |
| Ilgas neigiamas atsiliepimas | >200 zodziu + neigiamas sentimentas |

![](plots/06_response_reasons.png)

## 4. Modeliu Palyginimas

| Metrika | Ka matuoja |
|---|---|
| Accuracy | Bendra teisingtu prognoziu dalis |
| Precision | Is prognozuotu teigamu - kiek tikrai teigiami |
| Recall | Is visu tikrai teigamu - kiek modelis surado |
| F1 Score | Precision ir Recall harmoninis vidurkis |
| ROC AUC | Gebejimas atskirti klases visose ribinese reiksmes |

| Painiavos matricos | ROC kreives | Metriku palyginimas |
|:-:|:-:|:-:|
| ![](plots/03_confusion_matrices.png) | ![](plots/04_roc_curves.png) | ![](plots/05_metrics_comparison.png) |

Logistine Regresija - paprastai stipriausia su TF-IDF teksto duomenimis, nes aukstos dimensijos erdveje linijinis atskyrimas pakanka. Greiciausia ir interpretuojamiausia.

Atsitiktiniai Miskai - gali prasciau veikti su sparse TF-IDF matricomis, nes medziai neoptimaliai apdoroja reta duomenu erdve. Leciausias is triju.

MLP Neuroninis Tinklas - sugauna nelinijines priklausomybes, bet su 50k eiluciu daznai veikia panasiai kaip logistine regresija.

Tolesni veiksmai:
- Didesnis duomenu rinkinys (>100k)
- Sudetingesni teksto atvaizdavimai (Word2Vec, BERT)
- Papildomi pozymiai: atsiliepimo ilgis, didziosios raides, sauktukai
