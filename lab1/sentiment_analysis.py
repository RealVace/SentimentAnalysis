import re
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_auc_score, roc_curve
)
import joblib

sns.set_theme(style="whitegrid")
os.makedirs("plots", exist_ok=True) #sukuriamas aplankas grafikam

df = pd.read_csv("IMDB_Dataset.csv", skiprows=1, sep=';') # nuskaitom csv faila, bei ignoruojam nereikalinga 1 eilute

print(f"ikelta: {df.shape[0]} eiluciu")
print(df.columns.tolist())

# Spausdiname info apie duomenis - kiek eiluciu, kokie tipai,
# ar yra tusciu reiksmiu ar duplikatu.
print("\n--- Pradine informacija ---")
print(df.head())
print(f"\nTrukstamos reiksmes:\n{df.isnull().sum()}")
print(f"\nDuplikatai: {df.duplicated().sum()}")
print(f"\nSentimentu pasiskirstymas:\n{df['sentiment'].value_counts()}")

# Sentimentų pasiskirstymo diagrama - vizualiai atvaizduoja negative ir positive review
fig, ax = plt.subplots(figsize=(8, 5))
df['sentiment'].value_counts().plot(kind='bar', color=['#2ecc71', '#e74c3c'], ax=ax)
ax.set_title('Sentimentu Pasiskirstymas')
ax.set_xlabel('Sentimentas')
ax.set_ylabel('Kiekis')
ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
plt.tight_layout()
plt.savefig('plots/01_sentiment_distribution.png', dpi=150)
plt.close()

# Atsiliepimu ilgis - kiek zodziu kiekviename atsiliepime ir lyginame teigiamu vs neigiamu ilgius.
df['word_count'] = df['review'].astype(str).apply(lambda x: len(x.split()))

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for sent, color in [('positive', '#2ecc71'), ('negative', '#e74c3c')]:
    axes[0].hist(df[df['sentiment'] == sent]['word_count'], bins=50, alpha=0.6, label=sent, color=color)
axes[0].set_title('Zodziu Skaiciaus Pasiskirstymas')
axes[0].set_xlabel('Zodziu skaicius')
axes[0].legend()

sns.boxplot(data=df, x='sentiment', y='word_count', ax=axes[1],
            palette={'positive': '#2ecc71', 'negative': '#e74c3c'})
axes[1].set_title('Zodziu Skaicius pagal Sentimenta')
plt.tight_layout()
plt.savefig('plots/02_review_length.png', dpi=150)
plt.close()

df.drop(columns=['word_count'], inplace=True)

# Pasaliname eilutes su na reiksmem ir duplikatus.
df = df.dropna(subset=['review', 'sentiment'])
df = df.drop_duplicates(subset=['review'])

# Stop-zodziai - zodziai kurie nesuteikia sentimentalios reiksmes tekstui (sie zodziai nieko nesako apie teksto reiksme)
STOP_WORDS = {
    'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you',
    'your', 'yours', 'yourself', 'yourselves', 'he', 'him', 'his',
    'himself', 'she', 'her', 'hers', 'herself', 'it', 'its', 'itself',
    'they', 'them', 'their', 'theirs', 'themselves', 'what', 'which',
    'who', 'whom', 'this', 'that', 'these', 'those', 'am', 'is', 'are',
    'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'having',
    'do', 'does', 'did', 'doing', 'a', 'an', 'the', 'and', 'but', 'if',
    'or', 'because', 'as', 'until', 'while', 'of', 'at', 'by', 'for',
    'with', 'about', 'against', 'between', 'through', 'during', 'before',
    'after', 'above', 'below', 'to', 'from', 'up', 'down', 'in', 'out',
    'on', 'off', 'over', 'under', 'again', 'further', 'then', 'once',
    'here', 'there', 'when', 'where', 'why', 'how', 'all', 'both',
    'each', 'few', 'more', 'most', 'other', 'some', 'such', 'only',
    'own', 'same', 'so', 'than', 'too', 'very', 's', 't', 'can', 'will',
    'just', 'should', 'now'
}

#teksto valymo funkcija, naikinam skaicius, skyryba, tarpai didesni uz 1 space, html koduote, lowercase = uppercase
def clean_text(text):
    text = str(text).lower() # didziosios raides i mazasias
    text = re.sub(r'<[^>]+>', ' ', text)       # HTML
    text = re.sub(r'\d+', '', text)             # Skaiciai
    text = re.sub(r'[^\w\s]', ' ', text)        # Skyryba
    text = re.sub(r'\s+', ' ', text).strip()    # Tarpai
    words = [w for w in text.split() if w not in STOP_WORDS] #stop word naikinimas
    return ' '.join(words)

# Pritaikome valyma bei keiciam, kad positive=1, negative=0.
df['clean_review'] = df['review'].apply(clean_text)
df['label'] = df['sentiment'].map({'positive': 1, 'negative': 0})
df = df[df['clean_review'].str.len() > 0].reset_index(drop=True)

print(f"\nPo valymo: {len(df)} atsiliepimu (teigiami: {(df['label']==1).sum()}, neigiami: {(df['label']==0).sum()})")

# Padalijame duomenis: 80% mokymui, 20% testavimui bei islaikome santyki pagal sentimentaluma (stratify y)
X_train, X_test, y_train, y_test = train_test_split(
    df['clean_review'], df['label'], test_size=0.2, random_state=42, stratify=df['label']
)

MODEL_FILES = {
    'Logistine Regresija': 'model_logistic_regression.pkl',
    'Atsitiktiniai Miskai': 'model_random_forest.pkl',
    'MLP Neuroninis Tinklas': 'model_mlp.pkl'
}
TFIDF_FILE = 'tfidf_vectorizer.pkl'

# jei modeliai jau issaugoti - uzkrauname, jei ne - mokome nuo nulio
all_models_exist = all(os.path.exists(f) for f in MODEL_FILES.values()) and os.path.exists(TFIDF_FILE)

if all_models_exist:
    print("\n--- Modeliai rasti, krauname issaugotus ---")
    tfidf = joblib.load(TFIDF_FILE)
    X_train_vec = tfidf.transform(X_train)
    X_test_vec = tfidf.transform(X_test)
    models = {name: joblib.load(path) for name, path in MODEL_FILES.items()}
else:
    print("\n--- Modeliai nerasti, mokome nuo nulio ---")

    # TF-IDF vektorizavimas - teksta i skaiciu konvercija pagal dazni
    tfidf = TfidfVectorizer(max_features=15000, ngram_range=(1, 2), min_df=3, max_df=0.95)
    X_train_vec = tfidf.fit_transform(X_train)  # mokinamas tf idf modelis (ziuri kokie zodziai ir t.t yra)
    X_test_vec = tfidf.transform(X_test)        # patestuojam ismokinta modeli
    print(f"Pozymiu skaicius: {X_train_vec.shape[1]}")

    # Modelis 1: logistine Regresija. C kontroliuoja ant kiek paprastas modelis/ ant kiek generalizuoja / atsiziuri i kekviena datos taska. 
    # (Mazas C - paprastesnis)
    print("\n--- Logistine Regresija ---")
    lr_grid = GridSearchCV(
        LogisticRegression(random_state=42, max_iter=1000),
        {'C': [0.1, 1.0, 10.0]},
        cv=5, scoring='accuracy', n_jobs=-1
    )
    lr_grid.fit(X_train_vec, y_train)
    print(f"Geriausi param.: {lr_grid.best_params_}, CV accuracy: {lr_grid.best_score_:.4f}")

    # Modelis 2: Atsitiktiniai Miskai. Kuria daug sprendimu medziu kurie balsuoja. n_estimators = medziu skaicius.
    # Truputi sunku paprastai paaiskinti, bet kekvienas medis atsiziuri i data is skirtingo konteksto, gale visi medziai balsuoja uz ats
    print("\n--- Atsitiktiniai Miskai ---")
    rf_grid = GridSearchCV(
        RandomForestClassifier(random_state=42, n_jobs=-1),
        {'n_estimators': [100, 200], 'max_depth': [50, 100]},
        cv=3, scoring='accuracy', n_jobs=-1
    )
    rf_grid.fit(X_train_vec, y_train)
    print(f"Geriausi param.: {rf_grid.best_params_}, CV accuracy: {rf_grid.best_score_:.4f}")

    # Modelis 3: MLP Neuroninis Tinklas. hidden_layer_sizes=(128,64) 2 sluoksniai su 128 ir 64 neuronais.
    # early_stopping sustabdo mokyma kai modelis nebegereja, cia apsauga kad modelis tiesiog neisimintu ats ir viskas
    print("\n--- MLP Neuroninis Tinklas ---")
    mlp_grid = GridSearchCV(
        MLPClassifier(random_state=42, early_stopping=True, max_iter=300),
        {'hidden_layer_sizes': [(128, 64), (256, 128)], 'alpha': [0.0001, 0.001]},
        cv=3, scoring='accuracy', n_jobs=-1
    )
    mlp_grid.fit(X_train_vec, y_train)
    print(f"Geriausi param.: {mlp_grid.best_params_}, CV accuracy: {mlp_grid.best_score_:.4f}")

    models = {
        'Logistine Regresija': lr_grid.best_estimator_,
        'Atsitiktiniai Miskai': rf_grid.best_estimator_,
        'MLP Neuroninis Tinklas': mlp_grid.best_estimator_
    }

    # issaugom modelius ir vektorizatoriu kitam paleidimui
    for name, path in MODEL_FILES.items():
        joblib.dump(models[name], path)
    joblib.dump(tfidf, TFIDF_FILE)
    print("\nModeliai issaugoti.")

# surenkam modeliu prognozes
results = {}
for name, model in models.items():
    results[name] = {
        'pred': model.predict(X_test_vec),
        'proba': model.predict_proba(X_test_vec)[:, 1]
    }

# Skaiciuojame metrikas kiekvienam modeliui ir spausdiname klasifikavimo ataskaitas.
metrics = []
colors = ['#2980b9', '#27ae60', '#e74c3c']

fig_cm, axes_cm = plt.subplots(1, 3, figsize=(18, 5))

for idx, (name, res) in enumerate(results.items()):
    pred = res['pred']
    acc = accuracy_score(y_test, pred)          # % teisingai is viso
    prec = precision_score(y_test, pred)        # % teisingai is prognozuotu teigamu
    rec = recall_score(y_test, pred)            # % rastu tikru teigamu
    f1 = f1_score(y_test, pred)                 # precision+recall balansas
    auc = roc_auc_score(y_test, res['proba'])   # klasiu atskyrimo kokybe

    metrics.append({'Modelis': name, 'Accuracy': acc, 'Precision': prec,
                    'Recall': rec, 'F1': f1, 'AUC': auc})

    print(f"\n{'='*40}\n{name}\n{'='*40}")
    print(classification_report(y_test, pred, target_names=['Neigiamas', 'Teigiamas']))

    # confusion matrica - rodo kiek teisingu/klaidingu prognoziu pagal ats
    cm = confusion_matrix(y_test, pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes_cm[idx],
                xticklabels=['Neg', 'Poz'], yticklabels=['Neg', 'Poz'])
    axes_cm[idx].set_title(f'{name}\n(Acc: {acc:.3f})')
    axes_cm[idx].set_xlabel('Prognozuotas')
    axes_cm[idx].set_ylabel('Tikrasis')

plt.tight_layout()
plt.savefig('plots/03_confusion_matrices.png', dpi=150)
plt.close()

# ROC kreive - parodo kaip daznai modelis teisingai atspeja sentimenta palyginti su tuo, kaip daznai suklysta. 
# Kuo kreive auksciau - tuo modelis geresnis. Istrizaine linija = spejimas random (50/50).
fig, ax = plt.subplots(figsize=(8, 6))
for (name, res), color in zip(results.items(), colors):
    fpr, tpr, _ = roc_curve(y_test, res['proba'])
    auc = roc_auc_score(y_test, res['proba'])
    ax.plot(fpr, tpr, color=color, linewidth=2, label=f'{name} (AUC={auc:.3f})')
ax.plot([0, 1], [0, 1], 'k--', label='Atsitiktinis (0.500)')
ax.set_title('ROC Kreives')
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.legend(loc='lower right')
plt.tight_layout()
plt.savefig('plots/04_roc_curves.png', dpi=150)
plt.close()

# Visu 3 modeliu palyginimas
metrics_df = pd.DataFrame(metrics)
print("\n--- Suvestine ---")
print(metrics_df.to_string(index=False, float_format='%.4f'))

fig, ax = plt.subplots(figsize=(12, 6))
metric_cols = ['Accuracy', 'Precision', 'Recall', 'F1', 'AUC']
x = np.arange(len(metric_cols))
width = 0.25
for i, (_, row) in enumerate(metrics_df.iterrows()):
    ax.bar(x + i * width, [row[c] for c in metric_cols], width, label=row['Modelis'], color=colors[i])
ax.set_xticks(x + width)
ax.set_xticklabels(metric_cols)
ax.set_ylim(0.5, 1.0)
ax.set_title('Modeliu Palyginimas')
ax.legend()
plt.tight_layout()
plt.savefig('plots/05_metrics_comparison.png', dpi=150)
plt.close()

# Naudojame geriausia modeli (pagal F1) identifikuoti atsiliepimus i kuriuos reiktu sureaguot
best_name = max(results, key=lambda k: f1_score(y_test, results[k]['pred']))
best_model = models[best_name]

# Prognoze visam data rinkiniui.
X_all_vec = tfidf.transform(df['clean_review'])
df['pred_sentiment'] = best_model.predict(X_all_vec)
df['neg_probability'] = best_model.predict_proba(X_all_vec)[:, 0]

# zodziai, kuriu buvimas dazniausiai reiskia dideli negatyvuma (gali buti zymiai daugiau aisku)
URGENT_KEYWORDS = [
    'refund', 'return', 'money back', 'cancel',
    'broken', 'defective', 'damaged', 'not working',
    'scam', 'fraud', 'fake', 'ripoff',
    'dangerous', 'safety', 'hazard', 'injury',
    'lawyer', 'lawsuit', 'sue',
    'worst', 'terrible', 'horrible', 'disgusting'
]

#Tikrina ar atsiliepimas labai blogas pagal: tikimybe kad neigiamas > 0.85), yra urgent_keywords ir ilgas review.
def needs_response(row):
    text = row['clean_review']
    reasons = []

    if row['neg_probability'] > 0.85:
        reasons.append('Stiprus neigiamas sentimentas')
    if any(kw in text for kw in URGENT_KEYWORDS):
        found = [kw for kw in URGENT_KEYWORDS if kw in text]
        reasons.append(f'Raktazodziai: {", ".join(found[:3])}')
    if row['pred_sentiment'] == 0 and len(text.split()) > 200:
        reasons.append('Ilgas neigiamas atsiliepimas')

    return '; '.join(reasons) if reasons else ''


df['response_reasons'] = df.apply(needs_response, axis=1)
df['needs_response'] = df['response_reasons'] != ''

actionable = df[df['needs_response']]
print(f"\nReikia sureaguoti: {len(actionable)} is {len(df)} ({len(actionable)/len(df)*100:.1f}%)")

# Reagavimo priezasciu vizualizacija - rodo kokios priezastys dazniausiai iskelia problema
reason_flat = []
for reasons in actionable['response_reasons']:
    for r in reasons.split('; '):
        if 'Stiprus' in r:
            reason_flat.append('Stiprus neg. sentimentas')
        elif 'Raktazodziai' in r:
            reason_flat.append('Raktazodziai')
        elif 'Ilgas' in r:
            reason_flat.append('Ilgas neg. atsiliepimas')

fig, ax = plt.subplots(figsize=(8, 5))
pd.Series(reason_flat).value_counts().plot(kind='barh', color='#e74c3c', ax=ax)
ax.set_title('Reagavimo Priezasciu Pasiskirstymas')
ax.set_xlabel('Kiekis')
plt.tight_layout()
plt.savefig('plots/06_response_reasons.png', dpi=150)
plt.close()

# pasalinam neleistinus simbolius kuriu excel nepriima
df = df.map(lambda x: re.sub(r'[\x00-\x1f\x7f-\x9f]', '', str(x)) if isinstance(x, str) else x)
df.to_excel('analyzed_reviews.xlsx', index=False)
print("\nRezultatai issaugoti: analyzed_reviews.xlsx")
print(f"Vizualizacijos: plots/")

print(f"""
REKOMENDACIJOS

Geriausias modelis: {best_name}

Logistine Regresija - paprastai stipriausia su TF-IDF, nes aukstos dimensijos erdveje linijinis atskyrimas pakanka. Greiciausia ir interpretuojamiausia.

Atsitiktiniai Miskai - gali prasciau veikti su sparse TF-IDF matricomis, nes medziai neoptimaliai apdoroja reta duomenu erdve. Leciausias.

MLP Neuroninis Tinklas - sugauna nelinijines priklausomybes, bet su 50k eiluciu ir TF-IDF daznai veikia panasiai kaip logistine regresija.

Tolesni veiksmai:
- Didesnis duomenu rinkinys (>100k)
- Sudetingesni teksto atvaizdavimai (Word2Vec, BERT)
- Papildomi pozymiai: atsiliepimo ilgis, didziosios raides, sauktukai
""")
