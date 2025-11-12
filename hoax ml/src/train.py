# src/train.py
import os
import argparse
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib

def load_data(path):
    df = pd.read_csv(path)
    # Preferensi kolom (sesuaikan jika berbeda)
    if 'narasi' in df.columns:
        text_col = 'narasi'
    elif 'judul' in df.columns:
        text_col = 'judul'
    else:
        text_col = df.columns[0]
    label_col = 'label' if 'label' in df.columns else df.columns[1]
    df = df[[text_col, label_col]].dropna().rename(columns={text_col:'text', label_col:'label'})
    df['label'] = df['label'].astype(str)
    return df

def preprocess_text(s):
    # pembersihan sederhana; sesuaikan sesuai kebutuhan (stopwords/stemming)
    s = str(s).lower()
    s = pd.Series([s]).str.replace(r'http\S+', '', regex=True).iloc[0]
    s = pd.Series([s]).str.replace(r'[^\\w\\s]', ' ', regex=True).iloc[0]
    s = pd.Series([s]).str.replace(r'\\d+', ' ', regex=True).iloc[0]
    s = ' '.join(s.split())
    return s

def main(args):
    os.makedirs(args.outdir, exist_ok=True)
    df = load_data(args.csv)
    df['text_clean'] = df['text'].apply(preprocess_text)
    print('Contoh data:\n', df[['text_clean','label']].head(3).to_string(index=False))

    X = df['text_clean']
    y = df['label']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.seed, stratify=y)

    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(ngram_range=(1,2), max_features=15000)),
        ('clf', LogisticRegression(max_iter=2000))
    ])

    print('Training model...')
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f'Accuracy: {acc:.4f}')

    report = classification_report(y_test, y_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)
    print('Classification report:\\n', report)
    print('Confusion matrix:\\n', cm)

    # save model
    model_path = os.path.join(args.outdir, 'konoha_hoax_model.joblib')
    joblib.dump(pipeline, model_path)
    print(f'Model saved to: {model_path}')

    # Save simple report files
    with open(os.path.join(args.outdir, 'report.txt'), 'w', encoding='utf-8') as f:
        f.write(f'Accuracy: {acc:.4f}\\n\\n')
        f.write('Classification report:\\n')
        f.write(report)
        f.write('\\nConfusion matrix:\\n')
        f.write(str(cm))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', required=True, help='Path ke file dataset CSV')
    parser.add_argument('--outdir', default='models', help='Folder output untuk model & laporan')
    parser.add_argument('--test_size', type=float, default=0.20)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    main(args)
