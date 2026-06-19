# Smart Plagiarism Checker — NLP Pipeline

**Task 3 — Combat Online Plagiarism with AI**

An NLP pipeline that detects similar/duplicated text and flags potential
plagiarism across a set of documents.

## Pipeline
1. Load document corpus (`documents/*.txt`)
2. Text normalization (lowercasing, punctuation removal, stop-word removal, lemmatization)
3. N-gram (unigram + bigram) TF-IDF feature extraction
4. Pairwise cosine similarity
5. Sentence-level fuzzy matching (RapidFuzz) for partial/paraphrased copying
6. Thresholding to flag suspicious pairs
7. Report generation (table, heatmap, CSV export)

## Run it
```bash
pip install -r requirements.txt
jupyter notebook Plagiarism_Checker.ipynb
```

To check your own files, drop `.txt` documents into `documents/` and re-run.

## Tech
Python, scikit-learn (TF-IDF), nltk, rapidfuzz, pandas, matplotlib, seaborn

## Real-world applications
- Academic integrity checks
- Newsroom due diligence
- SEO de-duplication
