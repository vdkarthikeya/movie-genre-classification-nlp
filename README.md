# Movie Genre Classification (Multi-Label NLP)

A multi-label movie genre prediction system built on **42,000+ films** from the MovieLens/TMDB dataset, using transformer-based sentence embeddings and classical ML classifiers.

Built as part of the **Data Science Society (DSS) Decal** at UC Berkeley.

## 🧰 Models Used at a Glance

| Stage | Models |
|-------|--------|
| Text embeddings | `all-MiniLM-L6-v2` (384-dim), `all-mpnet-base-v2` (768-dim), `intfloat/e5-large-v2` (1024-dim) |
| Classifiers | Logistic Regression (one-vs-rest), XGBoost, LightGBM |
| Winner | `e5-large-v2` embeddings + Logistic Regression |

---

<p align="center"><img src="docs/model-progression.webp" alt="Bar chart of Micro and Macro F1 across five setups, rising from MiniLM with cutoff 2000 to e5-large with cutoff 3000 and threshold 0.28" width="800"></p>

Each step in the notebook, from the first MiniLM run to the final setup. The last pair of bars is the final model (Micro 0.6715, Macro 0.6473).

---

## 🎯 Project Goal

Predict a movie's genres from its **title, tagline, and overview text** using NLP embeddings and multi-label classification. The core challenge: movies belong to multiple genres simultaneously, and the genre distribution is highly imbalanced.

---

## 📂 Dataset

- **Source:** MovieLens + TMDB metadata (~42,324 films after cleaning)
- **Target:** Multi-label genre tags (a frequency cutoff of 3,000 keeps the 10 genres with more than 3,000 films)
- **Key features:** `overview` (primary NLP feature), `title`, `tagline`, `budget`, `revenue`, `release_date`

---

## 🛠️ Pipeline

```mermaid
flowchart TD
    A["MovieLens + TMDB metadata<br/>about 42K films"] --> B["Clean: drop rows without overview,<br/>log-transform budget and revenue"]
    B --> C["Multi-label targets<br/>MultiLabelBinarizer"]
    C --> D["Genre frequency cutoff 3,000<br/>keeps 10 genres"]
    B --> E["Text: title + tagline + overview"]
    E --> F["Sentence embeddings<br/>MiniLM, MPNet, e5-large-v2"]
    D --> G["Train classifiers<br/>Logistic Regression, XGBoost, LightGBM"]
    F --> G
    G --> H["Tune decision threshold<br/>best 0.28"]
    H --> I["Winner: e5-large-v2 + Logistic Regression"]
```

### Preprocessing
- Parsed semi-structured IMDb metadata fields using regex
- Applied log transforms to `budget` and `revenue` (heavily right-skewed)
- One-hot encoded multi-label genre targets using `MultiLabelBinarizer`
- Dropped rows with missing overview text

### Embeddings
Converted movie text into dense semantic vectors using transformer models:

| Model | Dimensions | Notes |
|-------|-----------|-------|
| `all-MiniLM-L6-v2` | 384 | Fast, less semantic depth |
| `all-mpnet-base-v2` | 768 | Balanced speed/quality |
| `intfloat/e5-large-v2` | 1024 | Best performance, captures storyline, tone, and theme |

Best embedding: **e5-large-v2** with `title + tagline + overview` concatenation.

### Class Imbalance Treatment
- Applied a **genre frequency cutoff of 3,000**, which keeps the 10 genres with more than 3,000 films in the notebook run
- Compared cutoff vs. weight rebalancing vs. both, cutoff alone performed best
- Threshold tuning: optimal decision threshold of **0.28** to balance precision/recall

---

## 🤖 Models

The classifier comparison was run on MiniLM-L6-v2 embeddings, cutoff 2,000, threshold 0.25 (the final model then switched to e5-large-v2 embeddings with Logistic Regression):

| Model | Macro F1 | Micro F1 | Training Time |
|-------|----------|----------|---------------|
| Logistic Regression | 0.5454 | 0.6014 | ~1 min |
| XGBoost | 0.5278 | 0.5965 | ~12 min |
| LightGBM | 0.5252 | 0.5929 | ~6 min |

**Why Logistic Regression won:** it trained about 12x faster than XGBoost (~1 min vs ~12 min) with higher Macro F1. Sentence embeddings such as e5-large-v2 produce 1,024-dim vectors where genre clusters tend to be close to linearly separable. Tree models split one feature at a time and need exponentially more splits to match what logistic regression captures in one hyperplane, with no accuracy gain.

---

## 📊 Final Results

**Best configuration:** `e5-large-v2` + `title + tagline + overview` + cutoff 3,000 + threshold 0.28 + Logistic Regression

| Metric | Score |
|--------|-------|
| Micro F1 | **0.6715** |
| Macro F1 | **0.6473** |

**Per-genre highlights:**
- Best: Documentary (0.795), Horror (0.744), Drama (0.738)
- Hardest: Adventure (0.502), heavily overlaps with Action, Drama, and Sci-Fi

---

## 🔮 Future Work

- Fine-tune e5-large-v2 on movie overviews with contrastive genre labels
- Test newer embeddings: GTE-large, BGE-M3, OpenAI text-embedding-3-large
- Explore BERT + classification head for joint multi-label learning
- Per-genre threshold tuning to recover recall on underrepresented labels

---

## 🛠️ Tech Stack

**Python** · **PyTorch** · **SentenceTransformers** · **scikit-learn** · **XGBoost** · **LightGBM** · **pandas** · **NumPy**

---

## 👥 Authors

**Dhana Karthikeya Ventrapragada**, Dominic, Ian, Patrick, Heesung  
UC Berkeley, Data Science Society (DSS) Decal, Spring 2026  
TA: Sameer · Tutor: Chris
