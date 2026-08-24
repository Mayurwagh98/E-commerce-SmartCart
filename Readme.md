# SmartCart Customer Segmentation

An unsupervised learning pipeline that clusters 2,240 retail customers into behavioral segments using RFM-style features, PCA, and K-Means / Agglomerative clustering.

---

## 1. Dataset

**File:** `smartcart_customers.csv`
**Shape:** 2,240 rows × 22 columns (this is the well-known "Customer Personality Analysis" dataset structure)

| Column | Meaning |
|---|---|
| `ID` | Unique customer identifier |
| `Year_Birth` | Birth year |
| `Education` | Education level (5 raw categories) |
| `Marital_Status` | Relationship status (8 raw categories, including junk values) |
| `Income` | Yearly household income |
| `Kidhome` / `Teenhome` | Number of children / teenagers at home |
| `Dt_Customer` | Date customer enrolled |
| `Recency` | Days since last purchase |
| `MntWines`, `MntFruits`, `MntMeatProducts`, `MntFishProducts`, `MntSweetProducts`, `MntGoldProds` | Amount spent (2 years) per product category |
| `NumDealsPurchases`, `NumWebPurchases`, `NumCatalogPurchases`, `NumStorePurchases` | Purchase counts by channel/promo |
| `NumWebVisitsMonth` | Website visits in the last month |
| `Complain` | Whether the customer complained in the last 2 years (0/1) |
| `Response` | Whether the customer accepted the last marketing campaign (0/1) |

Only one column has missing data: **`Income`, 24 nulls (1.07% of rows)**.

---

## 2. Pipeline Overview

```
Raw CSV (2240 × 22)
   │
   ▼
Missing value imputation (Income → median)
   │
   ▼
Feature Engineering (Age, Tenure, Total_Spending, Total_Children, Education, Living_With)
   │
   ▼
Drop redundant/raw columns → 2240 × 15
   │
   ▼
Outlier removal (Age < 90, Income < 600000) → 2236 × 15
   │
   ▼
One-Hot Encoding (Education, Living_With) → 2236 × 18
   │
   ▼
Standard Scaling (z-score, mean 0 / std 1)
   │
   ▼
PCA → 3 components (44.95% variance explained)
   │
   ▼
K selection (Elbow method + Silhouette score)
   │
   ▼
Clustering: K-Means (k=4) & Agglomerative/Ward (k=4)
   │
   ▼
Cluster characterization (means per cluster, scatter/count plots)
```

---

## 3. Step-by-Step Logic

### 3.1 Imports
```python
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
```
Standard data-handling and visualization stack. `sklearn` modules are imported later, closer to where they're used (encoder, scaler, PCA, KMeans, AgglomerativeClustering, silhouette_score), and `kneed` is used for automatic elbow detection.

### 3.2 Load Data & Initial Inspection
```python
df = pd.read_csv("smartcart_customers.csv")
df.head()
df.shape        # (2240, 22)
df.isnull().sum()
```
This confirms row/column counts and locates the only column with nulls (`Income`, 24 missing).

### 3.3 Handle Missing Values
```python
df["Income"] = df["Income"].fillna(df["Income"].median())
```
**Why median, not mean:** Income is right-skewed (max value in the raw data is 666,666 against a median of ~51,381), so the mean would be pulled upward by outliers. Median imputation is a simple, distribution-robust default for a numeric column with <2% missing — good enough here, though it does artificially inflate the density of customers sitting exactly at the median.

### 3.4 Feature Engineering
This is where most of the real modeling work happens — raw columns are transformed into features that actually describe *customer behavior* rather than just demographics.

**Age**
```python
df["Age"] = 2026 - df["Year_Birth"]
```
Derived from `Year_Birth`. Note: the notebook hardcodes `2026` as "today." This means the notebook is not date-safe — it silently gives wrong ages once run in any other year unless updated. It also produces some legitimately old/invalid ages (three customers land above age 90 — see outlier step).

**Customer Tenure**
```python
df["Dt_Customer"] = pd.to_datetime(df["Dt_Customer"], dayfirst=True)
reference_date = df["Dt_Customer"].max()
df["Customer_Tenure_Days"] = (reference_date - df["Dt_Customer"]).dt.days
```
Rather than anchoring tenure to "today" (which would conflate two unrelated things — how long the *dataset* is old, and how long the *customer* has been enrolled), tenure is measured relative to the most recent enrollment date in the dataset itself (**2014-06-29**, with the earliest enrollment being 2012-07-30). This is the correct approach for a static historical dataset — it keeps tenure meaningful and stable regardless of when the notebook is re-run.

**Total Spending**
```python
df["Total_Spending"] = df["MntWines"] + df["MntFruits"] + df["MntMeatProducts"] + df["MntFishProducts"] + df["MntSweetProducts"] + df["MntGoldProds"]
```
Collapses six granular spend-by-category columns into one aggregate "wallet size" feature. This is a deliberate dimensionality/noise-reduction choice — it sacrifices category-level granularity (e.g., you lose "wine lover" vs "meat lover" as a distinguishing signal) in exchange for a single strong, interpretable spending signal that clustering can key on.

**Total Children**
```python
df["Total_Children"] = df["Kidhome"] + df["Teenhome"]
```
Merges "kids at home" and "teens at home" into one household-size proxy.

**Education (re-bucketing)**
```python
df["Education"] = df["Education"].replace({
    "Basic": "Undergraduate", "2n Cycle": "Undergraduate",
    "Graduation": "Graduate",
    "Master": "Postgraduate", "PhD": "Postgraduate"
})
```
Raw data has 5 education categories (`Graduation` 1127, `PhD` 486, `Master` 370, `2n Cycle` 203, `Basic` 54). These are consolidated into 3 ordinal-ish tiers: Undergraduate (257), Graduate (1127), Postgraduate (856). This reduces one-hot dimensionality from 5 to 3 columns and groups rare/ambiguous categories (`Basic`, `2n Cycle` — genuinely unclear without a data dictionary) with the nearest sensible tier.

**Marital Status → Living Situation**
```python
df["Living_With"] = df["Marital_Status"].replace({
    "Married": "Partner", "Together": "Partner",
    "Single": "Alone", "Divorced": "Alone",
    "Widow": "Alone", "Absurd": "Alone", "YOLO": "Alone"
})
```
Raw `Marital_Status` has 8 values, including two clearly junk/joke entries (`Absurd`, 2 rows; `YOLO`, 2 rows). Rather than dropping these 4 rows, they're folded into `Alone`, which keeps the sample size intact but is a judgment call — `Absurd`/`YOLO` likely mean "prefer not to say" or "single," not necessarily "living alone." With only 4 rows total the impact on clustering is negligible either way.

### 3.5 Drop Columns
```python
cols = ["ID", "Year_Birth", "Marital_Status", "Kidhome", "Teenhome", "Dt_Customer"]
spending_cols = ["MntWines", "MntFruits", "MntMeatProducts", "MntFishProducts", "MntSweetProducts", "MntGoldProds"]
cols_to_drop = cols + spending_cols
df_cleaned = df.drop(columns=cols_to_drop)
```
Two categories of drops, for two different reasons:
- **Identifiers/raw source columns** (`ID`, `Year_Birth`, `Marital_Status`, `Kidhome`, `Teenhome`, `Dt_Customer`) — these have all been superseded by engineered features (`Age`, `Living_With`, `Total_Children`, `Customer_Tenure_Days`) or carry no clustering signal (`ID`).
- **Raw spend columns** — dropped because they're now redundant with `Total_Spending`. Keeping both would double-count spending signal and bias distance-based clustering toward whichever dimension has more correlated columns.

Result: **2240 rows × 15 columns.**

### 3.6 Outlier Handling
```python
sns.pairplot(df_cleaned[cols])   # visual inspection

df_cleaned = df_cleaned[(df_cleaned["Age"] < 90)]
df_cleaned = df_cleaned[(df_cleaned["Income"] < 600_000)]
```
A pairplot is used for visual inspection before applying hard thresholds. Verified against the actual data:
- **3 rows** have `Age >= 90` (max age in raw data is 133 — i.e., someone born in 1893, almost certainly a data entry error).
- **1 row** has `Income >= 600,000` (666,666 — an extreme outlier against a median of ~51,381).

Net effect: 2240 → **2236 rows** (4 rows dropped, 0.18% of the data). These are hardcoded thresholds, not statistically derived ones (e.g., not IQR- or z-score-based) — they work here because the outliers are so extreme they're obvious on a scatter/pairplot, but the thresholds are dataset-specific and wouldn't generalize automatically to a different data pull.

### 3.7 Correlation Heatmap
```python
corr = df_cleaned.corr(numeric_only=True)
sns.heatmap(corr, annot=True, annot_kws={"size": 6}, cmap="coolwarm")
```
Sanity-check step — surfaces which numeric features move together (e.g., `Income` and `Total_Spending` are expected to correlate) before scaling and clustering. This is diagnostic only; no features are removed based on the heatmap output in this notebook.

### 3.8 Encoding
```python
ohe = OneHotEncoder()
cat_cols = ["Education", "Living_With"]
enc_cols = ohe.fit_transform(df_cleaned[cat_cols])
enc_df = pd.DataFrame(enc_cols.toarray(), columns=ohe.get_feature_names_out(cat_cols), index=df_cleaned.index)
df_encoded = pd.concat([df_cleaned.drop(columns=cat_cols), enc_df], axis=1)
```
**Why one-hot and not label/ordinal encoding:** clustering algorithms are distance-based (Euclidean, in this case via PCA + KMeans/Ward). Label-encoding `Education` as 0/1/2 would imply a numeric distance between categories that doesn't reflect any real geometric relationship the algorithm should assume equal weighting on — one-hot avoids implying false ordinality. Note `Living_With` produces 2 columns (`Alone`, `Partner`) since it's binary, and `Education` produces 3.

Result: **2236 rows × 18 columns.**

### 3.9 Scaling
```python
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```
**Why scaling is mandatory here:** `Income` ranges into the tens of thousands, `Total_Spending` into four figures, while one-hot columns are strictly 0/1. Without scaling, Income and Spending would dominate the Euclidean distance calculation purely due to their larger numeric magnitude — not because they're more important. `StandardScaler` puts every feature on mean-0/std-1 footing so PCA and clustering weight them fairly.

### 3.10 Dimensionality Reduction (PCA)
```python
pca = PCA(n_components=3)
X_pca = pca.fit_transform(X_scaled)
```
Verified explained variance ratio: **[0.232, 0.114, 0.104]** — the 3 components together explain **~44.95%** of total variance.

**Why PCA before clustering:**
1. **Curse of dimensionality** — with 18 features, Euclidean distances become less meaningful (points tend to become equidistant), which hurts K-Means/Ward.
2. **Enables visualization** — reducing to 3 components allows a 3D scatter plot of the customer base, which wouldn't be possible in 18-D space.
3. **Denoising** — the components with the least variance often correspond to noise rather than signal.

**Worth flagging honestly:** at ~45% cumulative explained variance, more than half the original variance in the data is *not* captured by these 3 components. That's a meaningful information loss, and it's on the low side for a PCA step feeding into clustering — this was a deliberate trade for visualizability rather than the variance-maximizing choice (e.g., choosing k via a 90-95% variance threshold would have needed considerably more components).

### 3.11 Choosing K

**Elbow Method**
```python
wcss = []
for k in range(1, 11):
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit_predict(X_pca)
    wcss.append(kmeans.inertia_)

knee = KneeLocator(range(1, 11), wcss, curve="convex", direction="decreasing")
optimal_k = knee.elbow
```
Verified WCSS curve: `[18093, 10761, 8830, 6651, 5006, 4396, 3858, 3207, 3025, 2651]` for k=1..10.
`KneeLocator` identifies the elbow at **k = 4**.

**Silhouette Score**
```python
scores = []
for k in range(2, 11):
    kmeans = KMeans(n_clusters=k, random_state=42)
    labels = kmeans.fit_predict(X_pca)
    scores.append(silhouette_score(X_pca, labels))
```
Verified silhouette scores for k=2..10: `[0.372, 0.308, 0.358, 0.400, 0.399, 0.403, 0.405, 0.401, 0.403]`.

**This is the one place the notebook's own evidence contradicts its final choice.** The silhouette score is actually *lowest at k=4* (0.400) among k≥4, and it keeps climbing to its true maximum at **k=8 (0.405)** — though the difference between k=4 and k=8 is small (0.005) and well within the kind of margin where cluster stability, not the metric alone, should decide. The notebook computes both metrics, plots them combined, but never reconciles the two — it picks **k=4** in the clustering step purely on the elbow result and doesn't discuss why silhouette (a generally more reliable metric for over-round cluster shapes) is being overridden. k=4 is defensible for business interpretability (4 segments is easy to act on; 8 may be over-fragmented for a marketing team), but that's a business-judgment reason, not a data-driven one, and the notebook doesn't state it.

### 3.12 Clustering
```python
kmeans = KMeans(n_clusters=4, random_state=42)
labels_kmeans = kmeans.fit_predict(X_pca)

agg_clf = AgglomerativeClustering(n_clusters=4, linkage="ward")
labels_agg = agg_clf.fit_predict(X_pca)
```
Both algorithms are run at k=4 and compared visually via 3D scatter plots colored by label.

- **K-Means**: centroid-based, fast, assumes roughly spherical/convex clusters. Verified cluster sizes: `{0: 710, 1: 426, 2: 642, 3: 458}`.
- **Agglomerative (Ward linkage)**: hierarchical, merges clusters to minimize within-cluster variance at each step, tends to produce more balanced, compact clusters than K-Means on some data. Verified cluster sizes: `{0: 905, 1: 534, 2: 444, 3: 353}`.

**Why run both:** this is a cross-validation-by-eye step — if two structurally different algorithms agree on roughly the same grouping, that's a weak signal the clusters are "real" rather than an artifact of one algorithm's geometric assumptions. The notebook doesn't quantify agreement (e.g., no Adjusted Rand Index between the two label sets) — the comparison is visual only (side-by-side 3D scatter plots).

**Final segmentation used for characterization is the Agglomerative (Ward) result** — the `X["cluster"]` column is assigned from `labels_agg`, not `labels_kmeans`.

### 3.13 Cluster Characterization
```python
X["cluster"] = labels_agg
sns.countplot(x=X["cluster"], palette=pal, hue=X["cluster"])
sns.scatterplot(x=X["Total_Spending"], y=X["Income"], hue=X["cluster"], palette=pal)
cluster_summary = X.groupby("cluster").mean()
```
Computes per-cluster feature means to interpret what each numeric cluster ID actually represents in human terms (this is the step that turns "cluster 2" into "budget-conscious singles," etc.).

**Caveat:** cluster IDs (0, 1, 2, 3) are assigned arbitrarily by the algorithm — they carry no inherent order or ranking. Re-running with a different `random_state`, or even the exact same settings on a different sklearn version, could reshuffle which segment gets labeled 0 vs 3. Don't treat "Cluster 0" as a stable, portable label outside this specific run.

---

## 4. Tools & Why They Were Chosen

| Tool | Role | Why this one |
|---|---|---|
| `pandas` | Data loading, cleaning, feature engineering | Standard for tabular manipulation |
| `matplotlib` / `seaborn` | Visualization (pairplots, heatmaps, scatter, 3D plots) | Seaborn for statistical plots (pairplot, heatmap, countplot) with less boilerplate than raw matplotlib; matplotlib underneath for the 3D projection |
| `sklearn.preprocessing.OneHotEncoder` | Encode `Education`, `Living_With` | Avoids implying false ordinal relationships between categories |
| `sklearn.preprocessing.StandardScaler` | Normalize feature scale | Required before any Euclidean-distance-based method (PCA, K-Means, Ward) |
| `sklearn.decomposition.PCA` | Reduce 18 dims → 3 | Mitigates curse of dimensionality, enables 3D visualization |
| `kneed.KneeLocator` | Automatic elbow detection | Removes subjectivity from reading the WCSS elbow plot by eye |
| `sklearn.metrics.silhouette_score` | Validate cluster separation quality | Cross-check against the elbow method (see caveat in §3.11 — this check was computed but not actually acted on) |
| `sklearn.cluster.KMeans` | Primary clustering algorithm | Fast, well-understood, standard baseline |
| `sklearn.cluster.AgglomerativeClustering` (Ward) | Secondary clustering algorithm | Cross-check against K-Means; Ward linkage minimizes within-cluster variance, similar objective to K-Means but different mechanism |

---

## 5. Known Gaps / Things To Fix Before Production Use

- **Hardcoded "current year" (`2026`)** for age calculation — breaks silently if reused later; should use `datetime.now().year` or, better, a fixed reference date matching the dataset's actual collection period.
- **Silhouette-vs-elbow disagreement not reconciled** — k=4 was chosen despite silhouette peaking at k=8. If this segmentation drives real marketing spend, that choice needs an explicit business justification, not just an elbow plot.
- **Outlier thresholds are hardcoded, not statistically derived** — fine for this exact dataset (outliers are extreme and obvious), fragile if the pipeline is rerun on a fresh data pull with different outlier severity.
- **No train/holdout split or stability check** — clustering is run once on the full dataset with a fixed `random_state=42`. There's no check for whether the same 4 segments emerge under bootstrap resampling or a different seed, which matters if this is going into a repeatable business process rather than a one-off analysis.
- **`Absurd` / `YOLO` marital status values folded into `Alone`** — a minor, low-impact judgment call (4 rows total) but not documented as an assumption in the notebook itself.
- **K-Means vs Agglomerative agreement is only checked visually**, not with a quantitative metric like Adjusted Rand Index.
- **PCA retains only ~45% of variance** — a deliberate trade for 3D visualizability, but worth knowing if someone downstream assumes the clusters reflect "most" of the customer variation.

---

## 6. Summary — E-commerce Customer Segmentation System

The pipeline reduces 2,236 customers (post-cleaning) across 18 standardized features down to 3 principal components, then groups them into **4 segments** using Agglomerative (Ward) clustering. Verified per-cluster averages:

| Metric | Cluster 0 (n=905) | Cluster 1 (n=534) | Cluster 2 (n=444) | Cluster 3 (n=353) |
|---|---|---|---|---|
| **Income** | $39,681 | $72,808 | $36,960 | $70,723 |
| **Total Spending (2yr)** | $222 | $1,237 | $166 | $1,190 |
| **Total Children** | 1.24 | 0.51 | 1.27 | 0.46 |
| **Living With** | Partner (100%) | Partner (100%) | Alone (99%) | Alone (100%) |
| **Store Purchases** | 4.14 | 8.66 | 3.62 | 8.43 |
| **Web Visits/Month** | 6.31 | 3.58 | 6.66 | 3.73 |
| **Campaign Response Rate** | 7.6% | 16.7% | 14.2% | 32.0% |

### Segment interpretation (derived from the table above)

```
                         HIGH SPENDING ($1,100-1,240)
                                   │
        ┌──────────────────────────┴──────────────────────────┐
        │                                                      │
  Cluster 1 (n=534)                                     Cluster 3 (n=353)
  "Affluent Partnered"                                  "Affluent Singles"
  Income: $72.8K | Kids: 0.5                            Income: $70.7K | Kids: 0.5
  Living: Partner                                       Living: Alone
  Response rate: 16.7%                                  Response rate: 32.0%  ← best target
        │                                                      │
════════╪══════════════════════════════════════════════════════╪════════
        │                                                      │
  Cluster 0 (n=905)                                     Cluster 2 (n=444)
  "Budget Partnered Families"                           "Budget Singles"
  Income: $39.7K | Kids: 1.24                           Income: $37.0K | Kids: 1.27
  Living: Partner                                       Living: Alone
  Response rate: 7.6%  ← weakest target                 Response rate: 14.2%
        │                                                      │
        └──────────────────────────┬──────────────────────────┘
                                   │
                         LOW SPENDING ($165-220)
```

The two axes that actually separate these clusters are **spending power** (top vs bottom of the chart — driven by Income) and **household composition** (left vs right — Partner vs Alone, which also tracks with number of children). Store-based shopping and campaign responsiveness both rise sharply with spending power; web visit frequency moves the opposite way (lower-income segments browse more but convert less).

**Practical read:** Cluster 3 (affluent, living alone) is the strongest marketing target by response rate at 32%, more than 4x Cluster 0's 7.6% — but this reads the current 4-cluster choice at face value. Given §3.11's finding that silhouette score actually prefers 8 clusters, it's worth testing whether Cluster 3 or Cluster 1 splits further into more actionable sub-segments before locking a campaign budget to this exact 4-way split.