# Wafer Defect Classification (WM-811K subset)

This project sorts semiconductor wafer maps into 8 defect patterns. It first turns each wafer picture into numbers (engineered features), then trains a **Random Forest** as the baseline. An improved model is then built and compared against that baseline.

**All the code is in one Jupyter notebook: `Intel_Assessment.ipynb`.**

| File | What is in it |
|---|---|
| `Intel_Assessment.ipynb` | All code (every line commented), all charts, and the written answers to Parts 1–5 and the Bonus. It is already run, so every output is visible without running it again. |
| `README.md` (this file) | How to set up and run the notebook |
| `Summary Report.pdf` | **Summary report**: answers to every assessment question, with charts |
| `Model Evaluation Results.pdf` | **Model evaluation results**: all metrics, per-class tables, confusion matrices and charts |

---

## 1. Results in one table

| Metric (test set, 2,000 wafers, macro average) | Baseline (Random Forest) | Improved |
|---|---|---|
| Accuracy | 87.45% | **92.35%** |
| Precision | 87.52% | **92.39%** |
| Recall | 87.90% | **92.87%** |
| F1 Score | 87.61% | **92.58%** |

- **Baseline:** Random Forest (300 trees, default settings) on 59 features.
- **Improved:** 87 features, a tuned Random Forest and Gradient Boosting, combined by averaging their predicted probabilities (soft-voting ensemble).

---

## 2. Setup

You need **Python 3.10 or newer** and Jupyter. Jupyter Notebook, JupyterLab and VS Code all work.

### Step 1 – arrange the files

The notebook looks for the data in a folder called **`Intel_Assessment_Dec_2026`**, placed in the **same folder as the notebook**. It also writes all results inside that folder.

```
your-folder/
├── Intel_Assessment.ipynb
└── Intel_Assessment_Dec_2026/
    ├── WaferMap_train.pkl        (8,000 wafers)
    ├── WaferMap_test.pkl         (2,000 wafers)
    └── results/                  (created automatically when the notebook runs)
```

The folder name must be spelled exactly `Intel_Assessment_Dec_2026`. If the data files are not found, the first code cell stops with a message.

> **Want the data somewhere else?** Change one line in the first code cell (section 0. Setup):
> `ROOT_DIR = os.path.join(os.getcwd(), "Intel_Assessment_Dec_2026")`
> For example, use `ROOT_DIR = os.getcwd()` to keep the `.pkl` files right next to the notebook.

### Step 2 – install the libraries (once)

```bash
pip install numpy pandas scipy scikit-learn scikit-image matplotlib joblib jupyter
```

### Step 3 – open and run

```bash
jupyter notebook Intel_Assessment.ipynb
```

Then choose **Run → Run All Cells** from the menu. (In VS Code: open the file and click **Run All**.)

| Notebook part | Approximate time |
|---|---|
| Setup + Part 1 (EDA) | ~10 seconds |
| Part 2 – feature extraction | ~75 seconds (first run only; later runs load the saved features) |
| Part 2 – baseline model | ~45 seconds |
| Part 3 – improved model | **~10–12 minutes** (most of it is the hyper-parameter search) |
| **Total** | **~15–20 minutes** |

These times were measured on a 2-core computer. Most laptops will be faster.

---

## 3. What is inside the notebook

| Section | What it does |
|---|---|
| **0. Setup** | Imports, folder paths, data loading helpers, chart colours |
| **1. Part 1 – EDA** | Class counts, example wafers, average defect map per class, data-quality and lot-overlap checks, followed by the written answers |
| **2a. Feature extraction functions** | Code that turns a wafer map into 87 numbers: region density, Radon transform, blob geometry, radial rings, angle sectors, clustering, shape |
| **2b. Compute features** | Runs the feature code on all 10,000 wafers and saves the tables |
| **2c. Evaluation helpers** | Shared scoring code: accuracy, precision, recall, F1, confusion matrix |
| **2d. Baseline model** | Random Forest, 5-fold cross-validation grouped by lot, test-set scores, feature importance, followed by the written answers |
| **3. Part 3 – Improving the Model** | Six steps (A–F) compared fairly; best model chosen by cross-validation |
| **3b. Lot leakage check** | Test score split into lots seen vs not seen in training |
| **3c. Summary table** | Baseline vs improved, followed by the written answers |
| **Parts 4, 5, Bonus** | Written answers: metrics in a manufacturing setting, root-cause investigation, next steps |

**Every line of code has a comment** explaining what it does in plain English.

---

## 4. Files the notebook creates

Running the notebook creates `Intel_Assessment_Dec_2026/results/`:

```
results/
├── figures/                         all charts as PNG files
│   ├── 01_class_distribution.png … 05_wafer_size_distribution.png   (Part 1)
│   ├── confusion_matrix_baseline.png / confusion_matrix_improved.png
│   ├── feature_importance_baseline.png / feature_importance_improved.png
│   ├── improvement_steps_cv.png
│   └── per_class_f1_comparison.png
├── eda_summary.json                 numbers from Part 1
├── features_train.csv / features_test.csv   87 features per wafer
├── metrics_baseline.json / metrics_improved.json   headline metrics
├── per_class_metrics_*.csv          precision / recall / F1 for every class
├── confusion_matrix_*.csv           confusion matrices as tables
├── classification_report_*.txt      scikit-learn text reports
├── comparison_baseline_vs_improved.csv
├── per_class_comparison.csv
├── improvement_steps_cv.csv         cross-validation score of each step A–F
├── feature_importance_*.csv
├── lot_check.csv                    seen vs unseen lots
├── predictions_*.csv                true vs predicted class for each test wafer
└── model_baseline.joblib / model_improved.joblib   the trained models
```

---

## 5. Using a trained model on new wafers

Run this in a new cell at the end of the notebook, after *Run All*:

```python
import joblib                                                       # loads saved models
model = joblib.load(os.path.join(RESULTS_DIR, "model_improved.joblib"))  # load the improved model
new_df = load_split("test")                                         # any table with a 'waferMap' column
X_new = build_feature_table(new_df["waferMap"], extra=True)         # 87 features per wafer
print(model.predict(X_new)[:10])                                    # predicted class of the first 10 wafers
```

For the baseline model, use `model_baseline.joblib` with `extra=False` (59 features).

---

## 6. Reproducibility

- Every random step uses the seed `42`, so running the notebook again on the same computer gives the same numbers.
- On a **different computer or library version**, the Random Forest results (baseline and steps A–D) come out identical. **Gradient Boosting and the final ensemble can differ slightly** (in the third decimal place), because scikit-learn's Gradient Boosting can change a little between versions. The numbers in the reports are the ones saved in `Intel_Assessment.ipynb`.
- Library versions: scikit-learn ≥ 1.3, scikit-image ≥ 0.21, numpy, pandas, scipy, matplotlib, joblib.
