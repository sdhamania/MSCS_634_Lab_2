# MSCS 634 — Lab 2: KNN and Radius Neighbors on the Wine Dataset

## Purpose

This lab explores how parameter choices affect classification performance for **K-Nearest Neighbors (KNN)** and **Radius Neighbors (RNN)** using scikit-learn’s Wine dataset (3 wine classes, 13 chemical features). Models are trained on an 80/20 stratified train–test split, accuracies are recorded across parameter grids, and trends are visualized for comparison.

## Key Insights

- **KNN:** Test accuracy rose from \(k=1\) (~77.8%) to \(k=5\) (~80.6%) and then stayed flat through \(k=11, 15, 21\). A slightly larger neighborhood reduced sensitivity to local noise compared with 1-NN.
- **RNN:** Accuracy was highest at radius \(350\) (~72.2%) and declined as the radius grew to \(600\) (~66.7%). Larger radii pull in more distant points and can blur class boundaries.
- **Comparison:** Across the tested ranges, **KNN outperformed RNN** on this dataset. KNN’s fixed neighbor count adapts better when sample density varies; RNN’s fixed radius is more sensitive to feature scale and density.
- **Preference:** Use **KNN** as a practical default when tuning \(k\) is enough. Prefer **RNN** when a fixed geometric distance is meaningful or when you want to flag points with no neighbors inside the radius—after careful radius selection (and usually feature scaling).

## Challenges and Decisions

- **Feature scale:** Wine features are on very different scales (e.g., proline vs. hue). Distances are dominated by large-magnitude features, which is why the lab’s large radius values (\(350\)–\(600\)) are needed for RNN. Scaling was intentionally not applied so results follow the assignment’s raw-feature setup.
- **Stratified split:** A stratified 80/20 split (`random_state=42`) was used to keep class proportions similar in train and test sets on this modest dataset (178 samples).
- **Odd \(k\) values:** Odd \(k\) values were used as specified to avoid majority-vote ties in multiclass KNN.

## Files

| File | Description |
|------|-------------|
| `MSCS_634_Lab_2_KNN_RNN.ipynb` | Jupyter notebook with data prep, KNN/RNN experiments, plots, and discussion |
| `README.md` | Lab summary and insights |

## How to Run

```bash
pip install scikit-learn matplotlib pandas jupyter
jupyter notebook MSCS_634_Lab_2_KNN_RNN.ipynb
```
