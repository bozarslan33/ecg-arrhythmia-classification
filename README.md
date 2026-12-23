# ECG arrhythmia classification

Can a model tell heartbeat types apart from the raw ECG signal? This project classifies single heartbeats from the MIT-BIH Arrhythmia Database into five classes and compares two approaches on the same data: hand-crafted features with classical machine learning, and the raw signal with neural networks.

## Data

The Kaggle version of MIT-BIH (shayanfazeli/heartbeat). Each row is one heartbeat of 187 samples, labelled N (normal), S (supraventricular ectopic), V (ventricular ectopic), F (fusion) or Q (unknown or paced). Normal beats make up most of the data, so the classes are very uneven. The data is not included here. Download mitbih_train.csv and mitbih_test.csv from Kaggle and put them next to the notebook.

## Method

- Exploratory analysis of the beats, then 13 features per beat (mean, standard deviation, R-peak amplitude, number of peaks, energy, skewness and others)
- Classical models on those features: logistic regression, SVM, decision tree, random forest, gradient boosting, k-nearest neighbours, naive Bayes and XGBoost, trained on a balanced subset of up to 2,500 beats per class
- MLP, 1D-CNN and LSTM on the raw 187 samples, trained on a set balanced to 5,000 beats per class
- All models compared by accuracy, weighted F1 and macro AUC on one balanced test set. The neural networks are also checked on the full test set

## Results

Balanced test set, sorted by accuracy:

| Model | Accuracy | Weighted F1 |
|---|---|---|
| 1D-CNN | 0.945 | 0.945 |
| MLP | 0.912 | 0.913 |
| XGBoost | 0.836 | 0.837 |
| Random forest | 0.836 | 0.836 |
| LSTM | 0.815 | 0.818 |
| k-nearest neighbours | 0.813 | 0.813 |
| Gradient boosting | 0.786 | 0.785 |
| Decision tree | 0.760 | 0.760 |
| SVM (RBF) | 0.753 | 0.754 |
| Logistic regression | 0.630 | 0.627 |
| Naive Bayes | 0.256 | 0.135 |

On the full, uneven test set the 1D-CNN reaches 0.965 accuracy, the MLP 0.908 and the LSTM 0.809. The 1D-CNN finds the ventricular and unknown classes well (recall 0.98 and 0.99), while supraventricular and fusion beats are the hardest (0.86 each).

- Balancing the training data matters more than the choice of model. Without it, the networks mostly predict the two largest classes, and the 1D-CNN scores 0.377 on the balanced test set instead of 0.945
- The best hand-crafted pipeline (XGBoost on 13 features) is about 11 points behind the 1D-CNN on the raw signal, but it trains in seconds and is easy to interpret
- Naive Bayes fails because the extracted features are strongly correlated, which breaks its independence assumption

These numbers come from a single run. The notebook is saved without outputs, so rerun it to reproduce them.

## Running it

pip install -r requirements.txt

Then open ECG_Arrhythmia_Classification.ipynb in Jupyter, Colab or Kaggle. The notebook looks for the CSV files under /kaggle/input first and in the current folder after that. The LSTM is the slowest part, a GPU helps.
