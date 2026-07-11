# Binary Anomaly Detection in Crowd Behaviour

This project focuses on binary anomaly detection in crowd behaviour using motion-based computer vision techniques. The goal is to classify video frames as either **normal** or **anomalous** by analysing movement patterns between consecutive frames.

The project uses the **UCSD Ped1 Anomaly Detection Dataset** and compares classical computer vision and machine learning approaches, including frame differencing, optical flow, blob analysis, rule-based detection, temporal persistence, and Isolation Forest.

---

## Project Overview

Crowd anomaly detection is an important task in computer vision because abnormal behaviour in public spaces may indicate unusual or potentially dangerous situations. In this project, anomalies are detected at frame level using numerical motion-based features extracted from consecutive video frames.

Instead of using a heavy deep learning model, this project focuses on interpretable and computationally lighter methods. This makes the approach easier to understand, easier to evaluate, and more suitable for limited hardware resources.

---

## Main Objectives

The main objectives of this project are:

- Load and process video frames from the UCSD Ped1 dataset.
- Extract motion-based features using frame differencing, optical flow, and blob analysis.
- Build a rule-based anomaly detector using thresholds derived from normal motion behaviour.
- Apply temporal persistence to reduce unstable frame-by-frame predictions.
- Train and evaluate an Isolation Forest model as an unsupervised anomaly detection baseline.
- Compare all methods using precision, recall, F1-score, and balanced accuracy.

---

## Project Pipeline

The general workflow of the project is shown below:

![Project Pipeline](figures/project_pipeline_diagram_redesigned.png)

The pipeline starts with video frames, applies preprocessing and motion analysis, extracts numerical features, applies detection methods, and finally evaluates the results using standard classification metrics.

---

## Methods Used

The project evaluates four main detection approaches:

1. **Raw Rule-Based Detector**  
   A manually designed detector that classifies frames as anomalous when selected motion-based features exceed threshold values.

2. **Persistent Rule-Based Detector**  
   An improved version of the rule-based detector that only confirms anomalies when suspicious behaviour appears within a short temporal window.

3. **Raw Isolation Forest**  
   An unsupervised machine learning model trained on extracted motion features to identify unusual feature patterns.

4. **Persistent Isolation Forest**  
   A temporally smoothed version of Isolation Forest predictions using the same persistence idea.

---

## Motion-Based Features

The project extracts 16 motion-based features from consecutive frames. These features are grouped into three main categories:

![Motion Feature Groups](figures/motion_feature_groups.png)

The extracted features describe:

- amount of pixel-level motion,
- optical flow magnitude and direction,
- size and number of moving regions,
- sudden changes in movement,
- irregularity of motion patterns.

---

## Final Results

The final comparison on the UCSD Ped1 test set is shown below:

![Final Model Comparison](figures/final_model_comparison_chart.png)

| Model | Precision | Recall | F1-score | Balanced Accuracy |
|---|---:|---:|---:|---:|
| Raw Rule-Based Detector | 0.8518 | 0.2894 | 0.4320 | 0.6123 |
| Persistent Rule-Based Detector | 0.8485 | 0.3221 | 0.4669 | 0.6240 |
| Raw Isolation Forest | 0.9339 | 0.1470 | 0.2541 | 0.5668 |
| Persistent Isolation Forest | 0.9397 | 0.1624 | 0.2770 | 0.5745 |

The **Persistent Rule-Based Detector** achieved the best anomaly F1-score and balanced accuracy in this project. This suggests that temporal persistence helped improve the stability of the rule-based detection approach.

The Isolation Forest methods achieved higher precision, but their recall was lower. This means that they produced fewer false alarms, but missed more true anomaly frames.

---

## Precision-Recall Trade-off

The following figure shows the trade-off between precision and recall for the evaluated methods:

![Precision Recall Trade-off](figures/precision_recall_tradeoff.png)

This is important because anomaly detection often requires balancing false alarms and missed anomalies. A high-precision method is conservative, while a higher-recall method detects more anomalies but may increase false positives.

---

## Repository Structure

```text
Binary-Anomaly-Detection-Crowd-Behaviour/
│
├── notebooks/
│   └── Final Jupyter notebook with full project code
│
├── reports/
│   ├── Full project report in PDF format
│   ├── Full project report in DOCX format
│   ├── LaTeX project ZIP
│   └── PowerPoint presentation
│
├── figures/
│   ├── project_pipeline_diagram_redesigned.png
│   ├── motion_feature_groups.png
│   ├── final_model_comparison_chart.png
│   ├── precision_recall_tradeoff.png
│   └── anomaly_f1_score_comparison.png
│
├── results/
│   ├── final/
│   ├── metrics/
│   ├── confusion_matrices/
│   ├── thresholds/
│   └── error_analysis/
│
├── src/
├── README.md
├── requirements.txt
├── .gitignore
└── LICENSE
```

---

## Dataset

This project uses the **UCSD Ped1 Anomaly Detection Dataset**.

The dataset is **not included** in this repository because it may be large and should be downloaded separately from the original source or from a public dataset mirror.

Expected dataset characteristics used in this project:

- 34 training sequences
- 36 testing sequences
- 200 frames per sequence
- 199 feature rows per sequence, because features are extracted between consecutive frames

---

## How to Run the Project

> Note: If GitHub does not render the notebook preview correctly, please download the notebook and open it locally with Jupyter Notebook, VS Code, or Google Colab.

### 1. Clone the repository

```bash
git clone https://github.com/Teodor4style/Binary-Anomaly-Detection-Crowd-Behaviour.git
cd Binary-Anomaly-Detection-Crowd-Behaviour
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Download the dataset

Download the UCSD Ped1 dataset separately and place it in a local dataset folder.

The dataset path may need to be updated inside the notebook depending on where the dataset is stored on your computer or Google Drive.

### 4. Run the notebook

Open the notebook using Jupyter Notebook, JupyterLab, VS Code, or Google Colab.

```bash
jupyter notebook
```

Then run the notebook cells in order.

---

## Technologies Used

- Python
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Jupyter Notebook / Google Colab

---

## Key Findings

The project showed that motion-based feature extraction can be used for binary anomaly detection in crowd behaviour. The best performing method was the Persistent Rule-Based Detector, which improved the anomaly F1-score compared to the raw rule-based detector.

The results also showed that Isolation Forest achieved very high precision but low recall. This means that it was more conservative and detected fewer anomaly frames overall.

Overall, the project demonstrates that classical computer vision methods can still provide useful and interpretable results for anomaly detection tasks, especially when computational resources are limited.

---

## Limitations

Some limitations of this project include:

- The approach depends on the quality of motion-based features.
- Rule-based methods require threshold selection.
- Optical flow can be affected by noise and camera conditions.
- The model does not understand the semantic meaning of the scene.
- Deep learning approaches such as ConvLSTM were not fully used because of hardware limitations.
- The results are specific to the UCSD Ped1 dataset and may not generalize perfectly to all real-world crowd scenarios.

---

## Future Work

Possible improvements include:

- Testing the approach on additional anomaly detection datasets.
- Using object detection or tracking to analyse individual pedestrians.
- Comparing with additional models such as One-Class SVM or Autoencoders.
- Applying deep learning models such as ConvLSTM or 3D CNNs when stronger hardware is available.
- Improving temporal modelling beyond simple persistence rules.
- Developing a real-time anomaly detection pipeline.

---

## Author

**Theodoros Liatsis**

MSc Data Science and Intelligent Analytics  
FH Kufstein Tirol

---

## License

This project is provided for academic and educational purposes.
