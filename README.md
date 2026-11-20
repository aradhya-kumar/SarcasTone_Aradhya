# 🎭 SarcasTone: Multimodal Sarcasm Detection Using Text and Speech Prosody

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-orange.svg)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/HuggingFace-BERT-yellow.svg)](https://huggingface.co/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Interactive%20UI-FF4B4B.svg)](https://streamlit.io/)
[![Dataset](https://img.shields.io/badge/Dataset-MUStARD%20%7C%20MUStARD%2B%2B-green.svg)](https://github.com/soujanyaporia/MUStARD)

> **College Final-Year NLP Project**  
> Jointly analyzing **textual semantics** and **acoustic speech prosody** to detect sarcasm when words and tone contradict each other.

---

## 📌 1. Project Overview

Sarcasm is an inherently multimodal communicative act where the intended meaning differs sharply from the literal phrasing. Standard NLP classifiers (e.g. BERT) frequently misclassify sarcastic utterances because they rely exclusively on lexical cues. A sentence such as:
$$\text{"Oh, wonderful! That is just what I needed today."}$$
contains positive vocabulary and appears sincere in text alone. However, an auditory listener immediately recognizes sarcasm through **speech prosody**—marked by pitch fluctuations, exaggerated vocal energy, prolonged pauses, and a drawn-out tempo.

**SarcasTone** combines:
1. **Textual Representations:** Extracted via fine-tuned `bert-base-uncased` (768-dimensional contextual embeddings).
2. **Speech Prosody Features:** 566 statistical features capturing mean and standard deviation across utterance frames for fundamental frequency (F0 pitch), vocal intensity (energy), MFCCs, and spectral flux.

---

## 📊 2. Master Benchmark Results (5-Fold Cross-Validation)

All models were evaluated using strict, leak-free **5-fold cross-validation** across **682 verified dialogues** from the MUStARD benchmark (*The Big Bang Theory*, *Friends*).

| Model | Modality | Fusion Paradigm | Accuracy | Precision | Recall | F1-Score | Status / Role |
|---|---|---|---|---|---|---|---|
| **Text-only BERT** | Text | None | 66.72% | 68.39% | 62.44% | 65.06% | Baseline |
| **Audio-only MLP** | Audio | None | 67.63% | 67.92% | 68.88% | 67.92% | Baseline |
| **Baseline Concat** | Multimodal | Naive Stacking | 66.87% | 67.01% | 65.46% | 66.18% | Baseline (Underperformed Audio) |
| **Late Fusion ($\alpha=0.5$)** | Multimodal | Decision Softmax Ensemble | **69.96%** | **72.16%** | 66.96% | **68.92%** | 🥇 **Best Overall Accuracy & F1** |
| **Gated Fusion** | Multimodal | Learned Dynamic Sigmoid Gate | **68.49%** | 68.41% | 69.65% | **68.64%** | 🥈 **Best End-to-End Deep Model** |
| **Incongruity Fusion** | Multimodal | Subspace $|T-A|, T \odot A$ | 64.23% | 60.96% | **79.72%** | 68.20% | 🎯 **Highest Sarcasm Sensitivity** |

---

## 🧠 3. Key Scientific Findings

1. **The Modality Dominance Problem in Naive Concatenation:**
   Naive concatenation ($[T; A] \rightarrow \text{MLP}$) achieved only **66.87%**, failing to beat the standalone Audio MLP (67.63%). During joint backpropagation on ~545 training samples, the 110M parameter BERT gradients overwhelmed the loss function, treating acoustic features as secondary noise.
2. **Late Fusion Resolves Gradient Fighting (+2.33% over Audio):**
   By training the text and audio models independently to their respective optima and combining their calibrated decision probabilities ($P_{\text{fused}} = 0.5 P_{\text{audio}} + 0.5 P_{\text{bert}}$), Late Fusion achieved the top score of **69.96% Accuracy** and **68.92% F1-score**.
3. **Gated Multimodal Fusion Enables Deep Synergy:**
   By projecting both modalities into a shared 128-dimensional subspace and applying a learned sigmoid gate $\mathbf{z} = \sigma(\mathbf{W}_g [\mathbf{T}_p; \mathbf{A}_p] + \mathbf{b}_g)$, the network adaptively scales text vs. tone, achieving **68.49% Accuracy** and peaking at **75.74%** in Fold 1.
4. **Incongruity Modeling Drives Sarcasm Recall (~80%):**
   Explicitly feeding the contradiction vector $|\mathbf{T}_p - \mathbf{A}_p|$ made the classifier sensitive to vocal modulation, catching nearly **8 out of 10 sarcastic lines (79.72% Recall)**.

---

## 🚀 4. Quickstart Guide

### 1. Launch the Streamlit Web Application (Local Demo)
Run the 1-click launcher script:
```bash
./run_app.sh
```
Or directly with Streamlit:
```bash
streamlit run app.py
```
Open **`http://localhost:8501`** to interact with:
- **Dialogue Explorer:** Browse 682 utterances and view simultaneous multi-model predictions.
- **Modality Conflict Detector:** Identifies cases where text and voice tone contradict each other.
- **Interactive "What-If" Prosody Simulator:** Sliders for pitch variation, vocal energy, and pauses demonstrate how vocal delivery flips sentence polarity in real time.

### 2. Google Colab Training Notebook
To inspect or rerun the training pipeline on GPU:
- Open [`SarcasTone_Experiments.ipynb`](file:///Users/nihal/Documents/SarcasTone/SarcasTone_Experiments.ipynb) in Google Colab.
- Contains the complete, self-contained implementation of all three improved fusion experiments.

---

## 📁 5. Directory Structure

```
SarcasTone/
├── app.py                                   # Streamlit interactive web application
├── run_app.sh                               # 1-click launcher script for macOS/Linux
├── SarcasTone_IEEE_Research_Paper.pdf       # 7-page publication-grade IEEE research paper
├── SarcasTone_Executive_Presentation.pptx   # 10-slide executive widescreen slide deck
├── FINAL_PROJECT_REPORT_AND_DOCUMENTATION.md# Comprehensive academic project report
├── SarcasTone_Experiments.ipynb             # Google Colab training notebook
├── colab_data/                              # Verified dataset files
│   ├── verified_multimodal.csv              # 682 dialogue utterances and metadata
│   ├── verified_multimodal_audio.npz        # 566 acoustic prosody features
│   └── verified_folds.p                     # 5 non-overlapping cross-validation splits
├── benchmark_audio_clips/                   # 10 human-spoken benchmark dialogue WAV clips
├── results/                                 # Consolidated 5-fold cross-validation CSV logs
│   ├── all_models_summary.csv               # Master comparison table
│   ├── late_fusion_results.csv              # Experiment 1 metrics
│   └── bert_text_only_results.csv           # Text baseline metrics
└── src/                                     # Core modular Python packages
    ├── models.py                            # PyTorch model definitions
    ├── late_fusion_experiment.py            # Late fusion evaluation engine
    └── train_improved_multimodal.py         # Gated & Incongruity training engine
```

---

## 📚 6. References & Benchmarks
- Castro, S., Hazarika, D., Cadórniga, V., et al. (2019). *Towards Multimodal Sarcasm Detection (An _Obviously_ Perfect Paper)*. Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics (ACL 2019).
- Ray, A., Kumar, S., Mishra, P., et al. (2022). *MUStARD++: A Multimodal Sarcasm Detection Dataset with Sarcasm Types and Emotional Valence*. Proceedings of EMNLP 2022.

