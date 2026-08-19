# Indic Language Identification from Speech

This project was developed as part of the **Neural Networks and Translational Informatics (NNTI)** course.

## Overview

Deep learning-based spoken language identification using the **MMS-300M** multilingual speech model to classify recordings across 22 Indic languages.

## Dataset

NNTI speech dataset containing audio recordings from **22 Indic languages**.

## Model

- **facebook/mms-300m**
- Fine-tuned for multilingual spoken language classification

## Tools and Methods

- **Programming:** Python
- **Deep learning:** PyTorch
- **Speech modelling:** HuggingFace Transformers
- **Audio processing:** librosa
- **Evaluation:** scikit-learn
- **Experiment tracking:** Weights & Biases

## Analysis Workflow

**Audio Dataset → 16 kHz Resampling → Audio Preprocessing & Augmentation → MMS-300M Feature Extraction → Fine-tuning → Validation → Confusion Matrix & Classification Report**

### Audio Augmentation

Training audio was augmented using:

- Speed perturbation
- Pitch shifting
- Amplitude scaling

Validation data was evaluated without augmentation.

## Training

The MMS-300M model was fine-tuned using a maximum audio duration of 7 seconds, learning rate of `3e-5`, batch size of `8`, gradient accumulation of `2`, and `6` training epochs.

## Results

The model achieved approximately **27–34% validation accuracy** across the 22-language classification task, substantially exceeding the random baseline.

## Repository Contents

The repository contains:

- Training and evaluation script
- Model configuration
- Confusion matrix
- Classification report
- Project documentation

## Author

**Sakshi Parate**  
M.Sc. Bioinformatics, Saarland University
