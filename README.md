# Spoken Language Identification using Deep Learning

This project was developed as part of the Neural Networks and Translational Informatics (NNTI) course.

## Objective
Build a model capable of automatically identifying the spoken language from an audio recording.

## Dataset
NNTI speech dataset containing recordings from 22 Indic languages.

## Model
Fine-tuned pretrained multilingual speech model:
facebook/mms-300m

## Tools Used
- Python
- HuggingFace Transformers
- PyTorch
- librosa
- scikit-learn

## Workflow

1. Audio preprocessing and resampling to 16 kHz
2. Feature extraction using AutoFeatureExtractor
3. Fine-tuning MMS-300M model for classification
4. Audio augmentation
   - speed perturbation
   - pitch shifting
   - amplitude scaling
5. Model training and evaluation

## Results
The model achieved approximately 27–34% validation accuracy across 22 languages, significantly outperforming the random baseline.

## Author
Sakshi Parate  
MS Bioinformatics – Saarland University
