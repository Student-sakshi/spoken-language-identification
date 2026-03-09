#omkar(7072990) ritesh(7072347) sakshi(7073022)

from datetime import datetime
current_time_str = datetime.now().strftime("%Y%m%d_%H%M%S")
print(f"Current time: {current_time_str}")

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union
from collections import Counter

import pandas as pd
import numpy as np
import torch
import wandb
import random
import librosa
import os

from datasets import load_dataset, Audio #hugging face dataset loader

from transformers import ( #training utilities
    AutoModelForAudioClassification, 
    AutoFeatureExtractor, 
    Wav2Vec2Config,
    AutoConfig,
    DataCollatorWithPadding,
    TrainingArguments,
    Trainer,
    set_seed
)

from huggingface_hub import login #login utility
import evaluate

set_seed(42)

print("Check if GPU available:") #check gpu availability
print(f"torch.cuda.is_available(): {torch.cuda.is_available()}")
print(f"torch.cuda.get_device_name(): {torch.cuda.get_device_name()}")

hf_token = os.getenv("HF_TOKEN") #login token for hugging face
wandb_token = os.getenv("WANDB_API_KEY") #token for wandb

if hf_token:
    login(token=hf_token)

if wandb_token:
    wandb.login(key=wandb_token)

model_id = "facebook/mms-300m" #load mms model

feature_extractor = AutoFeatureExtractor.from_pretrained( #converting audio to model input
    model_id,
    do_normalize=True,
    return_attention_mask=True,
)

dataset = load_dataset("badrex/nnti-dataset-full") #load dataset from huging face

print(dataset["train"]) #checking dataset struc
print(dataset["train"][0])

train_ds = dataset["train"].shuffle(seed=42) #shuffle 
valid_ds = dataset["validation"].shuffle(seed=42)

train_ds = train_ds.cast_column("audio_filepath", Audio(sampling_rate=16000)) #16khz
valid_ds = valid_ds.cast_column("audio_filepath", Audio(sampling_rate=16000))

if model_id == "facebook/w2v-bert-2.0":
    input_features_key = "input_features"
else:
    input_features_key = "input_values"

max_duration = 7 #in seconds

LABELS = train_ds.unique("language") #list of langugages

sorted_labels = sorted(l.upper() for l in LABELS)
print(f"Languages: {sorted_labels}")

str_to_int = {s: i for i, s in enumerate(LABELS)} #map lang to int

def preprocess_train(examples):

    audio_arrays = []

    for x in examples["audio_filepath"]:
        audio = x["array"]

        if random.random() < 0.6:

            if random.random() < 0.5:
                speed = random.uniform(0.9, 1.1)
                audio = librosa.effects.time_stretch(audio, rate=speed)

            if random.random() < 0.5:
                pitch_steps = random.uniform(-1.0, 1.0)
                audio = librosa.effects.pitch_shift(
                    audio,
                    sr=feature_extractor.sampling_rate,
                    n_steps=pitch_steps,
                )

            if random.random() < 0.5:
                scale = random.uniform(0.8, 1.2)
                audio = audio * scale

        audio_arrays.append(audio)

    inputs = feature_extractor(
        audio_arrays,
        sampling_rate=feature_extractor.sampling_rate,
        truncation=True,
        max_length=int(feature_extractor.sampling_rate * max_duration),
        return_attention_mask=True,
    )

    inputs["label"] = [str_to_int[x] for x in examples["language"]]

    inputs[input_features_key] = [np.array(x) for x in inputs[input_features_key]]
    inputs["length"] = [len(f) for f in inputs[input_features_key]]

    return inputs

def preprocess_valid(examples):

    audio_arrays = [x["array"] for x in examples["audio_filepath"]]

    inputs = feature_extractor(
        audio_arrays,
        sampling_rate=feature_extractor.sampling_rate,
        truncation=True,
        max_length=int(feature_extractor.sampling_rate * max_duration),
        return_attention_mask=True,
    )

    inputs["label"] = [str_to_int[x] for x in examples["language"]]

    inputs[input_features_key] = [np.array(x) for x in inputs[input_features_key]]
    inputs["length"] = [len(f) for f in inputs[input_features_key]]

    return inputs

keep_cols = ["speaker_id", "language"]

train_ds_encoded = train_ds.map( 
    preprocess_train,
    remove_columns=[c for c in train_ds.column_names if c not in keep_cols],
    batched=True,
    batch_size=32,
)

valid_ds_encoded = valid_ds.map(
    preprocess_valid,
    remove_columns=[c for c in valid_ds.column_names if c not in keep_cols],
    batched=True,
    batch_size=32,
)

int_to_str = {i: s for s, i in str_to_int.items()} #convert int to lang
num_labels = len(int_to_str)

config = AutoConfig.from_pretrained(model_id) #load model config and update num of labels

config.num_labels = num_labels
config.label2id = str_to_int
config.id2label = int_to_str

slid_model = AutoModelForAudioClassification.from_pretrained( #load pretrained model for audio classifictaion
    model_id,
    config=config,
)

class AudioDataCollator: #pad audio batches
    def __init__(self, feature_extractor):
        self.feature_extractor = feature_extractor

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:

        batch = {
            input_features_key: [f[input_features_key] for f in features],
            "attention_mask": [f["attention_mask"] for f in features],
        }

        batch = self.feature_extractor.pad(
            batch,
            padding=True,
            return_tensors="pt",
        )

        batch["labels"] = torch.tensor(
            [f["label"] for f in features],
            dtype=torch.long,
        )

        return batch

data_collator = AudioDataCollator(feature_extractor)

batch_size = 8 #training hyperparameters
gradient_accumulation_steps = 2
num_train_epochs = 6
lr = 0.00003

wandb.init(project="Indic-SLID", name=f"SLID_{model_id}_{lr}_{current_time_str}") #initialize weights and biases

training_args = TrainingArguments( #training conf
    output_dir="./outputs_4",
    group_by_length=False,
    report_to="wandb",
    logging_steps=1,
    per_device_train_batch_size=batch_size,
    per_device_eval_batch_size=batch_size,
    eval_strategy="steps",
    eval_steps=100,
    save_strategy="steps",
    save_steps=100,
    learning_rate=lr,
    gradient_accumulation_steps=gradient_accumulation_steps,
    num_train_epochs=num_train_epochs,
    weight_decay=0.01,
    warmup_ratio=0.1,
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
    greater_is_better=True,
    save_total_limit=2,
    fp16=True,
    push_to_hub=False,
)

accuracy_metric = evaluate.load("accuracy") 

def compute_metrics(eval_pred): #compute validation accuracy
    predictions = np.argmax(eval_pred.predictions, axis=1)
    return accuracy_metric.compute(
        predictions=predictions,
        references=eval_pred.label_ids,
    )

trainer = Trainer(
    slid_model,
    training_args,
    train_dataset=train_ds_encoded,
    eval_dataset=valid_ds_encoded,
    processing_class=feature_extractor,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

print("Train loop starting...") #start training
trainer.train()

print("Final evaluation starting...") #final evaluation
trainer.evaluate()

save_dir = "./indic-SLID/inprogress"
slid_model.save_pretrained(save_dir)

from sklearn.metrics import confusion_matrix, classification_report #task3
import matplotlib.pyplot as plt
import seaborn as sns

print("Generating validation predictions...")

pred_output = trainer.predict(valid_ds_encoded)

y_true = pred_output.label_ids
y_pred = np.argmax(pred_output.predictions, axis=1)

cm = confusion_matrix(y_true, y_pred)

label_names = [int_to_str[i] for i in range(len(int_to_str))]

plt.figure(figsize=(12, 10)) #plot confusion matrix
sns.heatmap(
    cm,
    xticklabels=label_names,
    yticklabels=label_names,
    cmap="Blues",
    annot=False,
)

plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix - Task 3")
plt.xticks(rotation=90)
plt.tight_layout()

plt.savefig("confusion_matrix_task3.png")
plt.show()

print("\nClassification Report:\n") #print classification report
print(classification_report(y_true, y_pred, target_names=label_names))