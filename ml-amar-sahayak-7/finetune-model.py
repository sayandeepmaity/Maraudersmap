# ---------------------------
# Install dependencies (run once)
# ---------------------------
!pip install --upgrade transformers datasets accelerate sacremoses matplotlib
!pip install transformers[sentencepiece]  # Ensure Marian tokenizer support

# ---------------------------
# Import libraries
# ---------------------------
from datasets import load_dataset
from transformers import MarianTokenizer, MarianMTModel, Seq2SeqTrainingArguments, Seq2SeqTrainer, DataCollatorForSeq2Seq
import torch
from google.colab import drive
import matplotlib.pyplot as plt

# ---------------------------
# Mount Google Drive
# ---------------------------
drive.mount('/content/drive')

# ---------------------------
# Device setup
# ---------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# ---------------------------
# Load dataset
# ---------------------------
dataset_path = "/content/drive/MyDrive/odia_english_bidirectional.csv"
dataset = load_dataset("csv", data_files=dataset_path)
dataset = dataset["train"].train_test_split(test_size=0.1)

# ---------------------------
# Initialize MarianMT tokenizer and model
# ---------------------------
tokenizer = MarianTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-ROMANCE")
model = MarianMTModel.from_pretrained("Helsinki-NLP/opus-mt-en-ROMANCE").to(device)

# ---------------------------
# Preprocessing function
# ---------------------------
def preprocess(batch):
    inputs = tokenizer(batch["source"], padding=True, truncation=True, max_length=128)
    labels = tokenizer(batch["target"], padding=True, truncation=True, max_length=128, text_target=batch["target"])
    inputs["labels"] = labels["input_ids"]
    return inputs

tokenized_dataset = dataset.map(preprocess, batched=True, batch_size=32, desc="Tokenizing")

# ---------------------------
# Data collator
# ---------------------------
data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

# ---------------------------
# Training arguments
# ---------------------------
training_args = Seq2SeqTrainingArguments(
    output_dir="/content/drive/MyDrive/odia_en_model",
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=5,
    learning_rate=5e-5,
    weight_decay=0.01,
    logging_steps=50,
    save_total_limit=2,
    predict_with_generate=True,
    push_to_hub=False,
    report_to="none",
    fp16=True,  # Mixed precision
    evaluation_strategy="steps",  # ✅ Works with latest transformers
    eval_steps=100
)

# ---------------------------
# Initialize trainer
# ---------------------------
trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset["train"],
    eval_dataset=tokenized_dataset["test"],
    tokenizer=tokenizer,
    data_collator=data_collator,
)

# ---------------------------
# Train and capture metrics
# ---------------------------
train_result = trainer.train()
metrics = train_result.metrics

# ---------------------------
# Save fine-tuned model
# ---------------------------
trainer.save_model("/content/drive/MyDrive/odia_en_model")
tokenizer.save_pretrained("/content/drive/MyDrive/odia_en_model")
print("Fine-tuned model saved at /content/drive/MyDrive/odia_en_model")

# ---------------------------
# Plot training & evaluation loss
# ---------------------------
history = trainer.state.log_history
train_loss = [x["loss"] for x in history if "loss" in x]
eval_loss = [x["eval_loss"] for x in history if "eval_loss" in x]

plt.figure(figsize=(8,5))
plt.plot(train_loss, label="Train Loss")
if eval_loss:
    plt.plot(range(0, len(train_loss), max(1, len(train_loss)//len(eval_loss))), eval_loss, label="Eval Loss", marker='o')
plt.xlabel("Steps")
plt.ylabel("Loss")
plt.title("Fine-tuning Progress")
plt.legend()
plt.show()
