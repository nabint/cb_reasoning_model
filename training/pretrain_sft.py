"""
This SFT finetune just prepares the base model to give answer in a required format.
"""

import unsloth
import gc
import torch


from trl import SFTTrainer, SFTConfig
from datasets import Dataset

from training.helpers.model_helper import initialize_model, load_and_prepare_dataset


gc.collect()
torch.cuda.empty_cache()

DATASET_PATH = "./training/data/train_data_1.jsonl"
OUTPUT_DIR = "./lora/cb_finetuned"


def initialize_sft_trainer(model, tokenizer, dataset):
    dataset = Dataset.from_list(dataset)

    # Verify the dataset format is correct
    print(dataset[0])
    print("-------------------------")

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset,
        bf16=True,  # use bf16 if GPU supports
        args=SFTConfig(
            per_device_train_batch_size=1,
            gradient_accumulation_steps=1,
            dataset_text_field="answer",
            learning_rate=3e-4,
            logging_steps=5,
            gradient_checkpointing=True,
            weight_decay=0.0005,
            num_train_epochs=1,
            seed=3407,
        ),
    )

    return trainer


def main():
    model, tokenizer = initialize_model()

    dataset = load_and_prepare_dataset(
        DATASET_PATH,
        tokenizer=tokenizer,
    )

    trainer = initialize_sft_trainer(model, tokenizer, dataset)
    trainer.train()

    model.save_pretrained(OUTPUT_DIR, save_adapter=True)
    tokenizer.save_pretrained(OUTPUT_DIR)


if __name__ == "__main__":
    main()
