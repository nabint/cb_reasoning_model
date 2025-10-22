from training.helpers.grpo_helper import load_data_for_grpo, get_grpo_trainer
from training.helpers.model_helper import initialize_model


DATASET_PATH = "./training/data/train_data_1.jsonl"
LORA_PATH = "./lora/cb_finetuned"
OUTPUT_PATH = "./lora/updated_grpo_trained"


def train():
    print("TRAINER initializing...")

    model, tokenizer = initialize_model(lora_path=LORA_PATH)

    dataset = load_data_for_grpo(DATASET_PATH, tokenizer)
    trainer = get_grpo_trainer(model, tokenizer, dataset)
    trainer.train()

    model.save_pretrained(OUTPUT_PATH, save_adapter=True)
    tokenizer.save_pretrained(OUTPUT_PATH)


if __name__ == "__main__":
    train()
