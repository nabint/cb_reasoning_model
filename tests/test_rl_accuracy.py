from tests.test_helper import CallbreakModel, read_jsonl_data
from training.helpers.grpo_helper import extract_sections
import json

OUTPUT_FILE = "./results/grpo_trained_2.jsonl"
TEST_FILE = "./training/data/train_data_1.jsonl"
LORA_PATH = "./lora/updated_grpo_trained"


def save_results(results, output_file=OUTPUT_FILE):
    """Append results to a JSONL file (one object per line)"""
    try:
        with open(output_file, "a", encoding="utf-8") as f:  # append mode
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Appended {len(results)} results to {output_file}")
    except Exception as e:
        print(f"Error saving results: {e}")


def process_jsonl_data(jsonl_file_path, model_instance, output_file=OUTPUT_FILE):
    """Process JSONL data and generate responses"""
    # Read JSONL data
    print(f"Reading data from {jsonl_file_path}...")
    data = read_jsonl_data(jsonl_file_path)

    if not data:
        print("No data found or error reading file")
        return

    print(f"Loaded {len(data)} examples from JSONL file")

    # Process each example
    results = []

    for i, example in enumerate(data):
        print(f"\nProcessing example {i + 1}/{len(data)}:")

        # Generate response
        response = model_instance.generate_response(example)

        expected_card = example.get("best_card_to_throw", "")

        model_response = extract_sections(response)

        

        model_card = model_response["solution"]
        model_reason = model_response["reason"]
        
        if not model_card or not model_reason:
            print("Model Card not FOUND ERROR", model_response)
            continue

        # Store result
        result = {
            "current_thrown_card": example.get("current_thrown_card", []),
            "legal_cards": example.get("legal_cards", []),
            "expected_card": expected_card,
            "model_card": model_card,
            "is_same": model_card.lower() == expected_card.lower(),
            # "cards": cards,
            "reason": model_reason,
        }
        results.append(result)

        if (i+1) % 50 == 0:
            print("Saving intermediate results...")
            save_results(results, output_file)
            results = []

    return results


if __name__ == "__main__":
    cb_model = CallbreakModel(finetuned_dir=LORA_PATH)
    process_jsonl_data(TEST_FILE, cb_model, OUTPUT_FILE)
