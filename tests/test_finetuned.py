import unsloth
import torch
import torch.nn as nn

from training.helpers.model_helper import initialize_model
from training.helpers.prompt_helper import SYSTEM_PROMPT, get_user_prompt


LORA_PATH = "./lora/cb_finetuned"


def test_prompt(model, tokenizer, prompt=None):
    if not prompt:
        test_data = {
            "discarded_pile": [],
            "current_thrown_card": ["Ace of Hearts, 2 of Hearts, 3 of Hearts "],
            "leading_card": "Ace of Hearts",
            "legal_cards": [
                "Queen of Spades",
                "Jack of Spades",
                "2 of Spades",
                "6 of Spades",
            ],
        }
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": get_user_prompt(test_data)},
        ]
        tokenized_chat = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    else:
        tokenized_chat = prompt

    inputs = tokenizer(tokenized_chat, return_tensors="pt")
    input_ids = inputs["input_ids"].to("cuda")

    # Generate output as before
    generated_outputs = model.generate(
        input_ids=input_ids,
        temperature=0.6,
        do_sample=True,
        num_return_sequences=10,
        # num_beams=1,
        max_new_tokens=4000,
    )

    token_ids = generated_outputs[:, input_ids.shape[1]:]
    text = tokenizer.decode(token_ids, skip_special_tokens=False)
    print("\nDecoded text:\n", text)


def main():
    model, tokenizer = initialize_model(lora_path=LORA_PATH)
    test_prompt(model, tokenizer)


if __name__ == "__main__":
    main()
