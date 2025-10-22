from unsloth import FastLanguageModel
from datasets import load_dataset
from functools import partial
from peft import prepare_model_for_kbit_training


from training.helpers.prompt_helper import (
    SYSTEM_PROMPT,
    get_answer_format,
    get_user_prompt,
    reasoning_start,
)


def initialize_model(model_name="./Qwen3-4B-Think", lora_path=None):
    lora_rank = 64

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=2048,
        load_in_4bit=True,
        gpu_memory_utilization=0.90,
        fast_inference=False,
        use_gradient_checkpointing=True,
        max_lora_rank=lora_rank,
    )
    if not tokenizer.pad_token:
        tokenizer.pad_token = tokenizer.eos_token

    # Since we load the model in 4bit or sometimes 8 bit we need to prepare once for training
    model = prepare_model_for_kbit_training(model)

    if lora_path:
        try:
            model.load_adapter(lora_path, adapter_name="default", is_trainable=True)
            model.set_adapter("default")

            print(f"Loaded LoRA adapter from: {lora_path}")
        except Exception as e:
            print(f"⚠️ Warning: Could not load LoRA: {e}")
            raise

    else:
        model = FastLanguageModel.get_peft_model(
            model,
            r=lora_rank,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            lora_alpha=lora_rank * 2,
        )
        # Sanity Check
        model.print_trainable_parameters()
        print("loading peft model.")

    return model, tokenizer


def get_custom_chat_template(
    system_prompt=SYSTEM_PROMPT, reasoning_start=reasoning_start
):
    chat_template = (
        "{% if messages[0]['role'] == 'system' %}"
        "{{ messages[0]['content'] + eos_token }}"
        "{% set loop_messages = messages[1:] %}"
        "{% else %}"
        "{{ '{system_prompt}' + eos_token }}"
        "{% set loop_messages = messages %}"
        "{% endif %}"
        "{% for message in loop_messages %}"
        "{% if message['role'] == 'user' %}"
        "{{ message['content'] }}"
        "{% elif message['role'] == 'assistant' %}"
        "{{ message['content'] + eos_token }}"
        "{% endif %}"
        "{% endfor %}"
        "{% if add_generation_prompt %}{{ '{reasoning_start}' }}"
        "{% endif %}"
    )
    chat_template = chat_template.replace(
        "'{system_prompt}'", f"'{system_prompt}'"
    ).replace("'{reasoning_start}'", f"'{reasoning_start}'")

    return chat_template


def format_dataset_new(
    data_row,
    tokenizer,
):
    thoughts = data_row["reasoning"]
    reason = data_row["reason"]
    best_card_to_throw = data_row["best_card_to_throw"]

    expected_answer = get_answer_format(thoughts, best_card_to_throw, reason)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": get_user_prompt(data_row)},
        {"role": "assistant", "content": expected_answer},
    ]
    return {
        "answer": tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
            padding=True,
        )
    }


def load_and_prepare_dataset(file_path, tokenizer):
    raw = load_dataset("json", data_files={"train": file_path})["train"]

    return raw.map(
        partial(
            format_dataset_new,
            tokenizer=tokenizer,
        ),
        remove_columns=raw.column_names,
    )
