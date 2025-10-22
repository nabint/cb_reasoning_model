import re
from typing import List, Optional, Any

from datasets import load_dataset

from functools import partial
from sklearn.metrics.pairwise import cosine_similarity

from training.helpers.prompt_helper import (
    SYSTEM_PROMPT,
    get_answer_format,
    get_user_prompt,
)

from trl import GRPOTrainer, GRPOConfig
from sentence_transformers import SentenceTransformer

default_sentence_model = SentenceTransformer("./all-mpnet-base-v2", device="cpu")


def grpo_format_data(data_row, chat_template=None):
    user_prompt = get_user_prompt(data_row)

    thoughts = data_row.pop("reasoning", None)
    reason = data_row.pop("reason", None)
    best_card_to_throw = data_row.pop("best_card_to_throw", None)

    answer = get_answer_format(thoughts, reason, best_card_to_throw)
    message = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    prompt = chat_template(
        message,
        tokenize=False,
        add_generation_prompt=True,
    )

    return {
        "prompt": prompt,
        "answer": answer,
        "reason": reason,
        "best_card_to_throw": best_card_to_throw,
    }


def load_data_for_grpo(file_path, tokenizer):
    raw = load_dataset("json", data_files={"train": file_path})["train"]
    return raw.map(
        partial(grpo_format_data, chat_template=tokenizer.apply_chat_template),
        remove_columns=raw.column_names,
    )


# REWARD FUNCTION STARTS FROM HERE ON-----------
def extract_sections(text: str) -> dict:
    pattern_map = {
        "reasoning": r"(.*?)</think>",
        "reason": r"<SHORT_REASON_START>(.*?)</SHORT_REASON_END>",
        "solution": r"<SOLUTION>(.*?)</SOLUTION>",
    }

    result = {}
    for key, pattern in pattern_map.items():
        match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
        result[key] = match.group(1).strip() if match else None

    return result


# Reward Functions
def validate_answer_format(formatted_ans):
    # Check the format of answer given by the model
    total_extracted_sections = sum(
        value is not None for value in formatted_ans.values()
    )

    if total_extracted_sections < 1:
        return -1.5
    elif total_extracted_sections < 2:
        return -1.0
    elif total_extracted_sections < 3:
        return -0.5
    else:
        return 0.5


def validate_best_card(
    prompts: Any,
    completions: Optional[List[Any]] = None,
    debug: bool = True,
    best_card_to_throw=None,
    reason=None,
    **kwargs,
) -> List[float]:
    rewards: List[float] = []
    for index, (comp_text, true_card, true_reason) in enumerate(
        zip(completions, best_card_to_throw, reason)
    ):
        reward = 0.0
        sections = extract_sections(comp_text)
        reward += validate_answer_format(sections)

        # Match if the card predicted by the agent is same or not
        if true_card == sections.get("solution", None):
            reward += 1.0
            reward += get_reward_for_reasons(true_reason, sections.get("reason", None))
        else:
            reward -= 1.0

        rewards.append(reward)

    return rewards


# Reason Validation
def get_reward_for_reasons(true_reason: str, predicted_reason: str):
    if not predicted_reason:
        return -10.0

    true_reason_emb = default_sentence_model.encode(true_reason)
    pred_reason_emb = default_sentence_model.encode(predicted_reason)

    sim = default_sentence_model.similarity(true_reason_emb, pred_reason_emb)

    if sim > 0.8:
        return sim/2
    else:
        return -sim


def get_grpo_trainer(model, tokenizer, dataset):
    grpo_config = GRPOConfig(
        learning_rate=3e-6,
        num_generations=4,
        lr_scheduler_type="linear",
        optim="adamw_8bit",
        num_iterations=1,
        max_steps=200,
        num_train_epochs=1,
        loss_type="grpo",
        logging_steps=10,
        save_steps=10_000_000,
        epsilon=0.2,
        gradient_checkpointing=True,
        report_to="none",
        output_dir="outputs",
        generation_kwargs={
            "max_new_tokens": 200,
            "do_sample": True,
            "temperature": 0.4,
            "pad_token_id": tokenizer.eos_token_id,
        },
    )

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        args=grpo_config,
        train_dataset=dataset,
        reward_funcs=[validate_best_card],
    )

    return trainer
