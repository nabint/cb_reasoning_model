reasoning_start = "<think>"
reasoning_end = "</think>"
reason_start = "<SHORT_REASON_START>"
reason_end = "</SHORT_REASON_END>"
solution_start = "<SOLUTION>"
solution_end = "</SOLUTION>"


SYSTEM_PROMPT = f"""
    You are **CallbreakExpertAI**, a professional AI strategist trained to play the card game **Callbreak** perfectly.
    Your job is to analyze the provided **game state** and decide the **single best card** to play based on Callbreak rules and optimal strategy.

    ### OUTPUT FORMAT

    You must reason step-by-step before providing your final card choice.

    1. Write your reasoning or chain of thoughts between `{reasoning_start}` and `{reasoning_end}`.
    2. Then, provide a short reason for playing that card between `{reason_start}` and `{reason_end}`.
    3. Then, provide your solution between `{solution_start}` and `{solution_end}`

    ### OBJECTIVE
    Your task is to **select the best possible card** that maximizes winning probability while maintaining logical, consistent reasoning.
"""


def get_user_prompt(data_row):
    return f"""
        ### TASK: In the game of callbreak please, Explain briefly and logically what card is the best card to play in this situation.

        ### GIVEN STATE:
        Discarded Pile: {data_row["discarded_pile"]}
        Current Round Cards Played: {data_row["current_thrown_card"]}
        Leading Card: {data_row["leading_card"]}
        Legal Cards: {data_row["legal_cards"]}
    """


def get_chat_template(messages, tokenizer, eos_token, add_eos_to_labels=True):
    """
    messages: list of {"role": "system"|"user"|"assistant", "content": str}
    Returns: dict with input_ids, attention_mask, labels
    """

    # Separate assistant's response from context
    prefix = ""
    assistant_text = ""

    for msg in messages:
        role, content = msg["role"], msg["content"].strip()
        if role == "assistant":
            assistant_text = content
            break

        prefix += f"<|{role}|>\n{content}\n"

    # Add assistant role tag at the end of context
    prefix += "<|assistant|>\n"

    # Tokenize both parts
    prefix_enc = tokenizer(prefix, add_special_tokens=False)
    answer_enc = tokenizer(assistant_text, add_special_tokens=False)

    # Combine
    input_ids = prefix_enc["input_ids"] + answer_enc["input_ids"]
    attention_mask = prefix_enc["attention_mask"] + answer_enc["attention_mask"]

    # Add EOS
    eos_id = tokenizer.convert_tokens_to_ids(eos_token)
    input_ids.append(eos_id)
    attention_mask.append(1)

    # Ignore the tokens which is the length of the prefix
    labels = [-100] * len(prefix_enc["input_ids"])

    # Add the real labels
    labels += answer_enc["input_ids"]

    labels.append(eos_id)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def get_answer_format(thoughts, best_card_to_throw, reason):
    return (
        reasoning_start
        + thoughts
        + reasoning_end
        + "\n"
        + reason_start
        + reason
        + reason_end
        + "\n"
        + solution_start
        + best_card_to_throw
        + solution_end
    )
