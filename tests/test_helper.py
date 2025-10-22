import json
from peft import PeftModel
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from training.helpers.prompt_helper import SYSTEM_PROMPT, get_user_prompt


def read_jsonl_data(file_path):
    """Read data from JSONL file"""
    data = []
    try:
        with open(file_path, "r", encoding="utf-8") as file:
            for line in file:
                line = line.strip()
                if line:
                    try:
                        json_obj = json.loads(line)
                        data.append(json_obj)
                    except json.JSONDecodeError as e:
                        print(f"Error parsing JSON line: {e}")
                        continue
        return data
    except FileNotFoundError:
        print(f"File {file_path} not found")
        return []
    except Exception as e:
        print(f"Error reading file: {e}")
        return []


class CallbreakModel:
    def __init__(
        self,
        base_model_name="Qwen3-4B-Think",
        finetuned_dir=None,
    ):
        """Initialize the Callbreak model"""
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.base_model_name = base_model_name
        self.finetuned_dir = finetuned_dir

        print(f"Using device: {self.device}")
        print("Loading model...")

        # Load base model
        self.base_model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            device_map="auto",
            torch_dtype=torch.float16,
            trust_remote_code=True,
        )

        # Load finetuned weights
        try:
            self.model = PeftModel.from_pretrained(self.base_model, finetuned_dir)
            self.model = self.model.merge_and_unload()
            print("Finetuned model loaded successfully")
        except Exception as e:
            print(f"Error loading finetuned model: {e}")
            print("Using base model instead")
            self.model = self.base_model

        self.model.eval()

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            base_model_name, trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        print("Model loaded successfully!")

    def generate_response(self, data_row: dict) -> str:
        """Generate response from the model"""
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": get_user_prompt(data_row)},
        ]
        tokenized_chat = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = self.tokenizer(tokenized_chat, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=200,
                do_sample=True,
                temperature=0.7,
                top_k=10,
            )

            prompt_length = inputs["input_ids"].shape[1]

            outputs = outputs[:, prompt_length:]

        decoded = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return decoded
