import os
import csv
from torch.utils.data import Dataset
import torch

class BidirectionalDataset(Dataset):
    """
    Load parallel data from a CSV file (one row = one datapoint).
    Each sample is used in a single translation direction (e.g. Vi->En or En->Vi)
    using the model's chat template.
    """
    def __init__(self, csv_paths, tokenizer,
                 src_column, tgt_column,
                 teacher_column=None,
                 direction: str = "ba2vi",
                 max_lines=None,
                 enable_thinking=False,
                 max_seq_length=None,
                 repeat_factors=None):
        self.tokenizer = tokenizer
        self.enable_thinking = enable_thinking
        self.max_seq_length = max_seq_length
        self.teacher_column = teacher_column
        # single translation direction for this dataset: "vi2en" or "en2vi"
        if direction != "ba2vi":
            raise ValueError(f"Unsupported direction '{direction}', must be 'ba2vi'")
        self.direction = direction
        self.system_prompt = (
            "You are a Bahnar→Vietnamese translator."
            "Translate accurately and naturally."
            "Output only the translation."
        )

        self.instruction = {
            "ba2vi": "Translate the following text from Bahnar to Vietnamese. Output only the translation.\n"
        }


        # read parallel data from CSV(s)
        self.pairs = []
        self.source_ids = []
        self.lengths = []
        
        # csv_paths có thể là:
        #   - str              → single file, ×1
        #   - list[str]        → nhiều file, tất cả ×1
        #   - dict[str, int]   → {path: repeat_factor} — cả path lẫn số lần lặp
        if isinstance(csv_paths, str):
            csv_paths = [csv_paths]

        if isinstance(csv_paths, dict):
            _paths = list(csv_paths.keys())
            _repeats = [max(1, int(v)) for v in csv_paths.values()]
        else:
            _paths = list(csv_paths)
            # repeat_factors (param phụ) vẫn được hỗ trợ khi csv_paths là list
            if repeat_factors is None:
                _repeats = [1] * len(_paths)
            elif isinstance(repeat_factors, int):
                _repeats = [repeat_factors] * len(_paths)
            elif isinstance(repeat_factors, list):
                _repeats = list(repeat_factors)
                if len(_repeats) < len(_paths):
                    _repeats += [1] * (len(_paths) - len(_repeats))
            else:
                _repeats = [1] * len(_paths)

        csv_paths = _paths

        for file_idx, csv_path in enumerate(csv_paths):
            if not csv_path: continue

            repeat = max(1, _repeats[file_idx])

            with open(csv_path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                if reader.fieldnames is None:
                    raise ValueError(f"CSV file {csv_path} must have a header row with column names")
                if src_column not in reader.fieldnames or tgt_column not in reader.fieldnames:
                    raise ValueError(
                        f"CSV columns not found in {csv_path}. Available columns: {reader.fieldnames}. "
                        f"Expected '{src_column}' (source) and '{tgt_column}' (target)."
                    )
                if teacher_column and teacher_column not in reader.fieldnames:
                    raise ValueError(f"Teacher column '{teacher_column}' not found in CSV {csv_path}.")

                # Đọc toàn bộ file vào buffer để có thể lặp lại
                file_pairs = []
                for row in reader:
                    src = (row[src_column] or "").rstrip("\n")
                    tgt = (row[tgt_column] or "").rstrip("\n")
                    teacher = None
                    if teacher_column:
                        teacher = (row[teacher_column] or "").rstrip("\n")
                    if not src and not tgt:
                        continue
                    file_pairs.append({"src": src, "tgt": tgt, "teacher": teacher})

            if repeat > 1:
                print(f"   [Dataset] {os.path.basename(csv_path)}: {len(file_pairs)} rows × {repeat} = {len(file_pairs) * repeat}")
            else:
                print(f"   [Dataset] {os.path.basename(csv_path)}: {len(file_pairs)} rows")

            # Lặp lại repeat lần
            for _ in range(repeat):
                for pair in file_pairs:
                    if max_lines is not None and len(self.pairs) >= max_lines:
                        break
                    self.pairs.append({
                        "src": pair["src"],
                        "tgt": pair["tgt"],
                        "teacher": pair["teacher"],
                        "source_id": file_idx,
                    })
                    self.source_ids.append(file_idx)

                    prompt_text = self._build_prompt(pair["src"], self.direction)
                    p_ids = self.tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
                    t_ids = self.tokenizer(pair["tgt"], add_special_tokens=False)["input_ids"]
                    self.lengths.append(len(p_ids) + len(t_ids) + 1)
                if max_lines is not None and len(self.pairs) >= max_lines:
                    break

        self.real_len = len(self.pairs)
        
        # Define column names for SFTTrainer compatibility
        self.column_names = ["input_ids", "prompt_len", "src_text", "tgt_text", "teacher_text", "source_id"]

    def map(self, *args, **kwargs):
        """
        Dummy map method to satisfy TRL's SFTTrainer.
        Since we handle tokenization and truncation in __getitem__, 
        we don't need TRL to map/truncate the dataset.
        """
        return self

    def __len__(self):
        # single direction: one example per pair
        return self.real_len

    def _build_prompt(self, src_text: str, source_dir: str):
        """
        Build chat-style prompt string using tokenizer.apply_chat_template.
        Insert a system message and an instruction plus the user content.
        """
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": f"{self.instruction[source_dir]}\n{src_text}"}
        ]
        prompt_text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self.enable_thinking
        )
        return prompt_text

    def __getitem__(self, idx):
        # single direction dataset: always use the configured direction
        item = self.pairs[idx]
        src = item["src"]
        tgt = item["tgt"]
        teacher = item["teacher"]
        source_id = item.get("source_id", 0)
        direction = self.direction

        prompt_text = self._build_prompt(src, direction)
        # Thêm EOS token vào target text để model học cách dừng generation
        target_text = tgt + self.tokenizer.eos_token

        combined_text = prompt_text + target_text

        prompt_ids = self.tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        
        # Tokenize combined text with truncation if needed
        # Note: tokenizer truncates from the END by default, so prompt (at the start) is preserved
        # Only the target text at the end will be truncated if needed
        if self.max_seq_length is not None:
            combined_ids = self.tokenizer(
                combined_text, 
                add_special_tokens=False,
                truncation=True,
                max_length=self.max_seq_length
            )["input_ids"]
            
            # Calculate prompt_len after truncation
            # Since truncation is from the end, prompt should be preserved
            # But if prompt itself is longer than max_seq_length, it will also be truncated
            if len(combined_ids) == self.max_seq_length and len(prompt_ids) > self.max_seq_length:
                # Prompt was truncated (rare case - prompt shouldn't be this long)
                prompt_len = self.max_seq_length
            else:
                # Normal case: prompt fits, only target was truncated
                prompt_len = len(prompt_ids)
        else:
            combined_ids = self.tokenizer(combined_text, add_special_tokens=False)["input_ids"]
            prompt_len = len(prompt_ids)
        
        input_ids = torch.tensor(combined_ids, dtype=torch.long)  # 1-D tensor

        # Chuẩn bị prompt cho teacher nếu có (English → Vietnamese)
        teacher_input_ids = None
        if teacher:
            teacher_system = (
                "You are an English→Vietnamese translator."
                "Translate accurately and naturally."
                "Output only the translation."
            )
            teacher_instruction = (
                "Translate the following text from English to Vietnamese. "
                "Output only the translation.\n"
            )
            teacher_messages = [
                {"role": "system", "content": teacher_system},
                {"role": "user", "content": f"{teacher_instruction}\n{teacher}"},
            ]
            teacher_prompt_text = self.tokenizer.apply_chat_template(
                teacher_messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=self.enable_thinking,
            )
            teacher_target_text = tgt + self.tokenizer.eos_token
            teacher_combined_text = teacher_prompt_text + teacher_target_text

            teacher_prompt_ids = self.tokenizer(
                teacher_prompt_text, add_special_tokens=False
            )["input_ids"]
            if self.max_seq_length is not None:
                teacher_combined_ids = self.tokenizer(
                    teacher_combined_text,
                    add_special_tokens=False,
                    truncation=True,
                    max_length=self.max_seq_length,
                )["input_ids"]
            else:
                teacher_combined_ids = self.tokenizer(
                    teacher_combined_text, add_special_tokens=False
                )["input_ids"]
            teacher_input_ids = torch.tensor(
                teacher_combined_ids, dtype=torch.long
            )  # 1-D tensor

        return {
            "input_ids": input_ids,
            "prompt_len": prompt_len,
            "src_text": src,
            "tgt_text": tgt,
            "teacher_text": teacher,
            "teacher_input_ids": teacher_input_ids,
            "source_id": source_id
        }


class QwenChatCollator:
    """
    Collator for decoder-only SFT using Qwen chat template.
    Pads input_ids and creates labels where prompt positions are -100.
    """
    def __init__(self, tokenizer, pad_to_multiple_of: int = 8, max_seq_length=None):
        self.tokenizer = tokenizer
        self.pad_to_multiple_of = pad_to_multiple_of
        self.max_seq_length = max_seq_length

    def __call__(self, batch):
        inputs = [b["input_ids"].tolist() for b in batch]
        
        # Truncate sequences if they exceed max_seq_length
        if self.max_seq_length is not None:
            inputs = [ids[:self.max_seq_length] for ids in inputs]
        
        # This will now work because remove_unused_columns=False
        prompt_lens = [b["prompt_len"] for b in batch]
        
        # Adjust prompt_lens if sequences were truncated
        if self.max_seq_length is not None:
            prompt_lens = [min(p_len, self.max_seq_length) for p_len in prompt_lens]

        padded = self.tokenizer.pad(
            [{"input_ids": ids} for ids in inputs],
            padding=True,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt"
        )

        input_ids = padded["input_ids"]
        attention_mask = padded["attention_mask"]

        labels = input_ids.clone()
        # Mask padding tokens
        labels[attention_mask == 0] = -100
        
        # Mask the instruction/prompt part
        for i, p_len in enumerate(prompt_lens):
            if p_len > 0:
                labels[i, :p_len] = -100

        # Text fields (giữ lại để dùng cho KD / logging)
        src_texts = [b["src_text"] for b in batch]
        tgt_texts = [b["tgt_text"] for b in batch]
        teacher_texts = [b["teacher_text"] for b in batch]

        # Nếu có teacher_input_ids từ dataset, pad thành batch
        teacher_input_ids = None
        teacher_attention_mask = None
        raw_teacher_ids = [b["teacher_input_ids"] for b in batch]
        if any(t is not None for t in raw_teacher_ids):
            # Chuyển từng sample sang list ids (có thể rỗng nếu None)
            teacher_seqs = [
                t.tolist() if t is not None else [] for t in raw_teacher_ids
            ]
            teacher_padded = self.tokenizer.pad(
                [{"input_ids": ids} for ids in teacher_seqs],
                padding=True,
                pad_to_multiple_of=self.pad_to_multiple_of,
                return_tensors="pt",
            )
            teacher_input_ids = teacher_padded["input_ids"]
            teacher_attention_mask = teacher_padded["attention_mask"]

        batch_out = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "src_text": src_texts,
            "tgt_text": tgt_texts,
            "teacher_text": teacher_texts,
        }
        if teacher_input_ids is not None:
            batch_out["teacher_input_ids"] = teacher_input_ids
            batch_out["teacher_attention_mask"] = teacher_attention_mask

        return batch_out