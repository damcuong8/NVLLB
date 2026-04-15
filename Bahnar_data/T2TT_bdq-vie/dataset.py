import os
import csv
import torch
from torch.utils.data import Dataset

class BidirectionalDataset(Dataset):
    def __init__(self, csv_paths, tokenizer,
                 src_column, tgt_column,
                 teacher_column=None,
                 direction: str = "ba2vi",
                 max_lines=None,
                 enable_thinking=False,
                 max_seq_length=None,
                 repeat_factors=None,
                 kd_enabled=False,
                 **kwargs):
        self.tokenizer = tokenizer
        self.enable_thinking = enable_thinking
        self.max_seq_length = max_seq_length
        self.kd_enabled = kd_enabled
        self.direction = direction
        print(f"[Dataset] kd_enabled={kd_enabled}, teacher_column={teacher_column}")
        
        if direction != "ba2vi":
            raise ValueError(f"Unsupported direction '{direction}'")

        self.system_prompt = "You are a translator from Bahnar to Vietnamese. Translate accurately and naturally. Output only the translation."
        self.instruction = {"ba2vi": "Translate the following text from Bahnar to Vietnamese.\n"}

        if isinstance(csv_paths, str): csv_paths = [csv_paths]
        if isinstance(csv_paths, dict):
            _paths = list(csv_paths.keys())
            _repeats = [max(1, int(v)) for v in csv_paths.values()]
        else:
            _paths = list(csv_paths)
            if isinstance(repeat_factors, list):
                _repeats = repeat_factors + [1] * (len(_paths) - len(repeat_factors))
            else:
                _repeats = [repeat_factors if isinstance(repeat_factors, int) else 1] * len(_paths)

        self.precomputed_data = []
        self.idx_map = []

        for file_idx, (path, repeat) in enumerate(zip(_paths, _repeats)):
            if not path or not os.path.exists(path): continue
            
            file_rows = []
            with open(path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if max_lines and len(self.precomputed_data) + len(file_rows) >= max_lines:
                        break
                    
                    src = (row.get(src_column) or "").strip()
                    tgt = (row.get(tgt_column) or "").strip()
                    if not src or not tgt: continue
                    
                    teacher = row.get(teacher_column, "").strip() if (teacher_column and kd_enabled) else None
                    
                    # Tokenize ngay để lưu vào RAM dạng ID (tiết kiệm hơn lưu Text)
                    student_ids, p_len = self._build_student_features(src, tgt)
                    teacher_ids = self._build_teacher_input_ids(teacher, tgt) if kd_enabled else None
                    
                    file_rows.append({
                        "input_ids": student_ids,
                        "prompt_len": p_len,
                        "src_text": src,
                        "tgt_text": tgt,
                        "teacher_text": teacher,
                        "teacher_input_ids": teacher_ids,
                        "source_id": file_idx
                    })
            
            # Lưu range index để tiết kiệm RAM
            start_idx = len(self.precomputed_data)
            self.precomputed_data.extend(file_rows)
            end_idx = len(self.precomputed_data)
            
            for _ in range(repeat):
                self.idx_map.extend(range(start_idx, end_idx))
            
            print(f"[Dataset] {os.path.basename(path)}: {len(file_rows)} rows (Repeated x{repeat})")
            if max_lines and len(self.idx_map) >= max_lines:
                self.idx_map = self.idx_map[:max_lines]
                break

        self.column_names = ["input_ids", "prompt_len", "source_id"]
        # Metadata cho DynamicBatchSampler trong DynamicSFTTrainer.
        # lengths/source_ids phải cùng chiều với dataset index (idx_map).
        self.lengths = [
            int(self.precomputed_data[i]["input_ids"].size(0))
            for i in self.idx_map
        ]
        self.source_ids = [
            int(self.precomputed_data[i]["source_id"])
            for i in self.idx_map
        ]

    def _build_student_features(self, src_text, tgt_text):
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": f"{self.instruction[self.direction]}\n{src_text}"}
        ]
        prompt_text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self.enable_thinking
        )
        
        prompt_ids = self.tokenizer.encode(prompt_text, add_special_tokens=False)
        target_ids = self.tokenizer.encode(
            tgt_text + self.tokenizer.eos_token,
            add_special_tokens=False
        )
        
        combined_ids = prompt_ids + target_ids
        
        if self.max_seq_length:
            combined_ids = combined_ids[:self.max_seq_length]
        
        actual_prompt_len = min(len(prompt_ids), len(combined_ids))
        return torch.tensor(combined_ids, dtype=torch.long), actual_prompt_len

    def _build_teacher_input_ids(self, teacher_text, tgt_text):
        if not teacher_text: return None
        teacher_messages = [
            {"role": "system", "content": "You are a translator from English to Vietnamese. Translate accurately and naturally. Output only the translation."},
            {"role": "user", "content": f"Translate the following text from English to Vietnamese.\n{teacher_text}"}
        ]
        prompt_text = self.tokenizer.apply_chat_template(
            teacher_messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self.enable_thinking
        )
        prompt_ids = self.tokenizer.encode(prompt_text, add_special_tokens=False)
        target_ids = self.tokenizer.encode(
            tgt_text + self.tokenizer.eos_token,
            add_special_tokens=False
        )

        combined_ids = prompt_ids + target_ids
        if self.max_seq_length:
            combined_ids = combined_ids[: self.max_seq_length]
        return torch.tensor(combined_ids, dtype=torch.long)

    def __len__(self):
        return len(self.idx_map)

    def __getitem__(self, idx):
        real_idx = self.idx_map[idx]
        return self.precomputed_data[real_idx]

    def map(self, *args, **kwargs): return self


class QwenChatCollator:
    def __init__(self, tokenizer, pad_to_multiple_of: int = 8, max_seq_length=None, kd_enabled: bool = False):
        self.tokenizer = tokenizer
        self.pad_to_multiple_of = pad_to_multiple_of
        self.max_seq_length = max_seq_length
        self.kd_enabled = kd_enabled

    def __call__(self, batch):
        # Student Padding
        input_ids = [b["input_ids"] for b in batch]
        student_padded = self.tokenizer.pad(
            {"input_ids": input_ids},
            padding=True,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt",
            padding_side="left"
        )
        
        out_input_ids = student_padded["input_ids"]
        attention_mask = student_padded["attention_mask"]
        
        # Labels: Copy từ input_ids và mask prompt + padding
        labels = out_input_ids.clone()
        labels[attention_mask == 0] = -100
        
        for i, b in enumerate(batch):
            p_len = b["prompt_len"]
            # Khi left-pad, cần tính offset pad thêm vào
            pad_len = (attention_mask[i] == 0).sum().item()
            labels[i, :pad_len + p_len] = -100

        batch_out = {
            "input_ids": out_input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "src_text": [b["src_text"] for b in batch],
            "tgt_text": [b["tgt_text"] for b in batch]
        }

        # Teacher Padding (nếu có)
        teacher_ids = [b["teacher_input_ids"] for b in batch if b.get("teacher_input_ids") is not None]
        if teacher_ids:
            teacher_padded = self.tokenizer.pad(
                {"input_ids": teacher_ids},
                padding=True,
                pad_to_multiple_of=self.pad_to_multiple_of,
                return_tensors="pt",
                padding_side="left"
            )
            batch_out["teacher_input_ids"] = teacher_padded["input_ids"]
            batch_out["teacher_attention_mask"] = teacher_padded["attention_mask"]
        else:
            # Chỉ cảnh báo khi KD bật mà batch không có teacher_input_ids
            if self.kd_enabled and not hasattr(self, '_warned_no_teacher'):
                self._warned_no_teacher = True
                print("[Collator] ⚠️  Không có teacher_input_ids trong batch! Kiểm tra Dataset kd_enabled.")

        return batch_out