#!/usr/bin/env python3
"""
Script inference đơn giản cho Bahnar→Vietnamese Translation
Sử dụng model đã fine-tune để dịch dữ liệu mới

Usage:
    # Dịch một câu đơn
    python inference.py --text "Câu tiếng Bahnar cần dịch"
    
    # Dịch từ file text (mỗi dòng một câu)
    python inference.py --input-file input.txt --output-file output.txt
    
    # Dịch batch với CSV
    python inference.py --input-csv data.csv --output-csv result.csv --batch-size 16
"""

import json
import torch
import argparse
from pathlib import Path
from typing import List, Optional
from tqdm import tqdm
from unsloth import FastLanguageModel
from peft import PeftModel

# Khớp system_prompt / instruction với train (dataset.BidirectionalDataset).
BA2VI_SYSTEM_PROMPT = (
    "You are a translator from Bahnar to Vietnamese. "
    "Translate accurately and naturally. Output only the translation."
)
BA2VI_INSTRUCTION = "Translate the following text from Bahnar to Vietnamese.\n"


def build_ba2vi_prompt(tokenizer, src_text: str, *, enable_thinking: bool = False) -> str:
    """Chuỗi prompt tới hết generation prompt (Bahnar → Vietnamese), giống lúc train."""
    messages = [
        {"role": "system", "content": BA2VI_SYSTEM_PROMPT},
        {"role": "user", "content": f"{BA2VI_INSTRUCTION}{src_text}"},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )


MODEL_CACHE_DIR = str(Path(__file__).parent / "model_cache")

# Độ dài context khi load Unsloth + tokenize prompt (không phải tham số “sinh bao nhiêu token”).
DEFAULT_MODEL_MAX_SEQ_LENGTH = 32768


class BahnarVietnameseInference:
    """Class inference cho dịch Bahnar→Vietnamese"""
    
    def __init__(
        self,
        model_dir: str,
        max_seq_length: int = DEFAULT_MODEL_MAX_SEQ_LENGTH,
        cache_dir: str | None = MODEL_CACHE_DIR,
        fast_inference: bool = False,
        gpu_memory_utilization: float = 0.75,
    ):
        self.model_dir = model_dir
        self.max_seq_length = max_seq_length
        self.cache_dir = cache_dir
        self.fast_inference = fast_inference
        self.gpu_memory_utilization = gpu_memory_utilization
        self.model = None
        self.tokenizer = None
        
    def _hub_download_kw(self) -> dict:
        """Tham số tải từ Hub: chỉ cache_dir khi có."""
        if self.cache_dir:
            return {"cache_dir": self.cache_dir}
        return {}

    @staticmethod
    def _resolve_text_tokenizer(tokenizer_like: any) -> any:
        """
        Unsloth đôi khi trả về processor thay vì tokenizer thuần.
        """
        if tokenizer_like is None:
            raise ValueError("tokenizer_like is None")
        if hasattr(tokenizer_like, "encode") and hasattr(tokenizer_like, "pad"):
            return tokenizer_like
        nested = getattr(tokenizer_like, "tokenizer", None)
        if nested is not None and hasattr(nested, "encode") and hasattr(nested, "pad"):
            print("   ℹ️  Nhận processor từ Unsloth → dùng processor.tokenizer cho MT.")
            return nested
        raise TypeError(
            f"Không unwrap được tokenizer: {type(tokenizer_like).__name__}. "
            "Cần object có .encode/.pad hoặc .tokenizer (text tokenizer)."
        )

    def load_model(self, dtype: torch.dtype = torch.bfloat16):
        """Load model đã fine-tune. Load base giống train (từ cache), rồi gắn adapter từ checkpoint."""
        print(f"   Đang load model từ {self.model_dir}")
        if self.cache_dir:
            print(f"   HF cache_dir: {self.cache_dir}")

        checkpoint_path = Path(self.model_dir)
        adapter_config_path = checkpoint_path / "adapter_config.json"

        # Có adapter_config → load base bằng TÊN, rồi gắn adapter
        if checkpoint_path.is_dir() and adapter_config_path.exists():
            try:
                with open(adapter_config_path, "r", encoding="utf-8") as f:
                    adapter = json.load(f)
                base_name = adapter.get("base_model_name_or_path")
                if not base_name:
                    raise ValueError("adapter_config.json thiếu base_model_name_or_path")
                print(f"   [DEBUG MODEL] Checkpoint dùng base: {base_name}")
                print(f"   [DEBUG] Load base bằng tên để dùng cache, rồi gắn adapter từ checkpoint.")

                # Dùng GPU hiện tại nếu có
                device_map = {"": torch.cuda.current_device()} if torch.cuda.is_available() else None
                self.model, self.tokenizer = FastLanguageModel.from_pretrained(
                    model_name=base_name,
                    max_seq_length=self.max_seq_length,
                    dtype=dtype,
                    device_map=device_map,
                    load_in_4bit=False,
                    load_in_8bit=False,
                    fast_inference=self.fast_inference,
                    gpu_memory_utilization=self.gpu_memory_utilization,
                    **self._hub_download_kw(),
                )
                self.model = PeftModel.from_pretrained(self.model, str(checkpoint_path), dtype=dtype)
                self.model = FastLanguageModel.patch_peft_model(self.model, use_gradient_checkpointing="unsloth")

                # Tokenizer: ưu tiên từ checkpoint
                for name in ("tokenizer_config.json", "tokenizer.json"):
                    if (checkpoint_path / name).exists():
                        from transformers import AutoTokenizer
                        tok_kw = self._hub_download_kw()
                        self.tokenizer = AutoTokenizer.from_pretrained(
                            str(checkpoint_path), **tok_kw
                        )
                        break
            except Exception as e:
                print(f"   [DEBUG] Load 2 bước lỗi ({e}), fallback load trực tiếp checkpoint.")
                self.model, self.tokenizer = FastLanguageModel.from_pretrained(
                    model_name=self.model_dir,
                    max_seq_length=self.max_seq_length,
                    dtype=dtype,
                    fast_inference=self.fast_inference,
                    gpu_memory_utilization=self.gpu_memory_utilization,
                    **self._hub_download_kw(),
                )
        else:
            # Full model hoặc không có adapter_config → load một lần như cũ
            print(f"   [DEBUG MODEL] Không thấy adapter_config.json, load trực tiếp.")
            self.model, self.tokenizer = FastLanguageModel.from_pretrained(
                model_name=self.model_dir,
                max_seq_length=self.max_seq_length,
                dtype=dtype,
                fast_inference=self.fast_inference,
                gpu_memory_utilization=self.gpu_memory_utilization,
                **self._hub_download_kw(),
            )

        self.tokenizer = self._resolve_text_tokenizer(self.tokenizer)

        FastLanguageModel.for_inference(self.model)
        
        if torch.cuda.is_available():
            device = torch.device("cuda")
            self.model = self.model.to(device)
        else:
            device = torch.device("cpu")
        
        actual_device = next(self.model.parameters()).device
        print(f"   Model đã sẵn sàng cho inference")
        print(f"   Device: {actual_device}")
        if torch.cuda.is_available() and actual_device.type == "cuda":
            gpu_memory = torch.cuda.get_device_properties(actual_device).total_memory / 1024**3
            allocated = torch.cuda.memory_allocated(actual_device) / 1024**3
            reserved = torch.cuda.memory_reserved(actual_device) / 1024**3
            print(f"   GPU Memory - Total: {gpu_memory:.2f}GB, Allocated: {allocated:.2f}GB, Reserved: {reserved:.2f}GB")
        else:
            print(f"   ⚠️  Model đang chạy trên CPU (không có GPU hoặc GPU không khả dụng)")
        
        return self.model, self.tokenizer

    def load_base_model(self, base_model_name: str = "unsloth/Qwen3-4B", dtype: torch.dtype = torch.bfloat16):
        """Load mô hình gốc (chưa fine-tune)"""
        print(f"   Đang load mô hình gốc: {base_model_name}")
        if self.cache_dir:
            print(f"   HF cache_dir: {self.cache_dir}")
        self.model, tokenizer_like = FastLanguageModel.from_pretrained(
            model_name=base_model_name,
            max_seq_length=self.max_seq_length,
            dtype=dtype,
            fast_inference=self.fast_inference,
            gpu_memory_utilization=self.gpu_memory_utilization,
            **self._hub_download_kw(),
        )
        self.tokenizer = self._resolve_text_tokenizer(tokenizer_like)

        FastLanguageModel.for_inference(self.model)
        
        if torch.cuda.is_available():
            device = torch.device("cuda")
            self.model = self.model.to(device)
        else:
            device = torch.device("cpu")
        
        actual_device = next(self.model.parameters()).device
        print(f"   Mô hình gốc đã sẵn sàng cho inference")
        print(f"   Device: {actual_device}")
        if torch.cuda.is_available() and actual_device.type == "cuda":
            gpu_memory = torch.cuda.get_device_properties(actual_device).total_memory / 1024**3
            allocated = torch.cuda.memory_allocated(actual_device) / 1024**3
            reserved = torch.cuda.memory_reserved(actual_device) / 1024**3
            print(f"   GPU Memory - Total: {gpu_memory:.2f}GB, Allocated: {allocated:.2f}GB, Reserved: {reserved:.2f}GB")
        else:
            print(f"   ⚠️  Model đang chạy trên CPU (không có GPU hoặc GPU không khả dụng)")
        
        return self.model, self.tokenizer

    def _thinking_end_marker_ids(self) -> list[int]:
        """
        ID token (hoặc chuỗi ID) kết thúc khối thinking trong output (vd. Qwen3: một id cho </think>).
        Ưu tiên convert_tokens_to_ids để khớp luồng sinh; fallback encode chuỗi nếu cần.
        """
        tok = self.tokenizer
        tag = "</think>"
        unk = getattr(tok, "unk_token_id", None)
        if hasattr(tok, "convert_tokens_to_ids"):
            tid = tok.convert_tokens_to_ids(tag)
            if isinstance(tid, int) and tid >= 0 and (unk is None or tid != unk):
                return [tid]
        return tok.encode(tag, add_special_tokens=False)

    def _postprocess_generated_token_ids(self, gen_ids: list[int]) -> list[int]:
        """Bỏ phần thinking (sau marker), rồi cắt tại EOS — cùng thứ tự hợp lý với train_callback."""
        marker = self._thinking_end_marker_ids()
        out = list(gen_ids)
        if len(marker) == 1:
            m = marker[0]
            try:
                j = out.index(m)
                out = out[j + 1 :]
            except ValueError:
                pass
        elif len(marker) > 1:
            n = len(marker)
            for j in range(len(out) - n + 1):
                if out[j : j + n] == marker:
                    out = out[j + n :]
                    break
        eos_id = self.tokenizer.eos_token_id
        eos_ids = set(eos_id) if isinstance(eos_id, (list, tuple)) else {eos_id}
        for j, tid in enumerate(out):
            if tid in eos_ids:
                return out[:j]
        return out

    def generate(
        self,
        prompts: list[str],
        max_new_tokens: int = 2048,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        repetition_penalty: float = 1.1,
        num_beams: int = 1,
    ) -> list[str]:
        """
        Sinh từ một hoặc nhiều prompt (luôn tokenize kiểu batch, pad trái).
        Bỏ khối thinking (marker Qwen3.5), cắt tại EOS, decode từng dòng.
        """
        if not prompts:
            return []
        device = next(self.model.parameters()).device

        batch = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            padding_side="left",
            max_length=self.max_seq_length,
            return_attention_mask=True,
        ).to(device)
        padded_prompt_len = int(batch["input_ids"].shape[1])

        gen_kwargs = dict(
            **batch,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            do_sample=temperature > 0,
            num_beams=num_beams,
            pad_token_id=self.tokenizer.eos_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        if num_beams > 1:
            gen_kwargs["use_cache"] = False

        with torch.no_grad():
            outputs = self.model.generate(**gen_kwargs)

        results: list[str] = []
        for out_ids in outputs.tolist():
            gen_ids = self._postprocess_generated_token_ids(out_ids[padded_prompt_len:])
            results.append(self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip())
        return results

    def generate_single_prompt(
        self,
        prompt: str,
        max_new_tokens: int = 2048,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        repetition_penalty: float = 1.1,
        num_beams: int = 1,
    ) -> str:
        """Một prompt — gọi `generate([prompt])[0]`."""
        return self.generate(
            [prompt],
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            num_beams=num_beams,
        )[0]

    def generate_batch_prompts(
        self,
        prompts: list,
        max_new_tokens: int = 2048,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        repetition_penalty: float = 1.1,
        num_beams: int = 1,
    ) -> list:
        """Alias `generate` (giữ tên cũ cho evaluator/script)."""
        return self.generate(
            prompts,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            num_beams=num_beams,
        )

    def translate_single(self, text: str, 
                        max_new_tokens: int = 2048,
                        temperature: float = 0.0,
                        top_p: float = 1.0,
                        top_k: int = 0,
                        repetition_penalty: float = 1.1,
                        num_beams: int = 1) -> str:
        """Dịch một câu đơn"""
        prompt = build_ba2vi_prompt(self.tokenizer, text, enable_thinking=False)
        return self.generate(
            [prompt],
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            num_beams=num_beams,
        )[0]

    def translate_batch(self, texts: list,
                       max_new_tokens: int = 2048,
                       temperature: float = 0.0,
                       top_p: float = 1.0,
                       top_k: int = 0,
                       repetition_penalty: float = 1.1,
                       num_beams: int = 1,
                       batch_size: int = 8,
                       return_raw: bool = False):
        """
        Dịch nhiều câu với batch processing.
        """
        results = []
        raw_results = [] if return_raw else None
        total = len(texts)
        
        for start in tqdm(range(0, total, batch_size), desc="Đang dịch"):
            end = min(start + batch_size, total)
            batch_texts = texts[start:end]
            
            prompts = [
                build_ba2vi_prompt(self.tokenizer, text, enable_thinking=False)
                for text in batch_texts
            ]
            
            batch_results = self.generate(
                prompts,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
                num_beams=num_beams,
            )
            
            results.extend(batch_results)
            if return_raw:
                raw_results.extend(batch_results)
                
        if return_raw:
            return results, raw_results
        return results


    def translate_file(
        self,
        input_file: str,
        output_file: str,
        batch_size: int = 8,
        num_beams: int = 1,
        max_new_tokens: int = 2048,
    ):
        """Dịch từ file text (mỗi dòng một câu)"""
        
        print(f"📄 Đọc file: {input_file}")
        with open(input_file, 'r', encoding='utf-8') as f:
            lines = [line.strip() for line in f if line.strip()]
        
        print(f"   Tìm thấy {len(lines)} câu")
        
        # Dịch batch (chỉ cần bản đã xử lý cho file text)
        translations = self.translate_batch(
            lines,
            batch_size=batch_size,
            num_beams=num_beams,
            max_new_tokens=max_new_tokens,
        )
        
        # Tạo thư mục output nếu chưa có
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Lưu kết quả
        print(f"💾 Lưu kết quả vào: {output_file}")
        with open(output_file, 'w', encoding='utf-8') as f:
            for trans in translations:
                f.write(trans + '\n')
        
        print(f"✅ Hoàn thành!")
    
    def translate_csv(
        self,
        input_csv: str,
        output_csv: str,
        src_column: str = "Tiếng Bahnar",
        batch_size: int = 8,
        num_beams: int = 1,
        max_new_tokens: int = 2048,
    ):
        """Dịch từ CSV và lưu kết quả vào CSV mới"""
        
        import pandas as pd
        
        print(f"📄 Đọc CSV: {input_csv}")
        df = pd.read_csv(input_csv)
        
        if src_column not in df.columns:
            raise ValueError(f"Không tìm thấy cột '{src_column}' trong CSV. "
                           f"Các cột có: {list(df.columns)}")
        
        texts = df[src_column].tolist()
        print(f"   Tìm thấy {len(texts)} câu cần dịch")
        
        # Dịch batch (lấy cả bản đã xử lý và raw để test)
        translations = self.translate_batch(
            texts,
            batch_size=batch_size,
            num_beams=num_beams,
            max_new_tokens=max_new_tokens,
            return_raw=False,
        )
        
        # Thêm cột dịch và cột output raw vào DataFrame
        df['Translation'] = translations
        
        # Tạo thư mục output nếu chưa có
        output_path = Path(output_csv)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Lưu kết quả
        print(f"💾 Lưu kết quả vào: {output_csv}")
        df.to_csv(output_csv, index=False, encoding='utf-8')
        
        print(f"✅ Hoàn thành!")


def main():
    parser = argparse.ArgumentParser(
        description="Inference script cho Bahnar→Vietnamese Translation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ví dụ sử dụng:
  # Dịch một câu:
  python inference.py --model-dir ./model --text "Câu tiếng Bahnar"
  
  # Dịch từ file text:
  python inference.py --model-dir ./model --input-file input.txt --output-file output.txt
  
  # Dịch từ CSV:
  python inference.py --model-dir ./model --input-csv data.csv --output-csv result.csv --src-column "Bahnar"
        """
    )
    
    # Model arguments
    parser.add_argument(
        "--model-dir",
        type=str,
        default="./bahnar_viet_t2t/checkpoint-6430",
        help="Thư mục chứa model đã fine-tune"
    )
    # Input/Output arguments
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--text",
        type=str,
        help="Dịch một câu đơn"
    )
    group.add_argument(
        "--input-file",
        type=str,
        default="",
        help="File text input (mỗi dòng một câu)"
    )
    group.add_argument(
        "--input-csv",
        type=str,
        default="/home/uet/cuongdam/S2T/Bahnar_data/vad_asr_output/16-9-bahnar_vad_asr.csv",
        help="File CSV input"
    )
    
    parser.add_argument(
        "--output-file",
        type=str,
        help="File text output (dùng với --input-file)"
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        default="/home/uet/cuongdam/ST/SST/vad_asr_output/16-9-bahnar_vad_asr_inference_epoch5.csv",
        help="File CSV output (dùng với --input-csv)"
    )
    parser.add_argument(
        "--src-column",
        type=str,
        default="transcript",
        help="Tên cột chứa text cần dịch trong CSV (mặc định: 'Tiếng Bahnar')"
    )
    
    # Generation arguments
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Batch size khi dịch nhiều câu (mặc định: 8)"
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=2048,
        help="Số token tối đa sinh ra (mặc định: 2048)"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Temperature cho sampling (0 = greedy, mặc định: 0.0)"
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=1.0,
        help="Top-p (nucleus sampling) (mặc định: 0.85)"
    )
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=1.1,
        help="Penalty cho lặp từ (mặc định: 1.1)"
    )
    parser.add_argument(
        "--num-beams",
        type=int,
        default=5,
        help="Số beams cho beam search (mặc định: 1 = greedy)"
    )
    parser.add_argument(
        "--fast-inference",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Bật/tắt fast inference backend của Unsloth (mặc định: bật)"
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.75,
        help="Tỷ lệ VRAM cho fast inference (0.0-1.0, mặc định: 0.75)"
    )
    
    args = parser.parse_args()
    if not (0.0 < args.gpu_memory_utilization <= 1.0):
        parser.error("--gpu-memory-utilization phải nằm trong khoảng (0.0, 1.0].")
    
    # Validate arguments
    if args.input_file and not args.output_file:
        parser.error("--input-file cần --output-file")
    if args.input_csv and not args.output_csv:
        parser.error("--input-csv cần --output-csv")
    
    # Initialize inference
    print("="*70)
    print("🚀 BAHNAR→VIETNAMESE INFERENCE")
    print("="*70)
    
    inferencer = BahnarVietnameseInference(
        model_dir=args.model_dir,
        fast_inference=args.fast_inference,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )
    
    # Load model
    inferencer.load_model()
    
    print("\n" + "="*70)
    
    # Run inference
    if args.text:
        # Single text translation
        print(f"📝 Input: {args.text}")
        print(f"\n🔄 Đang dịch...")
        translation = inferencer.translate_single(
            args.text,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            num_beams=args.num_beams
        )
        print(f"\n✅ Translation: {translation}")
        
    elif args.input_file:
        # File translation
        inferencer.translate_file(
            input_file=args.input_file,
            output_file=args.output_file,
            batch_size=args.batch_size,
            num_beams=args.num_beams,
            max_new_tokens=args.max_new_tokens,
        )
        
    elif args.input_csv:
        # CSV translation
        inferencer.translate_csv(
            input_csv=args.input_csv,
            output_csv=args.output_csv,
            src_column=args.src_column,
            batch_size=args.batch_size,
            num_beams=args.num_beams,
            max_new_tokens=args.max_new_tokens,
        )
    
    print("\n" + "="*70)
    print("🎉 Hoàn thành!")
    print("="*70)


if __name__ == "__main__":
    main()
