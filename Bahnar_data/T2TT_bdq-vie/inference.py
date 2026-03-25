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


MODEL_CACHE_DIR = str(Path(__file__).parent / "model_cache")


class BahnarVietnameseInference:
    """Class inference cho dịch Bahnar→Vietnamese"""
    
    def __init__(self, model_dir: str, max_seq_length: int = 32768, cache_dir: str | None = MODEL_CACHE_DIR):
        self.model_dir = model_dir
        self.max_seq_length = max_seq_length
        self.cache_dir = cache_dir
        self.model = None
        self.tokenizer = None
        
    def load_model(self, dtype: torch.dtype = torch.bfloat16):
        """Load model đã fine-tune"""
        print(f"🔄 Đang load model từ: {self.model_dir}")
        
        checkpoint_path = Path(self.model_dir)
        adapter_config_path = checkpoint_path / "adapter_config.json"
        
        # Load với adapter nếu có
        if checkpoint_path.is_dir() and adapter_config_path.exists():
            try:
                with open(adapter_config_path, "r", encoding="utf-8") as f:
                    adapter = json.load(f)
                base_name = adapter.get("base_model_name_or_path")
                
                if not base_name:
                    raise ValueError("adapter_config.json thiếu base_model_name_or_path")
                
                print(f"   Base model: {base_name}")
                
                # Load base model
                device_map = {"": torch.cuda.current_device()} if torch.cuda.is_available() else None
                self.model, self.tokenizer = FastLanguageModel.from_pretrained(
                    model_name=base_name,
                    max_seq_length=self.max_seq_length,
                    dtype=dtype,
                    device_map=device_map,
                    load_in_4bit=False,
                    load_in_8bit=False,
                    cache_dir=self.cache_dir,
                )
                
                # Load adapter
                self.model = PeftModel.from_pretrained(self.model, str(checkpoint_path), dtype=dtype)
                self.model = FastLanguageModel.patch_peft_model(self.model, use_gradient_checkpointing="unsloth")
                
                # Load tokenizer từ checkpoint nếu có
                for name in ("tokenizer_config.json", "tokenizer.json"):
                    if (checkpoint_path / name).exists():
                        from transformers import AutoTokenizer
                        self.tokenizer = AutoTokenizer.from_pretrained(str(checkpoint_path), cache_dir=self.cache_dir)
                        break
                        
            except Exception as e:
                print(f"   ⚠️  Load adapter thất bại ({e}), thử load trực tiếp...")
                self.model, self.tokenizer = FastLanguageModel.from_pretrained(
                    model_name=self.model_dir,
                    max_seq_length=self.max_seq_length,
                    dtype=dtype,
                    cache_dir=self.cache_dir,
                )
        else:
            # Load trực tiếp
            self.model, self.tokenizer = FastLanguageModel.from_pretrained(
                model_name=self.model_dir,
                max_seq_length=self.max_seq_length,
                dtype=dtype,
                cache_dir=self.cache_dir,
            )
        
        # Set inference mode
        FastLanguageModel.for_inference(self.model)
        
        # Move to GPU nếu có
        if torch.cuda.is_available():
            device = torch.device("cuda")
            self.model = self.model.to(device)
            print(f"   ✅ Model đã sẵn sàng trên GPU")
        else:
            print(f"   ✅ Model đã sẵn sàng trên CPU")
            
        return self.model, self.tokenizer
    
    def _build_prompt(self, text: str, enable_thinking: bool = False) -> str:
        """Tạo prompt theo format training"""
        system_prompt = (
            "You are a Bahnar→Vietnamese translator. "
            "Translate accurately and naturally. "
            "Output only the translation."
        )
        instruction = (
            "Translate the following text from Bahnar to Vietnamese. "
            "Output only the translation.\n"
        )
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"{instruction}{text}"}
        ]
        
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking
        )
        
        return prompt
    
    def translate_single(self, text: str, 
                        max_new_tokens: int = 2048,
                        temperature: float = 0.0,
                        top_p: float = 1.0,
                        top_k: int = 0,
                        repetition_penalty: float = 1.1,
                        num_beams: int = 1) -> str:
        """Dịch một câu đơn"""
        
        prompt = self._build_prompt(text, enable_thinking=False)
        
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_seq_length
        ).to(self.model.device)
        
        gen_kwargs = dict(
            **inputs,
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
            gen_kwargs["use_cache"] = False  # PEFT/Unsloth: tránh lỗi reorder_cache
        with torch.no_grad():
            outputs = self.model.generate(**gen_kwargs)
        
        output_ids = outputs[0].tolist()
        
        # Tìm token </think> (151668) để bỏ phần thinking
        try:
            index = len(output_ids) - output_ids[::-1].index(151668)
            content = self.tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip()
        except (ValueError, IndexError):
            # Không có thinking token, decode toàn bộ
            content = self.tokenizer.decode(output_ids, skip_special_tokens=True).strip()
        
        return content
    
    def translate_batch(self, texts: List[str],
                       max_new_tokens: int = 2048,
                       temperature: float = 0.0,
                       top_p: float = 1.0,
                       top_k: int = 0,
                       repetition_penalty: float = 1.1,
                       num_beams: int = 1,
                       batch_size: int = 8,
                       return_raw: bool = True):
        """
        Dịch nhiều câu với batch processing.
        Nếu return_raw=True, trả về (translations, raw_outputs); ngược lại trả về translations.
        """
        results = []
        raw_results = [] if return_raw else None
        total = len(texts)
        
        for start in tqdm(range(0, total, batch_size), desc="Đang dịch"):
            end = min(start + batch_size, total)
            batch_texts = texts[start:end]
            
            # Tạo prompts
            prompts = [self._build_prompt(text, enable_thinking=False) for text in batch_texts]
            
            # Tokenize batch
            batch = self.tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                padding_side="left",
                max_length=self.max_seq_length,
                return_attention_mask=True,
            ).to(self.model.device)
            
            input_lens = batch["attention_mask"].sum(dim=1).tolist()
            
            # Generate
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
                gen_kwargs["use_cache"] = False  # PEFT/Unsloth: tránh lỗi reorder_cache
            with torch.no_grad():
                outputs = self.model.generate(**gen_kwargs)
            
            # Decode từng output
            eos_id = self.tokenizer.eos_token_id
            eos_ids = {eos_id} if not isinstance(eos_id, (list, tuple)) else set(eos_id)
            
            for out_ids, in_len in zip(outputs.tolist(), input_lens):

                                # Raw: toàn bộ phần generate (trước khi bỏ thinking / cắt EOS)
                if return_raw:
                    raw_text = self.tokenizer.decode(out_ids, skip_special_tokens=True).strip()
                    raw_results.append(raw_text)

                gen_ids = out_ids[in_len:]
                
                # Bỏ thinking token nếu có
                try:
                    idx = len(gen_ids) - 1 - gen_ids[::-1].index(151668)
                    gen_ids = gen_ids[idx + 1:]
                except (ValueError, IndexError):
                    pass
                
                # Cắt tại EOS
                for j, tid in enumerate(gen_ids):
                    if tid in eos_ids:
                        gen_ids = gen_ids[:j]
                        break
                
                text = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
                results.append(text)
        
        if return_raw:
            return results, raw_results
        return results
    
    def translate_file(self, input_file: str, output_file: str, batch_size: int = 8, num_beams: int = 1):
        """Dịch từ file text (mỗi dòng một câu)"""
        
        print(f"📄 Đọc file: {input_file}")
        with open(input_file, 'r', encoding='utf-8') as f:
            lines = [line.strip() for line in f if line.strip()]
        
        print(f"   Tìm thấy {len(lines)} câu")
        
        # Dịch batch (chỉ cần bản đã xử lý cho file text)
        translations = self.translate_batch(lines, batch_size=batch_size, num_beams=num_beams)
        
        # Tạo thư mục output nếu chưa có
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Lưu kết quả
        print(f"💾 Lưu kết quả vào: {output_file}")
        with open(output_file, 'w', encoding='utf-8') as f:
            for trans in translations:
                f.write(trans + '\n')
        
        print(f"✅ Hoàn thành!")
    
    def translate_csv(self, input_csv: str, output_csv: str, 
                     src_column: str = "Tiếng Bahnar",
                     batch_size: int = 8,
                     num_beams: int = 1):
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
            texts, batch_size=batch_size, num_beams=num_beams, return_raw=False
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
    parser.add_argument(
        "--max-seq-length",
        type=int,
        default=32768,
        help="Độ dài sequence tối đa (mặc định: 32768)"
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
    
    args = parser.parse_args()
    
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
        max_seq_length=args.max_seq_length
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
            num_beams=args.num_beams
        )
        
    elif args.input_csv:
        # CSV translation
        inferencer.translate_csv(
            input_csv=args.input_csv,
            output_csv=args.output_csv,
            src_column=args.src_column,
            batch_size=args.batch_size,
            num_beams=args.num_beams
        )
    
    print("\n" + "="*70)
    print("🎉 Hoàn thành!")
    print("="*70)


if __name__ == "__main__":
    main()
