import json
import os
import torch
import sacrebleu
from pathlib import Path
from typing import List, Dict, Optional
from tqdm import tqdm
from unsloth import FastLanguageModel
from peft import PeftModel

try:
    from comet import download_model, load_from_checkpoint
    COMET_AVAILABLE = True
except ImportError:
    COMET_AVAILABLE = False
    print("Warning: COMET not available. Install with: pip install unbabel-comet")

from dataset import BidirectionalDataset


class MedicalMTEvaluator:
    """Đánh giá cho Medical MT"""

    def __init__(self, model_dir: str, max_seq_length: int = 32768, load_comet: bool = False, debug: bool = True):
        self.model_dir = model_dir
        self.max_seq_length = max_seq_length
        self.model = None
        self.tokenizer = None
        self.comet_model = None
        self.debug = debug

        if load_comet and COMET_AVAILABLE:
            try:
                print("   Đang load COMET model...")
                comet_model_path = download_model("Unbabel/wmt22-comet-da")
                self.comet_model = load_from_checkpoint(comet_model_path)
                print("   COMET model đã sẵn sàng")
            except Exception as e:
                print(f"   Warning: Không thể load COMET model: {e}")
                self.comet_model = None

    def load_finetuned_model(self, dtype: torch.dtype = torch.bfloat16):
        """Load model đã fine-tune. Load base giống train (từ cache), rồi gắn adapter từ checkpoint."""
        print(f"   Đang load model từ {self.model_dir}")

        checkpoint_path = Path(self.model_dir)
        adapter_config_path = checkpoint_path / "adapter_config.json"

        # Có adapter_config → load base bằng TÊN (giống train), rồi gắn adapter → dùng đúng cache như train
        if checkpoint_path.is_dir() and adapter_config_path.exists():
            try:
                with open(adapter_config_path, "r", encoding="utf-8") as f:
                    adapter = json.load(f)
                base_name = adapter.get("base_model_name_or_path")
                if not base_name:
                    raise ValueError("adapter_config.json thiếu base_model_name_or_path")
                print(f"   [DEBUG MODEL] Checkpoint dùng base: {base_name}")
                print(f"   [DEBUG] Load base bằng tên (giống train) để dùng cache, rồi gắn adapter từ checkpoint.")

                # Dùng GPU hiện tại nếu có, tránh device None trong inference
                device_map = {"": torch.cuda.current_device()} if torch.cuda.is_available() else None
                self.model, self.tokenizer = FastLanguageModel.from_pretrained(
                    model_name=base_name,
                    max_seq_length=self.max_seq_length,
                    dtype=dtype,
                    device_map=device_map,
                    load_in_4bit=False,
                    load_in_8bit=False,
                )
                self.model = PeftModel.from_pretrained(self.model, str(checkpoint_path), dtype=dtype)
                self.model = FastLanguageModel.patch_peft_model(self.model, use_gradient_checkpointing="unsloth")

                # Tokenizer: ưu tiên từ checkpoint (nếu có), không thì giữ từ base
                for name in ("tokenizer_config.json", "tokenizer.json"):
                    if (checkpoint_path / name).exists():
                        from transformers import AutoTokenizer
                        self.tokenizer = AutoTokenizer.from_pretrained(str(checkpoint_path))
                        break
            except Exception as e:
                print(f"   [DEBUG] Load 2 bước lỗi ({e}), fallback load trực tiếp checkpoint.")
                self.model, self.tokenizer = FastLanguageModel.from_pretrained(
                    model_name=self.model_dir,
                    max_seq_length=self.max_seq_length,
                    dtype=dtype,
                )
        else:
            # Full model hoặc không có adapter_config → load một lần như cũ
            print(f"   [DEBUG MODEL] Không thấy adapter_config.json, load trực tiếp.")
            self.model, self.tokenizer = FastLanguageModel.from_pretrained(
                model_name=self.model_dir,
                max_seq_length=self.max_seq_length,
                dtype=dtype,
            )

        FastLanguageModel.for_inference(self.model)
        
        # Đảm bảo model ở GPU nếu có GPU
        if torch.cuda.is_available():
            device = torch.device("cuda")
            self.model = self.model.to(device)
        else:
            device = torch.device("cpu")
        
        # Kiểm tra và hiển thị thông tin device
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
        """Load mô hình gốc (chưa fine-tune) — cùng cách với train, dùng cache mặc định."""
        print(f"   Đang load mô hình gốc: {base_model_name}")
        self.model, self.tokenizer = FastLanguageModel.from_pretrained(
            model_name=base_model_name,
            max_seq_length=self.max_seq_length,
            dtype=dtype,
        )

        FastLanguageModel.for_inference(self.model)
        
        # Đảm bảo model ở GPU nếu có GPU
        if torch.cuda.is_available():
            device = torch.device("cuda")
            self.model = self.model.to(device)
        else:
            device = torch.device("cpu")
        
        # Kiểm tra và hiển thị thông tin device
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

    def controlled_inference(self, prompt: str, max_new_tokens: int = 32768,
                             temperature: torch.float = 0.0, top_p: torch.float = 0.8,
                             top_k: torch.int = 10,
                             min_p: torch.float = 0.0,
                             repetition_penalty: torch.float = 1.0) -> str:
        """Inference cẩn thận với các tham số tránh hallucination"""

        inputs = self.tokenizer(
            prompt, 
            return_tensors="pt",
            truncation=True, 
            max_length=self.max_seq_length
        ).to(self.model.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
                do_sample=temperature > 0,
                num_beams=1,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        output_ids = outputs[0].tolist()
        # rindex finding 151668 (</think>)
        index = len(output_ids) - output_ids[::-1].index(151668)
        
        thinking_content = self.tokenizer.decode(output_ids[:index], skip_special_tokens=True).strip("\n")
        content = self.tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")
        
        return content

    def controlled_inference_batch(self, prompts: List[str], max_new_tokens: int = 512,
                                   temperature: float = 0.3, top_p: float = 0.85,
                                   top_k: int = 10, repetition_penalty: float = 1.1) -> List[str]:
        """Inference một batch prompts, trả về list chuỗi dịch (không in thinking/content)."""
        if not prompts:
            return []
        device = next(self.model.parameters()).device
        # Pad batch: pad đến độ dài mẫu dài nhất trong batch (longest), tránh pad thừa
        batch = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            padding_side="left",
            max_length=self.max_seq_length,
            return_attention_mask=True,
        ).to(device)
        print(batch["input_ids"])
        input_lens = batch["attention_mask"].sum(dim=1).tolist()

        with torch.no_grad():
            outputs = self.model.generate(
                **batch,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
                do_sample=temperature > 0,
                num_beams=1,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        eos_id = self.tokenizer.eos_token_id
        if isinstance(eos_id, (list, tuple)):
            eos_ids = set(eos_id)
        else:
            eos_ids = {eos_id}

        results = []
        for i, (out_ids, in_len) in enumerate(zip(outputs.tolist(), input_lens)):
            gen_ids = out_ids[in_len:]
            try:
                idx = len(gen_ids) - 1 - gen_ids[::-1].index(151668)
                gen_ids = gen_ids[idx + 1:]
            except (ValueError, IndexError):
                pass
            # Cắt tại EOS: bỏ mọi token từ EOS trở đi (tránh pad / token thừa)
            for j, tid in enumerate(gen_ids):
                if tid in eos_ids:
                    gen_ids = gen_ids[:j]
                    break
            text = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            results.append(text)
        return results

    def translate_test_set(self, test_csv_file: str,
                           output_file: str,
                           batch_progress: int = 50,
                           batch_size: int = 8) -> tuple:
        """
        Dịch toàn bộ test set Bahnar→Việt. Dùng batch_size mẫu mỗi lần generate (mặc định 8).
        """
        direction = "ba2vi"
        print(f"  Đang dịch test set Bahnar→Việt...")
        print(f"  Direction: {direction}, batch_size: {batch_size}")

        # Sử dụng BidirectionalDataset CSV Bahnar–Việt (cùng format với train)
        dataset = BidirectionalDataset(
            csv_paths=test_csv_file,
            tokenizer=self.tokenizer,
            src_column="Tiếng Bahnar",
            tgt_column="Tiếng Việt",
            teacher_column=None,
            direction=direction,
            enable_thinking=False,
            max_seq_length=self.max_seq_length,
        )

        predictions = []
        references = []
        inputs = []
        total_samples = len(dataset)

        for start in tqdm(range(0, total_samples, batch_size), desc=f"Dịch {direction}"):
            end = min(start + batch_size, total_samples)
            batch_prompts = []
            batch_refs = []
            batch_src = []
            for idx in range(start, end):
                sample = dataset[idx]
                prompt = dataset._build_prompt(sample["src_text"], direction)
                batch_prompts.append(prompt)
                batch_refs.append(sample["tgt_text"])
                batch_src.append(sample["src_text"])

            batch_preds = self.controlled_inference_batch(
                batch_prompts,
                max_new_tokens=2048,
                temperature=0.0,
                top_p=0.85,
                repetition_penalty=1.1,
            )
            predictions.extend(batch_preds)
            references.extend(batch_refs)
            inputs.extend(batch_src)

        # Lưu kết quả với step và metadata
        results = {
            "metadata": {
                "direction": direction,
                "total_samples": total_samples,
                "test_csv_file": test_csv_file,
            },
            "data": []
        }
        
        for step, (inp, ref, pred) in enumerate(zip(inputs, references, predictions), start=1):
            results["data"].append({
                "step": step,
                "input": inp,
                "reference": ref,
                "prediction": pred
            })
        
        Path(output_file).parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        print(f"  Đã lưu predictions vào {output_file}")
        print(f"  - Tổng số samples: {total_samples}")
        
        return predictions, references, inputs

    def calculate_metrics(self, predictions: List[str], references: List[str], 
                         sources: Optional[List[str]] = None) -> Dict:
        """Tính các metrics: BLEU (sacrebleu), chrF++, và COMET"""
        
        # Chuẩn bị references cho sacrebleu (format: list of reference corpora)
        list_of_references = [references]
        
        # 1. Tính BLEU với sacrebleu
        try:
            sacre_bleu = sacrebleu.corpus_bleu(predictions, list_of_references)
            
            # Lấy signature nếu có
            bleu_sig = ""
            if hasattr(sacre_bleu, "signature"):
                bleu_sig = str(sacre_bleu.signature)
            elif hasattr(sacre_bleu, "format"):
                try:
                    fmt = sacre_bleu.format()
                    bleu_sig = str(fmt.get("signature", ""))
                except Exception:
                    bleu_sig = ""
            
            sacrebleu_results = {
                "BLEU": sacre_bleu.score,
                "BLEU_1": sacre_bleu.precisions[0],
                "BLEU_2": sacre_bleu.precisions[1],
                "BLEU_3": sacre_bleu.precisions[2],
                "BLEU_4": sacre_bleu.precisions[3],
                "BP": sacre_bleu.bp,
                "ratio": sacre_bleu.sys_len / sacre_bleu.ref_len if sacre_bleu.ref_len > 0 else 0,
                "signature": bleu_sig,
            }
        except Exception as e:
            print(f"BLEU Error: {e}")
            sacrebleu_results = {
                "BLEU": 0.0,
                "BLEU_1": 0.0,
                "BLEU_2": 0.0,
                "BLEU_3": 0.0,
                "BLEU_4": 0.0,
                "BP": 0.0,
                "ratio": 0.0,
                "signature": "",
            }
        
        # 2. Tính chrF++ với sacrebleu
        try:
            chrf_plus = sacrebleu.corpus_chrf(predictions, list_of_references, word_order=2)
            
            # Lấy signature nếu có
            chrf_sig = ""
            if hasattr(chrf_plus, "signature"):
                chrf_sig = str(chrf_plus.signature)
            elif hasattr(chrf_plus, "format"):
                try:
                    fmt = chrf_plus.format()
                    chrf_sig = str(fmt.get("signature", ""))
                except Exception:
                    chrf_sig = ""
            
            chrf_results = {
                "score": float(chrf_plus.score),
                "signature": chrf_sig,
            }
        except Exception as e:
            print(f"chrF++ Error: {e}")
            chrf_results = {
                "score": 0.0,
                "signature": "",
            }
        
        # 3. Tính COMET nếu có sources và model
        comet_score = None
        if sources is not None and self.comet_model is not None:
            try:
                # Chuẩn bị data cho COMET (list of dicts)
                comet_data = [
                    {"src": src, "mt": pred, "ref": ref}
                    for src, pred, ref in zip(sources, predictions, references)
                ]
                
                # Tính COMET scores
                comet_output = self.comet_model.predict(
                    comet_data,
                    batch_size=2048,
                    gpus=1 if torch.cuda.is_available() else 0,
                )
                # Sử dụng system_score làm metric chính
                comet_score = float(comet_output.system_score)
            except Exception as e:
                print(f"COMET Error: {e}")
                import traceback
                traceback.print_exc()
                comet_score = None
        
        results = {
            "sacrebleu": sacrebleu_results,
            "chrf_plus": chrf_results,
            "comet": comet_score,
        }
        
        return results
    
    def calculate_bleu(self, predictions: List[str], references: List[str]) -> Dict:
        """Tính BLEU score với sacrebleu (deprecated, dùng calculate_metrics)"""
        return self.calculate_metrics(predictions, references)

    def evaluate_full_pipeline(self, test_csv_file: str,
                               output_dir: str = "./evaluation_ba2vi",
                               batch_size: int = 8) -> Dict:
        """
        Pipeline đánh giá: translate + evaluate metrics (BLEU, chrF++, COMET)
        cho task dịch Bahnar→Việt (ba2vi). batch_size: số mẫu mỗi lần generate (mặc định 8).
        """
        direction = "ba2vi"

        Path(output_dir).mkdir(parents=True, exist_ok=True)
        print(f"\n{'='*70}")
        print(f"📍 ĐÁNH GIÁ CHIỀU: {direction.upper()}")
        print("="*70)

        # 1. Translate (theo batch)
        predictions_file = f"{output_dir}/predictions.json"
        predictions, references, sources = self.translate_test_set(
            test_csv_file=test_csv_file,
            output_file=predictions_file,
            batch_size=batch_size,
        )
        
        # 2. Calculate Metrics (BLEU, chrF++, COMET)
        print(f"\n{'='*70}")
        print("📈 ĐÁNH GIÁ METRICS")
        print("="*70)
        
        metrics_results = self.calculate_metrics(predictions, references, sources=sources)
        
        print(f"\n🎯 KẾT QUẢ METRICS ({direction.upper()}):")
        print(f"\n   📊 SACREBLEU:")
        print(f"   - BLEU Score: {metrics_results['sacrebleu']['BLEU']:.2f}")
        print(f"   - BLEU-1: {metrics_results['sacrebleu']['BLEU_1']:.2f}")
        print(f"   - BLEU-2: {metrics_results['sacrebleu']['BLEU_2']:.2f}")
        print(f"   - BLEU-3: {metrics_results['sacrebleu']['BLEU_3']:.2f}")
        print(f"   - BLEU-4: {metrics_results['sacrebleu']['BLEU_4']:.2f}")
        print(f"   - Brevity Penalty: {metrics_results['sacrebleu']['BP']:.3f}")
        if metrics_results['sacrebleu'].get('signature'):
            print(f"   - Signature: {metrics_results['sacrebleu']['signature']}")
        
        print(f"\n   📊 chrF++:")
        print(f"   - chrF++ Score: {metrics_results['chrf_plus']['score']:.4f}")
        if metrics_results['chrf_plus'].get('signature'):
            print(f"   - Signature: {metrics_results['chrf_plus']['signature']}")
        
        if metrics_results['comet'] is not None:
            print(f"\n   📊 COMET:")
            print(f"   - COMET Score: {metrics_results['comet']:.4f}")
        else:
            print(f"\n   📊 COMET: N/A (không có model hoặc sources)")
        
        # Lưu kết quả metrics với metadata
        metrics_output = {
            "metadata": {
                "direction": direction,
                "test_csv_file": test_csv_file,
                "output_dir": output_dir,
                "total_samples": len(predictions)
            },
            "metrics": metrics_results
        }
        
        with open(f"{output_dir}/metrics.json", 'w', encoding='utf-8') as f:
            json.dump(metrics_output, f, ensure_ascii=False, indent=2)
        
        # Lưu file tương thích với tên cũ (chỉ metrics, không có metadata)
        with open(f"{output_dir}/bleu_scores.json", 'w', encoding='utf-8') as f:
            json.dump(metrics_results, f, ensure_ascii=False, indent=2)
        
        print(f"\n✅ ĐÃ LƯU KẾT QUẢ VÀO: {output_dir}/")
        print(f"  - predictions.json: Kết quả dịch với step và metadata")
        print(f"  - metrics.json: Metrics với metadata")
        print(f"  - bleu_scores.json: Metrics (format cũ, tương thích)")
        
        return {"metrics": metrics_results}

    def inference(self, input_text: str,
                  max_new_tokens: int = 32768) -> str:
        """
        Dịch một câu Bahnar→Việt đơn lẻ - tạo dataset tạm để format prompt
        giống với BidirectionalDataset (direction='ba2vi').
        """

        direction = "ba2vi"

        # Tạo dataset tạm để dùng _build_prompt
        temp_dataset = BidirectionalDataset.__new__(BidirectionalDataset)
        temp_dataset.tokenizer = self.tokenizer
        temp_dataset.enable_thinking = False
        temp_dataset.system_prompt = (
            "You are a Bahnar→Vietnamese translator."
            "Translate accurately and naturally."
            "Output only the translation."
        )
        temp_dataset.instruction = {
            "ba2vi": "Translate the following text from Bahnar to Vietnamese. "
                     "Output only the translation.\n"
        }

        prompt = temp_dataset._build_prompt(input_text, direction)

        return self.controlled_inference(
            prompt, max_new_tokens=max_new_tokens,
            temperature=0.3, top_p=0.9, repetition_penalty=1.3
        )


if __name__ == "__main__":
    """
    Ví dụ chạy nhanh:
        python evaluator.py \\
            --model-dir ./bahnar_viet_t2t \\
            --test-csv /home/uet/cuongdam/ST/SST/bahnarvie_text/val.csv
    Nếu không truyền tham số, script sẽ cố đọc đường dẫn mặc định từ config.json.
    """
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate Bahnar→Vietnamese MT model")
    parser.add_argument(
        "--model-dir",
        type=str,
        default="./bahnar_viet_t2t/checkpoint-2572",
        help="Thư mục model đã fine-tune (mặc định: training.output_dir trong config.json)",
    )
    parser.add_argument(
        "--test-csv",
        type=str,
        default="./bahnarvie_text/final_test.csv",
        help="Đường dẫn file CSV test Bahnar–Việt (mặc định: data.val_csv_path trong config.json)",
    )
    parser.add_argument(
        "--max-seq-length",
        type=int,
        default=None,
        help="Max sequence length (mặc định: model.max_seq_length trong config.json)",
    )
    parser.add_argument(
        "--use-base-model",
        action="store_true",
        help="Nếu bật, dùng base model (model.model_name trong config.json) thay vì model fine-tune",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Số mẫu mỗi lần generate khi dịch test set (mặc định 8)",
    )

    args = parser.parse_args()

    # Đọc config để lấy default
    config_path = Path("config.json")
    if not config_path.exists():
        raise FileNotFoundError("Không tìm thấy config.json để suy ra đường dẫn mặc định.")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    model_dir = args.model_dir or cfg["training"]["output_dir"]
    test_csv = args.test_csv or cfg["data"].get("test_csv_path") or cfg["data"].get("val_csv_path")
    max_seq_length = args.max_seq_length or cfg["model"]["max_seq_length"]

    print(f"Model dir: {model_dir}")
    print(f"Test CSV: {test_csv}")
    print(f"Max seq length: {max_seq_length}")

    evaluator = MedicalMTEvaluator(
        model_dir=model_dir,
        max_seq_length=max_seq_length,
        load_comet=cfg["training"].get("load_comet_for_training", False),
    )

    if args.use_base_model:
        base_model_name = cfg["model"]["model_name"]
        evaluator.load_base_model(base_model_name=base_model_name)
    else:
        evaluator.load_finetuned_model()

    evaluator.evaluate_full_pipeline(
        test_csv_file=test_csv,
        output_dir="./evaluation_ba2vi",
        batch_size=args.batch_size,
    )