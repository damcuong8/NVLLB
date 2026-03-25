import torch
import sacrebleu
from transformers import TrainerCallback
from typing import List, Dict, Optional
from tqdm import tqdm
from dataset import BidirectionalDataset

try:
    from comet import download_model, load_from_checkpoint
    COMET_AVAILABLE = True
except ImportError:
    COMET_AVAILABLE = False


class MTMetricsCallback(TrainerCallback):
    """
    Callback để tính BLEU, chrF++, và COMET trong quá trình training.
    Sử dụng model.generate() để tạo translations và so sánh với references.
    Dùng cho task dịch Bahnar ↔ Việt (ba2vi, có thể mở rộng vi2ba).
    """
    
    def __init__(
        self,
        eval_dataset: BidirectionalDataset,
        tokenizer,
        max_eval_samples: Optional[int] = None,
        directions: List[str] = ["ba2vi"],
        max_seq_length: int = 32768,
        max_new_tokens: int = 32768,
        temperature: float = 0.0,
        top_p: float = 0.85,
        top_k: int = 10,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        load_comet: bool = False,
        eval_metric_key: str = "eval_bleu",  # Metric key để theo dõi best model
    ):
        """
        Args:
            eval_dataset: Dataset để evaluate (BidirectionalDataset)
            tokenizer: Tokenizer instance
            max_eval_samples: Số lượng samples tối đa để evaluate (None = tất cả)
            directions: List các chiều cần evaluate, ví dụ ["ba2vi"] hoặc ["ba2vi", "vi2ba"]
            max_new_tokens: Max tokens khi generate
            temperature, top_p, repetition_penalty: Generation parameters
            load_comet: Có load COMET model không
            eval_metric_key: Metric key để chọn best model (mặc định là eval_bleu)
        """
        self.eval_dataset = eval_dataset
        self.tokenizer = tokenizer
        self.max_eval_samples = max_eval_samples
        self.directions = directions
        self.max_new_tokens = max_new_tokens
        self.max_seq_length = max_seq_length
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.min_p = min_p
        self.repetition_penalty = repetition_penalty
        self.eval_metric_key = eval_metric_key
        
        # Load COMET model nếu cần
        self.comet_model = None
        if load_comet and COMET_AVAILABLE:
            try:
                print("   Loading COMET model for training evaluation...")
                comet_model_path = download_model("Unbabel/wmt22-comet-da")
                self.comet_model = load_from_checkpoint(comet_model_path)
                print("   COMET model loaded successfully")
            except Exception as e:
                print(f"   Warning: Could not load COMET model: {e}")
                self.comet_model = None
    
    def _generate_translations(
        self, 
        model, 
        dataset: BidirectionalDataset, 
        direction: str,
        max_samples: Optional[int] = None
    ) -> tuple:
        """Generate translations cho một direction"""
        model.eval()
        
        predictions = []
        references = []
        sources = []
        
        # Dataset Bahnar–Việt: một chiều (ba2vi) nên toàn bộ dataset thuộc chiều đó
        # Nếu sau này có thêm vi2ba, cần dataset có real_len tách hai nửa
        if direction == "ba2vi":
            indices = range(0, len(dataset))
        elif direction == "vi2ba":
            # Vi2ba: nếu dataset hỗ trợ hai chiều, dùng nửa sau
            indices = range(getattr(dataset, "real_len", len(dataset)), len(dataset))
        else:
            indices = range(0, len(dataset))
        
        if max_samples:
            indices = list(indices)[:max_samples]
        
        device = next(model.parameters()).device
        
        with torch.no_grad():
            for idx in tqdm(indices, desc=f"Evaluating {direction}", leave=False):
                sample = dataset[idx]
                
                # Build prompt
                prompt = dataset._build_prompt(sample['src_text'], direction)
                
                # Tokenize prompt
                inputs = self.tokenizer(
                    prompt,
                    return_tensors="pt",
                    truncation=True,
                    max_length=self.max_seq_length  # Reasonable limit for prompt
                ).to(device)
                
                # Generate translation
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    top_k=self.top_k,
                    min_p=self.min_p,
                    repetition_penalty=self.repetition_penalty,
                    do_sample=self.temperature > 0,
                    num_beams=1,
                    pad_token_id=self.tokenizer.eos_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )
                
                # Decode output (skip prompt tokens)
                prompt_len = inputs['input_ids'].shape[1]
                output_ids = outputs[0][prompt_len:].tolist()
                
                # Remove thinking token nếu có (token 151668)
                try:
                    if 151668 in output_ids:
                        index = output_ids.index(151668)
                        output_ids = output_ids[index+1:]
                except:
                    pass
                
                # Remove EOS token và decode
                try:
                    eos_idx = output_ids.index(self.tokenizer.eos_token_id)
                    output_ids = output_ids[:eos_idx]
                except ValueError:
                    pass
                
                prediction = self.tokenizer.decode(output_ids, skip_special_tokens=True).strip()
                
                predictions.append(prediction)
                references.append(sample['tgt_text'])
                sources.append(sample['src_text'])
        
        return predictions, references, sources
    
    def _calculate_metrics(
        self, 
        predictions: List[str], 
        references: List[str],
        sources: Optional[List[str]] = None
    ) -> Dict:
        """Tính các metrics: BLEU, chrF++, COMET"""
        
        list_of_references = [references]
        metrics = {}
        
        # 1. BLEU
        try:
            bleu = sacrebleu.corpus_bleu(predictions, list_of_references)
            bleu_sig = ""
            if hasattr(bleu, "signature"):
                bleu_sig = str(bleu.signature)
            metrics['bleu'] = float(bleu.score)
            metrics['bleu_signature'] = bleu_sig
        except Exception as e:
            print(f"BLEU Error: {e}")
            metrics['bleu'] = 0.0
            metrics['bleu_signature'] = ""
        
        # 2. chrF++
        try:
            chrf = sacrebleu.corpus_chrf(predictions, list_of_references, word_order=2)
            chrf_sig = ""
            if hasattr(chrf, "signature"):
                chrf_sig = str(chrf.signature)
            metrics['chrf_plus'] = float(chrf.score)
            metrics['chrf_plus_signature'] = chrf_sig
        except Exception as e:
            print(f"chrF++ Error: {e}")
            metrics['chrf_plus'] = 0.0
            metrics['chrf_plus_signature'] = ""
        
        # 3. COMET
        if sources is not None and self.comet_model is not None:
            try:
                comet_data = [
                    {"src": src, "mt": pred, "ref": ref}
                    for src, pred, ref in zip(sources, predictions, references)
                ]
                comet_output = self.comet_model.predict(
                    comet_data,
                    batch_size=256,
                    gpus=1 if torch.cuda.is_available() else 0,
                )
                metrics['comet'] = float(comet_output.system_score)
            except Exception as e:
                print(f"COMET Error: {e}")
                metrics['comet'] = None
        else:
            metrics['comet'] = None
        
        return metrics
    
    def on_evaluate(self, args, state, control, model=None, logs=None, **kwargs):
        """
        Được gọi sau mỗi lần evaluation.
        Tính metrics và log vào wandb/console.
        """
        if model is None:
            return
        
        print(f"\n{'='*70}")
        print(f"📊 TÍNH METRICS TRONG QUÁ TRÌNH TRAINING (Step {state.global_step})")
        print("="*70)
        
        # Tính metrics cho từng direction
        all_metrics = {}
        
        for direction in self.directions:
            print(f"\n📍 Evaluating direction: {direction.upper()}")
            
            # Generate translations
            predictions, references, sources = self._generate_translations(
                model=model,
                dataset=self.eval_dataset,
                direction=direction,
                max_samples=self.max_eval_samples
            )
            
            # Calculate metrics
            metrics = self._calculate_metrics(predictions, references, sources)
            
            # Log với prefix theo direction
            for metric_name, metric_value in metrics.items():
                if metric_value is not None and metric_name != 'bleu_signature' and metric_name != 'chrf_plus_signature':
                    key = f"eval_{direction}_{metric_name}"
                    all_metrics[key] = metric_value
            
            # Print results
            print(f"   BLEU ({direction}): {metrics['bleu']:.4f}")
            print(f"   chrF++ ({direction}): {metrics['chrf_plus']:.4f}")
            if metrics['comet'] is not None:
                print(f"   COMET ({direction}): {metrics['comet']:.4f}")
        
        # eval_bleu / eval_chrf_plus: dùng cho best model (một chiều hoặc trung bình hai chiều)
        if len(self.directions) == 1:
            d = self.directions[0]
            all_metrics['eval_bleu'] = all_metrics.get(f'eval_{d}_bleu', 0.0)
            all_metrics['eval_chrf_plus'] = all_metrics.get(f'eval_{d}_chrf_plus', 0.0)
        elif len(self.directions) == 2:
            b1 = all_metrics.get(f'eval_{self.directions[0]}_bleu', 0.0)
            b2 = all_metrics.get(f'eval_{self.directions[1]}_bleu', 0.0)
            avg_bleu = (b1 + b2) / 2.0
            all_metrics['eval_bleu'] = avg_bleu
            c1 = all_metrics.get(f'eval_{self.directions[0]}_chrf_plus', 0.0)
            c2 = all_metrics.get(f'eval_{self.directions[1]}_chrf_plus', 0.0)
            avg_chrf = (c1 + c2) / 2.0
            all_metrics['eval_chrf_plus'] = avg_chrf
            print(f"\n   Average BLEU: {avg_bleu:.4f}")
            print(f"   Average chrF++: {avg_chrf:.4f}")
        
        # Log metrics vào logs dictionary (sẽ được trainer tự động log vào wandb)
        if logs is not None:
            logs.update(all_metrics)
        
        print("="*70 + "\n")

