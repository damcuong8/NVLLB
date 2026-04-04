import csv
import json
import os
import torch
import sacrebleu
from pathlib import Path
from typing import List, Dict, Optional, Any, Union

from tqdm import tqdm

from inference import BahnarVietnameseInference, build_ba2vi_prompt

try:
    from comet import download_model, load_from_checkpoint
    COMET_AVAILABLE = True
except ImportError:
    COMET_AVAILABLE = False
    print("Warning: COMET not available. Install with: pip install unbabel-comet")

from train_utils import get_cache_dir

# Eval: str | list[str] | dict (chỉ dùng keys làm danh sách file, bỏ qua repeat như train).
CsvPathsSpec = Union[str, List[str], Dict[str, int]]


def load_ba2vi_eval_rows(
    csv_paths: CsvPathsSpec,
    src_column: str,
    tgt_column: str,
) -> List[tuple[str, str]]:
    """Đọc CSV eval Bahnar→Việt: mỗi file một lần, nối theo thứ tự; không lặp dòng."""
    if isinstance(csv_paths, str):
        _paths = [csv_paths]
    elif isinstance(csv_paths, dict):
        _paths = list(csv_paths.keys())
    else:
        _paths = list(csv_paths)

    all_rows: List[tuple[str, str]] = []
    for path in _paths:
        if not path or not os.path.exists(path):
            continue
        file_rows: List[tuple[str, str]] = []
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                src = (row.get(src_column) or "").strip()
                tgt = (row.get(tgt_column) or "").strip()
                if not src or not tgt:
                    continue
                file_rows.append((src, tgt))
        all_rows.extend(file_rows)
        print(f"[Eval] {os.path.basename(path)}: {len(file_rows)} rows")
    return all_rows

DEFAULT_EVALUATOR_CONFIG_NAME = "evaluator_config.json"

_DTYPE_MAP = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def build_eval_result_json_filename(
    base_model_name: str,
    *,
    checkpoint_dir: Optional[str] = None,
    use_base_only: bool = False,
) -> str:
    """
    Tên file một JSON duy nhất: <base_model_slug>__<checkpoint_folder>.json
    Ví dụ: unsloth_Qwen3.5-4B__checkpoint-845.json hoặc ...__base.json khi chỉ eval base.
    """
    def slug(s: str) -> str:
        s = (s or "model").strip()
        for a, b in (("/", "_"), ("\\", "_"), (" ", "_")):
            s = s.replace(a, b)
        out: List[str] = []
        for c in s:
            if c.isalnum() or c in "._-+":
                out.append(c)
            else:
                out.append("_")
        s = "".join(out).strip("._")
        while "__" in s:
            s = s.replace("__", "_")
        return s or "model"

    base_slug = slug(base_model_name)
    if use_base_only or not checkpoint_dir:
        stem = f"{base_slug}__base"
    else:
        ck_slug = slug(Path(str(checkpoint_dir)).name)
        stem = f"{base_slug}__{ck_slug}"
    return f"{stem}.json"


def _resolve_path(base_dir: Path, p: Optional[str]) -> Optional[Path]:
    if not p:
        return None
    path = Path(p)
    if path.is_absolute():
        return path.resolve()
    return (base_dir / path).resolve()


def load_evaluator_run_config(eval_config_path: Optional[str | Path] = None) -> Dict[str, Any]:
    """
    Đọc evaluator_config.json, merge với train config (train_config_path) cho các trường null.
    `csv_paths` lấy nguyên từ JSON; dict chỉ cần keys là path (eval không lặp theo value).
    """
    script_dir = Path(__file__).resolve().parent
    raw_path = Path(eval_config_path) if eval_config_path else script_dir / DEFAULT_EVALUATOR_CONFIG_NAME
    if not raw_path.is_absolute():
        raw_path = (Path.cwd() / raw_path).resolve()
    if not raw_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file config đánh giá: {raw_path}")

    with open(raw_path, encoding="utf-8") as f:
        ev = json.load(f)

    train_rel = ev.get("train_config_path") or "config.json"
    train_path = _resolve_path(raw_path.parent, train_rel)
    train: Dict[str, Any] = {}
    if train_path and train_path.is_file():
        with open(train_path, encoding="utf-8") as f:
            train = json.load(f)

    model_ev = ev.get("model") or {}
    data_ev = ev.get("data") or {}
    gen_ev = ev.get("generation") or {}
    out_ev = ev.get("output") or {}
    met_ev = ev.get("metrics") or {}
    run_ev = ev.get("runtime") or {}

    use_base = bool(model_ev.get("use_base_model", False))
    checkpoint_dir = model_ev.get("checkpoint_dir")
    resume = train.get("resume") or {}
    training = train.get("training") or {}
    data_tr = train.get("data") or {}
    model_tr = train.get("model") or {}

    if not use_base:
        ckpt = checkpoint_dir or resume.get("checkpoint_path") or training.get("output_dir")
        if not ckpt:
            raise ValueError(
                "Thiếu checkpoint: set model.checkpoint_dir trong evaluator_config.json "
                "hoặc resume.checkpoint_path / training.output_dir trong train config."
            )
        resolved_ckpt = _resolve_path(raw_path.parent, ckpt)
        if resolved_ckpt is None:
            raise ValueError("model.checkpoint_dir / checkpoint không hợp lệ")
        model_dir = str(resolved_ckpt)
    else:
        model_dir = str(script_dir)

    base_name = model_ev.get("base_model_name") or model_tr.get("model_name")
    if use_base and not base_name:
        raise ValueError("use_base_model=true cần model.base_model_name hoặc model.model_name trong train config.")

    # Ưu tiên csv_paths (tên trong evaluator_config) hoặc test_csv_path (tên cũ / train).
    test_csv = data_ev.get("csv_paths") or data_ev.get("test_csv_path")
    if test_csv in (None, "", [], {}):
        test_csv = data_tr.get("test_csv_path") or data_tr.get("val_csv_path")
    if test_csv in (None, "", [], {}):
        raise ValueError(
            "Thiếu test CSV: set data.csv_paths hoặc data.test_csv_path trong evaluator_config.json "
            "hoặc data.test_csv_path / data.val_csv_path trong train config "
            "(str, list[str], hoặc dict path→số — eval chỉ đọc mỗi path một lần)."
        )
    if isinstance(test_csv, dict):
        csv_paths = {str(k): int(v) for k, v in test_csv.items()}
    else:
        csv_paths = test_csv

    max_seq = run_ev.get("max_seq_length")
    if max_seq is None:
        max_seq = model_tr.get("max_seq_length", 32768)

    dtype_str = str(run_ev.get("dtype") or model_tr.get("dtype") or "bfloat16")
    dtype = _DTYPE_MAP.get(dtype_str, torch.bfloat16)

    load_comet = met_ev.get("load_comet")
    if load_comet is None:
        load_comet = bool(training.get("load_comet_for_training", False))

    comet_bs = int(met_ev.get("comet_predict_batch_size", 2048))

    output_dir = out_ev.get("output_dir") or "./evaluation_ba2vi"
    out_base = _resolve_path(raw_path.parent, output_dir)
    if out_base is None:
        out_base = Path(output_dir).resolve()

    # HF cache: giống train_kd — root cache_dir hoặc model.cache_dir; ưu tiên runtime.cache_dir trong eval config.
    cache_dir: Optional[str] = None
    if run_ev.get("cache_dir"):
        r = _resolve_path(raw_path.parent, str(run_ev["cache_dir"]))
        cache_dir = str(r) if r else None
    elif train_path and train_path.is_file():
        cd = get_cache_dir(train)
        if cd:
            r = _resolve_path(train_path.parent, str(cd))
            cache_dir = str(r) if r else str(Path(cd).expanduser().resolve())

    return {
        "eval_config_path": str(raw_path),
        "train_config_path": str(train_path) if train_path else None,
        "use_base_model": use_base,
        "model_dir": model_dir,
        "base_model_name": base_name,
        "csv_paths": csv_paths,
        "src_column": data_ev.get("src_column", "Tiếng Bahnar"),
        "tgt_column": data_ev.get("tgt_column", "Tiếng Việt"),
        "max_seq_length": int(max_seq),
        "dtype": dtype,
        "load_comet": bool(load_comet),
        "comet_predict_batch_size": comet_bs,
        "generation": {
            "batch_size": int(gen_ev.get("batch_size", 8)),
            "max_new_tokens": int(gen_ev.get("max_new_tokens", 2048)),
            "temperature": float(gen_ev.get("temperature", 0.0)),
            "top_p": float(gen_ev.get("top_p", 0.85)),
            "top_k": int(gen_ev.get("top_k", 10)),
            "repetition_penalty": float(gen_ev.get("repetition_penalty", 1.1)),
        },
        "output_dir": str(out_base),
        "cache_dir": cache_dir,
    }


class Evaluator:
    """Đánh giá cho Bahnar to Vietnamese"""

    def __init__(
        self,
        model_dir: str,
        max_seq_length: int = 32768,
        load_comet: bool = False,
        debug: bool = True,
        comet_predict_batch_size: int = 2048,
        cache_dir: Optional[str] = None,
    ):
        self.model_dir = model_dir
        self.max_seq_length = max_seq_length
        self.engine = BahnarVietnameseInference(
            model_dir=model_dir,
            max_seq_length=max_seq_length,
            cache_dir=cache_dir,
        )
        self.comet_model = None
        self.debug = debug
        self.comet_predict_batch_size = comet_predict_batch_size
        self.cache_dir = cache_dir

        if load_comet and COMET_AVAILABLE:
            try:
                print("   Đang load COMET model...")
                comet_model_path = download_model("Unbabel/wmt22-comet-da")
                self.comet_model = load_from_checkpoint(comet_model_path)
                print("   COMET model đã sẵn sàng")
            except Exception as e:
                print(f"   Warning: Không thể load COMET model: {e}")
                self.comet_model = None

    def translate_test_set(
        self,
        csv_paths: CsvPathsSpec,
        output_file: Optional[str] = None,
        batch_progress: int = 50,
        batch_size: int = 8,
        src_column: str = "Tiếng Bahnar",
        tgt_column: str = "Tiếng Việt",
        max_new_tokens: int = 2048,
        temperature: float = 0.0,
        top_p: float = 0.85,
        top_k: int = 10,
        repetition_penalty: float = 1.1,
    ) -> tuple:
        """
        Dịch toàn bộ test Bahnar→Việt: đọc CSV → build prompt (chat template) → sinh batch qua
        `BahnarVietnameseInference.generate`. Không dùng BidirectionalDataset (chỉ tối ưu train).
        """
        direction = "ba2vi"
        print(f"  Đang dịch test set Bahnar→Việt...")
        print(f"  Direction: {direction}, batch_size: {batch_size}")

        rows = load_ba2vi_eval_rows(csv_paths, src_column, tgt_column)
        if not rows:
            raise ValueError("Không có dòng eval hợp lệ (src/tgt rỗng hoặc file thiếu).")

        predictions = []
        references = []
        inputs = []
        total_samples = len(rows)

        for start in tqdm(range(0, total_samples, batch_size), desc=f"Dịch {direction}"):
            end = min(start + batch_size, total_samples)
            chunk = rows[start:end]
            batch_prompts = [
                build_ba2vi_prompt(self.engine.tokenizer, src, enable_thinking=False)
                for src, _ in chunk
            ]
            batch_refs = [tgt for _, tgt in chunk]
            batch_src = [src for src, _ in chunk]

            batch_preds = self.engine.generate(
                batch_prompts,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
            )
            predictions.extend(batch_preds)
            references.extend(batch_refs)
            inputs.extend(batch_src)

        samples = []
        for step, (inp, ref, pred) in enumerate(zip(inputs, references, predictions), start=1):
            samples.append({
                "step": step,
                "input": inp,
                "reference": ref,
                "prediction": pred,
            })

        pred_block = {
            "metadata": {
                "direction": direction,
                "total_samples": total_samples,
                "csv_paths": csv_paths,
            },
            "samples": samples,
        }

        if output_file:
            Path(output_file).parent.mkdir(parents=True, exist_ok=True)
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(pred_block, f, ensure_ascii=False, indent=2)
            print(f"  Đã lưu predictions vào {output_file}")

        print(f"  - Tổng số samples: {total_samples}")

        return predictions, references, inputs, pred_block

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
                    batch_size=self.comet_predict_batch_size,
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

    def evaluate_full_pipeline(
        self,
        csv_paths: CsvPathsSpec,
        output_dir: str = "./evaluation_ba2vi",
        batch_size: int = 8,
        src_column: str = "Tiếng Bahnar",
        tgt_column: str = "Tiếng Việt",
        max_new_tokens: int = 2048,
        temperature: float = 0.0,
        top_p: float = 0.85,
        top_k: int = 10,
        repetition_penalty: float = 1.1,
        base_model_name: str = "model",
        checkpoint_dir: Optional[str] = None,
        use_base_only: bool = False,
    ) -> Dict:
        """
        Pipeline đánh giá: translate + metrics; ghi **một** file JSON
        `{base_model}__{checkpoint|base}.json` trong output_dir (metadata + metrics + samples).
        """
        direction = "ba2vi"

        Path(output_dir).mkdir(parents=True, exist_ok=True)
        print(f"\n{'='*70}")
        print(f"📍 ĐÁNH GIÁ CHIỀU: {direction.upper()}")
        print("="*70)

        # 1. Translate (theo batch) — không ghi file riêng; gộp sau bước 2
        predictions, references, sources, pred_block = self.translate_test_set(
            csv_paths=csv_paths,
            output_file=None,
            batch_size=batch_size,
            src_column=src_column,
            tgt_column=tgt_column,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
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
        
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        result_name = build_eval_result_json_filename(
            base_model_name,
            checkpoint_dir=checkpoint_dir,
            use_base_only=use_base_only,
        )
        result_path = out_dir / result_name

        meta = {
            **pred_block["metadata"],
            "base_model_name": base_model_name,
            "checkpoint_dir": None if use_base_only else checkpoint_dir,
            "use_base_only": use_base_only,
            "output_dir": str(out_dir.resolve()),
            "result_filename": result_name,
            "generation": {
                "batch_size": batch_size,
                "max_new_tokens": max_new_tokens,
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
                "repetition_penalty": repetition_penalty,
            },
        }
        meta["total_samples"] = len(predictions)

        combined = {
            "metadata": meta,
            "metrics": metrics_results,
            "samples": pred_block["samples"],
        }

        with open(result_path, "w", encoding="utf-8") as f:
            json.dump(combined, f, ensure_ascii=False, indent=2)

        print(f"\n✅ ĐÃ LƯU KẾT QUẢ (một file): {result_path}")
        
        return {"metrics": metrics_results, "result_json": str(result_path.resolve())}

    def inference(self, input_text: str,
                  max_new_tokens: int = 32768) -> str:
        """
        Dịch một câu Bahnar→Việt đơn lẻ (cùng format prompt với train).
        """

        prompt = build_ba2vi_prompt(self.engine.tokenizer, input_text, enable_thinking=False)
        return self.engine.generate(
            [prompt],
            max_new_tokens=max_new_tokens,
            temperature=0.3,
            top_p=0.9,
            top_k=10,
            repetition_penalty=1.0,
        )[0]


if __name__ == "__main__":
    """
    Chạy đánh giá theo evaluator_config.json (cùng thư mục với evaluator.py nếu không chỉ định).

        python evaluator.py
        python evaluator.py --config /path/to/my_eval_config.json
    """
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate Bahnar→Vietnamese MT (config JSON)")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help=f"Đường dẫn tới JSON cấu hình (mặc định: {DEFAULT_EVALUATOR_CONFIG_NAME} cạnh evaluator.py)",
    )
    args = parser.parse_args()

    cfg = load_evaluator_run_config(args.config)

    print(f"Eval config : {cfg['eval_config_path']}")
    if cfg.get("train_config_path"):
        print(f"Train config: {cfg['train_config_path']}")
    print(f"csv_paths   : {cfg['csv_paths']}")
    print(f"Output dir  : {cfg['output_dir']}")
    print(f"Base model? : {cfg['use_base_model']}")
    if not cfg["use_base_model"]:
        print(f"Checkpoint  : {cfg['model_dir']}")
    else:
        print(f"Base name   : {cfg['base_model_name']}")
    print(f"Max seq len : {cfg['max_seq_length']}")
    if cfg.get("cache_dir"):
        print(f"HF cache_dir: {cfg['cache_dir']}")

    gen = cfg["generation"]
    evaluator = Evaluator(
        model_dir=cfg["model_dir"],
        max_seq_length=cfg["max_seq_length"],
        load_comet=cfg["load_comet"],
        comet_predict_batch_size=cfg["comet_predict_batch_size"],
        cache_dir=cfg.get("cache_dir"),
    )

    if cfg["use_base_model"]:
        evaluator.engine.load_base_model(base_model_name=cfg["base_model_name"], dtype=cfg["dtype"])
    else:
        evaluator.engine.load_model(dtype=cfg["dtype"])

    evaluator.evaluate_full_pipeline(
        csv_paths=cfg["csv_paths"],
        output_dir=cfg["output_dir"],
        batch_size=gen["batch_size"],
        src_column=cfg["src_column"],
        tgt_column=cfg["tgt_column"],
        max_new_tokens=gen["max_new_tokens"],
        temperature=gen["temperature"],
        top_p=gen["top_p"],
        top_k=gen["top_k"],
        repetition_penalty=gen["repetition_penalty"],
        base_model_name=cfg["base_model_name"] or "model",
        checkpoint_dir=cfg["model_dir"],
        use_base_only=cfg["use_base_model"],
    )
