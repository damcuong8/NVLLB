#!/usr/bin/env python3
"""
Evaluate Speech-to-Text: Bahnar audio -> English text.

Same as run_evaluation.py but defaults to eval_config_eng.yaml and target_lang=eng.
References are compared against the "Tiếng Anh" column; audio stays on Audio_path (Bahnar).

Usage:
    python run_evaluation_eng.py
    python run_evaluation_eng.py --config eval_config_eng.yaml --checkpoint path/to/ckpt
    python run_evaluation_eng.py --max_samples 100
"""

from pathlib import Path

import run_evaluation as _re

_re.DEFAULT_CONFIG_PATH = Path(__file__).with_name("eval_config_eng.yaml")


def _parse_args():
    args = _re._parse_args()
    args.target_lang = "eng"
    return args


def main():
    args = _parse_args()
    _re._setup_logging(args.log_level)

    args.test_csv = _re._normalize_test_csv_input(args.test_csv)
    _re._validate_test_csv(args.test_csv)

    checkpoints = _re._normalize_list_input(args.checkpoint)
    if not checkpoints:
        import logging
        logging.getLogger(__name__).warning("No checkpoints provided. Evaluating base pretrained model.")
        checkpoints = [None]

    config = _re._build_config()
    import logging
    logging.getLogger(__name__).info("Initializing base model (Bahnar audio -> English)...")
    model, _, _ = _re.load_pretrained_model(config)
    evaluator = _re._create_evaluator(model, config)

    for i, checkpoint_path in enumerate(checkpoints):
        import logging
        logger = logging.getLogger(__name__)
        logger.info("\n" + "#" * 80)
        logger.info("PROCESSING CHECKPOINT %s/%s: %s", i + 1, len(checkpoints), checkpoint_path or "Base Model")
        logger.info("#" * 80)

        if checkpoint_path:
            success = _re._load_weights_into_model(model, checkpoint_path)
            if not success:
                logger.error("Skipping checkpoint: %s", checkpoint_path)
                continue

        args.checkpoint = checkpoint_path
        bleu_scores = _re._run_evaluation(evaluator, args)
        _re._log_metrics(bleu_scores, args.max_samples)
        _re._save_results(bleu_scores, args)
        logger.info("Finished evaluation for: %s", checkpoint_path or "Base Model")


if __name__ == "__main__":
    main()
