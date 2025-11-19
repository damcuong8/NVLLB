"""
Inference script using transformers library with dataloader from datasets.py
Similar to test_transformers_inference.py but uses ViBaSpeechToTextDataset and DataCollatorSpeechToText
"""
import torch
from torch.utils.data import DataLoader
from speech2text_model_v2 import SeamlessM4Tv2ForSpeechToText
from transformers import AutoProcessor, SeamlessM4TFeatureExtractor
from datasets import ViBaSpeechToTextDataset, DataCollatorSpeechToText
from model_utils import load_pretrained_model
from configs import TrainingConfig
import os


def inference_with_dataloader(
    csv_path: str,
    model_name: str = "facebook/seamless-m4t-v2-large",
    target_lang: str = "vie",
    batch_size: int = 1,
    audio_col: str = "Audio_path",
    vie_col: str = "Tiếng Việt",
    eng_col: str = "Tiếng Anh",
    max_samples: int = None,
):
    """
    Perform speech-to-text inference using dataloader from datasets.py
    
    Args:
        csv_path: Path to CSV file containing audio paths and text
        model_name: HuggingFace model name
        target_lang: Target language code (e.g., "vie" for Vietnamese)
        batch_size: Batch size for inference
        audio_col: Column name for audio files in CSV
        vie_col: Column name for Vietnamese text
        eng_col: Column name for English text
        max_samples: Maximum number of samples to process (None for all)
    """
    # Load model and processor
    print(f"Loading model: {model_name}")
    checkpoint_path = "output/checkpoints/checkpoint-1834"
    
    print(f"Loading model from checkpoint: {checkpoint_path}")
    
    config = TrainingConfig()
    # First, load base model from pretrained weights
    print("  Step 1: Loading base model from pretrained weights...")
    model, model_config, teacher_model = load_pretrained_model(config)
    
    # Then, load checkpoint state dict
    print("  Step 2: Loading checkpoint state dict...")
    # Determine checkpoint file path
    if os.path.isdir(checkpoint_path):
        checkpoint_file = os.path.join(checkpoint_path, "pytorch_model.bin")
    else:
        checkpoint_file = checkpoint_path
    
    if not os.path.exists(checkpoint_file):
        print(f"Checkpoint file not found: {checkpoint_file}")
    
    else:
        # Load checkpoint
        checkpoint = torch.load(checkpoint_file, map_location="cpu")
        
        # Extract model state dict (checkpoint may be wrapped in "model" key)
        if "model" in checkpoint:
            state_dict = checkpoint["model"]
            print(f"  ✓ Found checkpoint with 'model' key wrapper ({len(state_dict)} parameters)")
        else:
            # Assume checkpoint is direct state dict (HuggingFace format)
            state_dict = checkpoint
            print(f"  ✓ Found checkpoint in HuggingFace format ({len(state_dict)} parameters)")
        
        # Load state dict into model
        missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=True)
        
        if missing_keys:
            print(f"  ⚠️  {len(missing_keys)} keys were not initialized from checkpoint (will use default initialization)")
            # Show first few missing keys as examples
            for key in list(missing_keys)[:5]:
                print(f"      - {key}")
            if len(missing_keys) > 5:
                print(f"      ... and {len(missing_keys) - 5} more")
        
        if unexpected_keys:
            print(f"  ⚠️  {len(unexpected_keys)} unexpected keys in checkpoint (will be ignored)")
            # Show first few unexpected keys as examples
            for key in list(unexpected_keys)[:5]:
                print(f"      - {key}")
            if len(unexpected_keys) > 5:
                print(f"      ... and {len(unexpected_keys) - 5} more")
        
        if not missing_keys and not unexpected_keys:
            print(f"  ✓ All checkpoint weights loaded successfully")
        
        # Show checkpoint metadata if available
        if isinstance(checkpoint, dict) and "step" in checkpoint:
            print(f"  Checkpoint info: step={checkpoint.get('step', '?')}, "
                f"epoch={checkpoint.get('epoch', '?')}, stage={checkpoint.get('stage', '?')}")
    processor = AutoProcessor.from_pretrained(model_name)
    
    # Create feature extractor
    feature_extractor = SeamlessM4TFeatureExtractor(
        feature_size=80,
        sampling_rate=16000,
        num_mel_bins=80,
        padding_value=0.0,
        stride=2,
    )
    
    # Move model to device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()
    
    if teacher_model is not None:
        teacher_model = teacher_model.to(device)
        teacher_model.eval()
        print("Teacher model loaded and set to eval mode")
    else:
        print("Teacher model not available (use_kd is False)")
    
    print(f"Using device: {device}")
    
    # Create dataset
    print(f"Loading dataset from: {csv_path}")
    dataset = ViBaSpeechToTextDataset(
        excel_path=csv_path,
        audio_col=audio_col,
        vie_col=vie_col,
        eng_col=eng_col,
        target_sr=16000,
        mono=True,
        processor=processor,
        use_cache=False,
    )
    
    # Limit samples if requested
    if max_samples is not None and max_samples < len(dataset):
        print(f"Limiting to {max_samples} samples")
        dataset.df = dataset.df.head(max_samples)
    
    print(f"Dataset loaded: {len(dataset)} samples")
    
    # Create data collator
    data_collator = DataCollatorSpeechToText(
        feature_extractor=feature_extractor,
        processor=processor,
        padding=True,
        pad_to_multiple_of=8,
        target_language="vie",
        pivot_language="eng"
    )
    
    # Create dataloader
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=data_collator,
        num_workers=0,
        pin_memory=True,
    )
    
    # Run inference
    print(f"Running inference on {len(dataset)} samples...")
    predictions = []
    prediction_tokens = []
    references_vie = []
    references_eng = []
    reference_tokens_vie = []
    reference_tokens_eng = []
    teacher_predictions = []
    teacher_prediction_tokens = []
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            print(f"\nProcessing batch {batch_idx + 1}/{len(dataloader)}")
            
            # Move batch to device
            audio_features = batch["audio_input_features"].to(device)
            audio_attention_mask = batch.get("audio_attention_mask")
            if audio_attention_mask is not None:
                audio_attention_mask = audio_attention_mask.to(device)
            
            # Get reference texts (Vietnamese and English)
            raw_vie_batch = batch.get("raw_vie", [])
            if not isinstance(raw_vie_batch, list):
                raw_vie_batch = [raw_vie_batch]
            
            raw_eng_batch = batch.get("raw_eng", [])
            if not isinstance(raw_eng_batch, list):
                raw_eng_batch = [raw_eng_batch]
            
            # Get labels input IDs (for reference tokens comparison)
            labels_input_ids_batch = batch.get("labels_input_ids")
            labels_attention_mask_batch = batch.get("labels_attention_mask")
            pivot_input_ids_batch = batch.get("text_input_pivot_ids")
            pivot_attention_mask_batch = batch.get("text_pivot_attention_mask")
            
            batch_size_actual = audio_features.shape[0]
            
            # Process each sample in batch
            for i in range(batch_size_actual):
                # Get reference texts
                ref_text = raw_vie_batch[i] if i < len(raw_vie_batch) else ""
                eng_text = raw_eng_batch[i] if i < len(raw_eng_batch) else ""
                references_vie.append(ref_text)
                references_eng.append(eng_text)
                
                # Get reference token IDs
                ref_token_ids_vie = []
                if labels_input_ids_batch is not None and i < labels_input_ids_batch.size(0):
                    ref_ids_full = labels_input_ids_batch[i].tolist()
                    if labels_attention_mask_batch is not None:
                        mask_vals = labels_attention_mask_batch[i].tolist()
                        ref_token_ids_vie = [tok for tok, mask in zip(ref_ids_full, mask_vals) if mask == 1]
                    else:
                        ref_token_ids_vie = [tok for tok in ref_ids_full if tok != 0]
                reference_tokens_vie.append(ref_token_ids_vie)

                ref_token_ids_eng = []
                if pivot_input_ids_batch is not None and i < pivot_input_ids_batch.size(0):
                    ref_ids_full_eng = pivot_input_ids_batch[i].tolist()
                    if pivot_attention_mask_batch is not None:
                        mask_vals_eng = pivot_attention_mask_batch[i].tolist()
                        ref_token_ids_eng = [tok for tok, mask in zip(ref_ids_full_eng, mask_vals_eng) if mask == 1]
                    else:
                        ref_token_ids_eng = [tok for tok in ref_ids_full_eng if tok != 0]
                reference_tokens_eng.append(ref_token_ids_eng)
                
                # Extract single sample from batch
                audio_feat_single = audio_features[i:i+1]
                audio_mask_single = audio_attention_mask[i:i+1] if audio_attention_mask is not None else None
                
                # Generate using model.generate()
                print(f"  Sample {i+1}: Generating...")
                generated_ids = model.generate(
                    input_features=audio_feat_single,
                    attention_mask=audio_mask_single,
                    tgt_lang=target_lang,  # Target language: Vietnamese (required for SeamlessM4Tv2)
                    max_length=512,  # Maximum generation length
                    num_beams=5,  # Beam size for beam search
                )
                
                print(f"    Generated IDs shape: {tuple(generated_ids.shape)}")
                
                # Decode generated token IDs
                # generated_ids shape: (batch_size, seq_len) - take first (and only) batch item
                if generated_ids.dim() == 2:
                    pred_token_ids = generated_ids[0].tolist()
                else:
                    pred_token_ids = generated_ids.tolist()
                
                prediction_tokens.append(pred_token_ids)
                
                # Decode output
                text = processor.decode(pred_token_ids, skip_special_tokens=True)
                predictions.append(text)
                
                print(f"    Reference text (VI): {ref_text}")
                print(f"    Reference text (EN): {eng_text}")
                print(f"    Reference tokens (VI): {ref_token_ids_vie}")
                print(f"    Reference tokens (EN): {ref_token_ids_eng}")
                print(f"    Prediction text: {text}")
                print(f"    Prediction tokens: {pred_token_ids}")
                
                teacher_pred_tokens_sample = []
                teacher_pred_text = None
                if (
                    teacher_model is not None
                    and pivot_input_ids_batch is not None
                    and i < pivot_input_ids_batch.size(0)
                ):
                    teacher_input_ids = pivot_input_ids_batch[i:i+1].to(device)
                    teacher_attention_mask = None
                    if pivot_attention_mask_batch is not None and i < pivot_attention_mask_batch.size(0):
                        teacher_attention_mask = pivot_attention_mask_batch[i:i+1].to(device)
                    
                    print(f"  Teacher Sample {i+1}: Generating...")
                    teacher_generated_ids = teacher_model.generate(
                        input_ids=teacher_input_ids,
                        attention_mask=teacher_attention_mask,
                        tgt_lang=target_lang,  # Target language: Vietnamese
                        max_length=512,  # Maximum generation length
                        num_beams=5,  # Beam size for beam search
                    )
                    
                    print(f"    Teacher generated IDs shape: {tuple(teacher_generated_ids.shape)}")
                    
                    # Decode generated token IDs
                    if teacher_generated_ids.dim() == 2:
                        teacher_pred_tokens_sample = teacher_generated_ids[0].tolist()
                    else:
                        teacher_pred_tokens_sample = teacher_generated_ids.tolist()
                    
                    teacher_pred_text = processor.decode(teacher_pred_tokens_sample, skip_special_tokens=True)
                    
                    print(f"    Teacher prediction text: {teacher_pred_text}")
                    print(f"    Teacher prediction tokens: {teacher_pred_tokens_sample}")
                else:
                    print("    Teacher model not run for this sample (missing model or English inputs)")
                
                teacher_predictions.append(teacher_pred_text)
                teacher_prediction_tokens.append(teacher_pred_tokens_sample)
    
    # Print summary
    print("\n" + "=" * 70)
    print("INFERENCE SUMMARY")
    print("=" * 70)
    print(f"Total samples processed: {len(predictions)}")
    print("\nResults:")
    for i, (
        ref_vi,
        ref_en,
        pred,
        ref_tokens_vie,
        ref_tokens_eng,
        pred_tokens,
        teacher_pred,
        teacher_pred_tokens_sample,
    ) in enumerate(
        zip(
            references_vie,
            references_eng,
            predictions,
            reference_tokens_vie,
            reference_tokens_eng,
            prediction_tokens,
            teacher_predictions,
            teacher_prediction_tokens,
        ), 1
    ):
        print(f"\nSample {i}:")
        print(f"  Reference (VI): {ref_vi}")
        print(f"  Reference (EN): {ref_en}")
        print(f"  Reference tokens (VI): {ref_tokens_vie}")
        print(f"  Reference tokens (EN): {ref_tokens_eng}")
        print(f"  Prediction text: {pred}")
        print(f"  Prediction tokens: {pred_tokens}")
        if teacher_pred is not None:
            print(f"  Teacher prediction text: {teacher_pred}")
            print(f"  Teacher prediction tokens: {teacher_pred_tokens_sample}")
        else:
            print("  Teacher prediction: None")
    print("=" * 70)
    
    return (
        predictions,
        references_vie,
        references_eng,
        prediction_tokens,
        reference_tokens_vie,
        reference_tokens_eng,
        teacher_predictions,
        teacher_prediction_tokens,
    )


if __name__ == "__main__":
    import sys
    
    # Default values
    csv_path = "Test_S2T_Bahnar/oneway_test.csv"
    target_lang = "vie"
    batch_size = 2
    max_samples = 2
    
    
    (
        predictions,
        references_vi,
        references_en,
        prediction_tokens,
        reference_tokens_vie,
        reference_tokens_eng,
        teacher_predictions,
        teacher_prediction_tokens,
    ) = inference_with_dataloader(
        csv_path=csv_path,
        target_lang=target_lang,
        batch_size=batch_size,
        max_samples=max_samples,
    )
