"""
Test script để so sánh độ tương đồng giữa speech encoder và text encoder
So sánh last_hidden_state của:
- Speech English (từ audio) vs Text English
- Speech English (từ audio) vs Text Vietnamese

Sử dụng SeamlessM4Tv2ForSpeechToText và SeamlessM4Tv2ForTextToText classes
và dataloader từ datasets.py
"""
import torch
import torch.nn.functional as F
import pandas as pd
import numpy as np
import soundfile as sf
import librosa
from pathlib import Path
from torch.utils.data import DataLoader
from transformers import AutoProcessor, SeamlessM4TFeatureExtractor
from speech2text_model_v2 import (
    SeamlessM4Tv2ForSpeechToText, 
    SeamlessM4Tv2ForTextToText,
    _compute_new_attention_mask,
)
from datasets import ViBaSpeechToTextDataset, DataCollatorSpeechToText
from configs import TrainingConfig
from model_utils import load_pretrained_model


def mean_pooling(hidden_states, attention_mask=None, normalize=True):
    """
    Mean pooling của hidden states theo sequence length
    Args:
        hidden_states: (batch_size, seq_len, hidden_size)
        attention_mask: (batch_size, seq_len) - 1 cho valid tokens, 0 cho padding
        normalize: Có normalize pooled vector không
    Returns:
        pooled: (batch_size, hidden_size)
    """
    if attention_mask is not None:
        # Expand attention mask để match hidden_states shape
        attention_mask = attention_mask.unsqueeze(-1).float()  # (batch_size, seq_len, 1)
        # Sum hidden states với attention mask
        sum_hidden = torch.sum(hidden_states * attention_mask, dim=1)  # (batch_size, hidden_size)
        # Sum attention mask để tính mean
        sum_mask = torch.sum(attention_mask, dim=1)  # (batch_size, 1)
        # Avoid division by zero
        sum_mask = torch.clamp(sum_mask, min=1e-9)
        pooled = sum_hidden / sum_mask
    else:
        # Simple mean pooling nếu không có attention mask
        pooled = torch.mean(hidden_states, dim=1)
    
    # Normalize pooled representation
    if normalize:
        pooled = F.normalize(pooled, p=2, dim=-1)
    
    return pooled


def max_pooling(hidden_states, attention_mask=None, normalize=True):
    """
    Max pooling của hidden states
    Args:
        hidden_states: (batch_size, seq_len, hidden_size)
        attention_mask: (batch_size, seq_len) - 1 cho valid tokens, 0 cho padding
        normalize: Có normalize pooled vector không
    Returns:
        pooled: (batch_size, hidden_size)
    """
    if attention_mask is not None:
        # Mask out padding positions
        masked_hidden = hidden_states.masked_fill(
            ~attention_mask.unsqueeze(-1).bool(), float('-inf')
        )
        pooled = torch.max(masked_hidden, dim=1)[0]
    else:
        pooled = torch.max(hidden_states, dim=1)[0]
    
    if normalize:
        pooled = F.normalize(pooled, p=2, dim=-1)
    
    return pooled


def cls_pooling(hidden_states, attention_mask=None, normalize=True):
    """
    CLS token pooling (lấy token đầu tiên)
    Args:
        hidden_states: (batch_size, seq_len, hidden_size)
        attention_mask: (batch_size, seq_len) - không dùng trong CLS pooling
        normalize: Có normalize pooled vector không
    Returns:
        pooled: (batch_size, hidden_size)
    """
    pooled = hidden_states[:, 0, :]  # First token
    
    if normalize:
        pooled = F.normalize(pooled, p=2, dim=-1)
    
    return pooled


def cosine_similarity(a, b):
    """
    Tính cosine similarity giữa 2 vectors
    Args:
        a: (hidden_size,) hoặc (batch_size, hidden_size)
        b: (hidden_size,) hoặc (batch_size, hidden_size)
    Returns:
        similarity: scalar hoặc (batch_size,)
    """
    # Normalize
    a_norm = F.normalize(a, p=2, dim=-1)
    b_norm = F.normalize(b, p=2, dim=-1)
    # Cosine similarity
    similarity = torch.sum(a_norm * b_norm, dim=-1)
    return similarity.item() if similarity.dim() == 0 else similarity


def test_encoder_similarity(
    csv_path,
    model_name="facebook/seamless-m4t-v2-large",
    batch_size=1,
    audio_col="Audio_path",
    vie_col="Tiếng Việt",
    eng_col="Tiếng Anh",
    max_samples=None,
):
    """
    Test độ tương đồng giữa speech encoder và text encoder
    Sử dụng dataloader và forward() của model classes
    """
    # Load model
    print(f"Loading model: {model_name}")
    config = TrainingConfig()
    model_s2t, model_config, _ = load_pretrained_model(config)
    
    # Load text-to-text model để encode text
    print(f"Loading text-to-text model...")
    model_t2t = SeamlessM4Tv2ForTextToText.from_pretrained(
        model_name,
        cache_dir="hf_models/X-Text-seamless-m4t-v2-large/",
    )
    
    # Load processor
    processor = AutoProcessor.from_pretrained(model_name)
    feature_extractor = SeamlessM4TFeatureExtractor(
        feature_size=80,
        sampling_rate=16000,
        num_mel_bins=80,
        padding_value=0.0,
        stride=2,
    )
    
    # Move models to device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_s2t = model_s2t.to(device)
    model_s2t.eval()
    model_t2t = model_t2t.to(device)
    model_t2t.eval()
    
    print(f"Using device: {device}")
    print(f"Models loaded successfully\n")
    
    # Create dataset
    csv_path = Path(csv_path)
    print(f"Loading dataset from: {csv_path}")
    dataset = ViBaSpeechToTextDataset(
        excel_path=str(csv_path),
        audio_col=audio_col,
        vie_col=vie_col,
        eng_col=eng_col,
        target_sr=16000,
        mono=True,
        processor=processor,
        use_cache=False,
        use_augmentation=False,
    )
    
    # Limit samples if requested
    if max_samples is not None and max_samples < len(dataset):
        print(f"Limiting to {max_samples} samples")
        dataset.df = dataset.df.head(max_samples)
    
    print(f"Dataset loaded: {len(dataset)} samples\n")
    
    # Create data collator
    data_collator = DataCollatorSpeechToText(
        feature_extractor=feature_extractor,
        processor=processor,
        padding=True,
        pad_to_multiple_of=8,
        target_language="vie",
        pivot_language="eng",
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
    
    print("=" * 100)
    results = []
    speech_encodings = []  # Lưu tất cả speech encodings để so sánh speech-to-speech
    speech_audio_names = []  # Lưu tên audio tương ứng
    speech_audio_langs = []  # Lưu ngôn ngữ của audio (eng/vie)
    
    # Process each batch
    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            print(f"\nBatch {batch_idx + 1}/{len(dataloader)}")
            
            # Get audio inputs
            audio_features = batch["audio_input_features"].to(device)
            audio_attention_mask = batch.get("audio_attention_mask")
            if audio_attention_mask is not None:
                audio_attention_mask = audio_attention_mask.to(device)
            
            # Get text inputs
            text_eng_input_ids = batch.get("text_input_pivot_ids")  # English text
            text_eng_attention_mask = batch.get("text_pivot_attention_mask")
            text_vie_input_ids = batch.get("labels_input_ids")  # Vietnamese text
            text_vie_attention_mask = batch.get("labels_attention_mask")
            
            # Get raw texts for display
            raw_eng_batch = batch.get("raw_eng", [])
            raw_vie_batch = batch.get("raw_vie", [])
            if not isinstance(raw_eng_batch, list):
                raw_eng_batch = [raw_eng_batch]
            if not isinstance(raw_vie_batch, list):
                raw_vie_batch = [raw_vie_batch]
            
            batch_size_actual = audio_features.shape[0]
            
            # Process each sample in batch
            for i in range(batch_size_actual):
                sample_idx = batch_idx * batch_size + i
                
                # Get audio path from dataset
                if sample_idx < len(dataset):
                    dataset_item = dataset[sample_idx]
                    audio_source = dataset_item.get("source", "unknown")
                else:
                    audio_source = "unknown"
                
                print(f"\n  Sample {sample_idx + 1}:")
                
                # Get single sample
                audio_feat = audio_features[i:i+1]  # Keep batch dimension
                audio_mask = audio_attention_mask[i:i+1] if audio_attention_mask is not None else None
                
                text_eng_ids = text_eng_input_ids[i:i+1].to(device) if text_eng_input_ids is not None else None
                text_eng_mask = text_eng_attention_mask[i:i+1].to(device) if text_eng_attention_mask is not None else None
                text_vie_ids = text_vie_input_ids[i:i+1].to(device) if text_vie_input_ids is not None else None
                text_vie_mask = text_vie_attention_mask[i:i+1].to(device) if text_vie_attention_mask is not None else None
                
                raw_eng = raw_eng_batch[i] if i < len(raw_eng_batch) else ""
                raw_vie = raw_vie_batch[i] if i < len(raw_vie_batch) else ""
                
                # Xác định ngôn ngữ của audio dựa vào tên file
                audio_name = Path(audio_source).name.lower()
                if audio_name.startswith('vitest'):
                    audio_lang = "vie"
                elif audio_name.startswith('audiotest'):
                    audio_lang = "eng"
                else:
                    # Fallback: dựa vào text có sẵn
                    if raw_eng and not raw_vie:
                        audio_lang = "eng"
                    elif raw_vie and not raw_eng:
                        audio_lang = "vie"
                    else:
                        # Mặc định là eng nếu có cả 2 hoặc không có text nào
                        audio_lang = "eng"
                
                print(f"    Audio: {Path(audio_source).name} [{audio_lang.upper()}]")
                print(f"    Text Eng: {raw_eng[:80] if raw_eng else '(empty)'}...")
                print(f"    Text Vie: {raw_vie[:80] if raw_vie else '(empty)'}...")
                
                try:
                    # Encode audio với speech encoder (gọi trực tiếp encoder)
                    print("    Encoding audio...")
                    speech_outputs = model_s2t.speech_encoder(
                        input_features=audio_feat,
                        attention_mask=audio_mask,
                        output_hidden_states=False,
                        return_dict=True,
                    )
                    speech_hidden = speech_outputs.last_hidden_state  # (1, seq_len, hidden_size)
                    
                    # Tính lại attention mask sau adapter (giống như trong forward())
                    if audio_mask is not None:
                        sub_sampled_lengths = model_s2t._compute_sub_sample_lengths_from_attention_mask(audio_mask).to(
                            speech_hidden.device
                        )
                        speech_mask = _compute_new_attention_mask(
                            hidden_states=speech_hidden, seq_lens=sub_sampled_lengths
                        )
                    else:
                        speech_mask = None
                    
                    # Pool speech hidden states
                    speech_pooled = mean_pooling(speech_hidden, speech_mask)  # (1, hidden_size)
                    speech_pooled = speech_pooled.squeeze(0)  # (hidden_size,)
                    
                    # Lưu speech encoding để so sánh speech-to-speech
                    speech_encodings.append(speech_pooled.cpu().clone())
                    speech_audio_names.append(Path(audio_source).name)
                    speech_audio_langs.append(audio_lang)
                    
                    # Tính similarity với text tùy theo ngôn ngữ audio
                    sim_speech_eng = None
                    sim_speech_vie = None
                    
                    # Encode text English nếu có
                    if text_eng_ids is not None and raw_eng:
                        print("    Encoding text English...")
                        text_eng_outputs = model_t2t.text_encoder(
                            input_ids=text_eng_ids,
                            attention_mask=text_eng_mask,
                            output_hidden_states=False,
                            return_dict=True,
                        )
                        text_eng_hidden = text_eng_outputs.last_hidden_state
                        text_eng_mask_actual = text_eng_mask
                        text_eng_pooled = mean_pooling(text_eng_hidden, text_eng_mask_actual).squeeze(0)
                        sim_speech_eng = cosine_similarity(speech_pooled, text_eng_pooled)
                    
                    # Encode text Vietnamese nếu có
                    if text_vie_ids is not None and raw_vie:
                        print("    Encoding text Vietnamese...")
                        text_vie_outputs = model_t2t.text_encoder(
                            input_ids=text_vie_ids,
                            attention_mask=text_vie_mask,
                            output_hidden_states=False,
                            return_dict=True,
                        )
                        text_vie_hidden = text_vie_outputs.last_hidden_state
                        text_vie_mask_actual = text_vie_mask
                        text_vie_pooled = mean_pooling(text_vie_hidden, text_vie_mask_actual).squeeze(0)
                        sim_speech_vie = cosine_similarity(speech_pooled, text_vie_pooled)
                    
                    # Hiển thị kết quả
                    print(f"\n    📊 Results:")
                    if sim_speech_eng is not None:
                        print(f"      Speech [{audio_lang.upper()}] ↔ Text English:  {sim_speech_eng:.4f}")
                    if sim_speech_vie is not None:
                        print(f"      Speech [{audio_lang.upper()}] ↔ Text Vietnamese: {sim_speech_vie:.4f}")
                    if sim_speech_eng is not None and sim_speech_vie is not None:
                        print(f"      Difference: {abs(sim_speech_eng - sim_speech_vie):.4f}")
                    
                    # Lưu kết quả
                    result_dict = {
                        'sample': sample_idx + 1,
                        'audio': Path(audio_source).name,
                        'audio_lang': audio_lang,
                    }
                    if sim_speech_eng is not None:
                        result_dict['speech_eng_sim'] = sim_speech_eng
                    if sim_speech_vie is not None:
                        result_dict['speech_vie_sim'] = sim_speech_vie
                    if sim_speech_eng is not None and sim_speech_vie is not None:
                        result_dict['difference'] = abs(sim_speech_eng - sim_speech_vie)
                    
                    results.append(result_dict)
                    
                except Exception as e:
                    print(f"    ❌ Error processing sample {sample_idx + 1}: {e}")
                    import traceback
                    traceback.print_exc()
                    continue
    
    # ========== SPEECH-TO-SPEECH SIMILARITY ==========
    if len(speech_encodings) > 1:
        print("\n" + "=" * 100)
        print("SPEECH-TO-SPEECH SIMILARITY MATRIX")
        print("=" * 100)
        
        # Convert to tensor
        speech_tensor = torch.stack(speech_encodings).to(device)  # (n_samples, hidden_size)
        
        # Compute pairwise cosine similarity matrix
        n_samples = len(speech_encodings)
        similarity_matrix = torch.zeros((n_samples, n_samples), device=device)
        
        for i in range(n_samples):
            for j in range(n_samples):
                if i <= j:
                    sim = cosine_similarity(speech_tensor[i], speech_tensor[j])
                    similarity_matrix[i, j] = sim
                    similarity_matrix[j, i] = sim  # Symmetric
        
        # Convert to numpy for display
        sim_matrix_np = similarity_matrix.cpu().numpy()
        
        # Create DataFrame for better display
        df_speech_sim = pd.DataFrame(
            sim_matrix_np,
            index=[f"{i+1}. {name}" for i, name in enumerate(speech_audio_names)],
            columns=[f"{i+1}" for i in range(n_samples)]
        )
        
        print("\nPairwise Speech Similarity Matrix:")
        print(df_speech_sim.to_string())
        
        # Statistics
        # Get upper triangle (excluding diagonal)
        upper_triangle = np.triu(sim_matrix_np, k=1)
        non_zero_values = upper_triangle[upper_triangle != 0]
        
        if len(non_zero_values) > 0:
            print(f"\n📊 Speech-to-Speech Similarity Statistics:")
            print(f"  Mean: {non_zero_values.mean():.4f} ± {non_zero_values.std():.4f}")
            print(f"  Min: {non_zero_values.min():.4f}")
            print(f"  Max: {non_zero_values.max():.4f}")
            
            # Find most similar and least similar pairs
            max_idx = np.unravel_index(np.argmax(upper_triangle), upper_triangle.shape)
            min_idx = np.unravel_index(np.argmin(non_zero_values), upper_triangle.shape)
            
            print(f"\n  Most similar pair:")
            print(f"    {speech_audio_names[max_idx[0]]} ↔ {speech_audio_names[max_idx[1]]}: {sim_matrix_np[max_idx]:.4f}")
            print(f"  Least similar pair:")
            print(f"    {speech_audio_names[min_idx[0]]} ↔ {speech_audio_names[min_idx[1]]}: {sim_matrix_np[min_idx]:.4f}")
        
        # Add to results DataFrame if needed (phân loại theo ngôn ngữ)
        speech_sim_results = []
        for i in range(n_samples):
            for j in range(i+1, n_samples):
                lang1 = speech_audio_langs[i]
                lang2 = speech_audio_langs[j]
                pair_type = f"{lang1}-{lang2}" if lang1 <= lang2 else f"{lang2}-{lang1}"
                
                speech_sim_results.append({
                    'audio1': speech_audio_names[i],
                    'audio1_lang': lang1,
                    'audio2': speech_audio_names[j],
                    'audio2_lang': lang2,
                    'pair_type': pair_type,
                    'speech_speech_sim': sim_matrix_np[i, j]
                })
        
        if speech_sim_results:
            df_speech_sim_results = pd.DataFrame(speech_sim_results)
            
            # Thống kê theo loại pair (gộp eng-vie và vie-eng thành eng-vie)
            df_speech_sim_results['pair_type_normalized'] = df_speech_sim_results['pair_type'].apply(
                lambda x: 'eng-vie' if x in ['eng-vie', 'vie-eng'] else x
            )
            
            print(f"\n📊 Speech-to-Speech Similarity by Pair Type:")
            pair_types = ['eng-eng', 'vie-vie', 'eng-vie']
            for pair_type in pair_types:
                df_pair = df_speech_sim_results[df_speech_sim_results['pair_type_normalized'] == pair_type]
                if len(df_pair) > 0:
                    mean_sim = df_pair['speech_speech_sim'].mean()
                    std_sim = df_pair['speech_speech_sim'].std()
                    min_sim = df_pair['speech_speech_sim'].min()
                    max_sim = df_pair['speech_speech_sim'].max()
                    
                    if pair_type == 'eng-eng':
                        print(f"  🔵 ENG-ENG (English ↔ English): {mean_sim:.4f} ± {std_sim:.4f} (range: {min_sim:.4f} - {max_sim:.4f}, {len(df_pair)} pairs)")
                    elif pair_type == 'vie-vie':
                        print(f"  🟢 VIE-VIE (Vietnamese ↔ Vietnamese): {mean_sim:.4f} ± {std_sim:.4f} (range: {min_sim:.4f} - {max_sim:.4f}, {len(df_pair)} pairs)")
                    elif pair_type == 'eng-vie':
                        print(f"  🟡 ENG-VIE (English ↔ Vietnamese): {mean_sim:.4f} ± {std_sim:.4f} (range: {min_sim:.4f} - {max_sim:.4f}, {len(df_pair)} pairs)")
            
            # So sánh cross-lingual vs same-lingual
            same_lang_pairs = df_speech_sim_results[
                df_speech_sim_results['pair_type_normalized'].isin(['eng-eng', 'vie-vie'])
            ]
            cross_lang_pairs = df_speech_sim_results[
                df_speech_sim_results['pair_type_normalized'] == 'eng-vie'
            ]
            
            if len(same_lang_pairs) > 0 and len(cross_lang_pairs) > 0:
                same_lang_mean = same_lang_pairs['speech_speech_sim'].mean()
                cross_lang_mean = cross_lang_pairs['speech_speech_sim'].mean()
                print(f"\n  📈 Comparison:")
                print(f"    Same-language pairs (ENG-ENG + VIE-VIE): {same_lang_mean:.4f}")
                print(f"    Cross-language pairs (ENG-VIE): {cross_lang_mean:.4f}")
                print(f"    Difference: {abs(same_lang_mean - cross_lang_mean):.4f}")
            
            print(f"\nDetailed Speech-to-Speech Similarities:")
            # Sắp xếp theo pair_type để dễ đọc
            df_speech_sim_results_sorted = df_speech_sim_results.sort_values(['pair_type_normalized', 'speech_speech_sim'], ascending=[True, False])
            print(df_speech_sim_results_sorted[['audio1', 'audio1_lang', 'audio2', 'audio2_lang', 'pair_type', 'speech_speech_sim']].to_string(index=False))
            
            # Save to CSV
            speech_sim_output_path = csv_path.parent / "speech_speech_similarity_results.csv"
            df_speech_sim_results.to_csv(speech_sim_output_path, index=False)
            print(f"\nSpeech-to-Speech similarity results saved to: {speech_sim_output_path}")
    
    # Summary
    print("\n" + "=" * 100)
    print("SUMMARY")
    print("=" * 100)
    
    if results:
        df_results = pd.DataFrame(results)
        print(f"\nAverage similarities:")
        
        # Phân loại theo ngôn ngữ audio
        df_eng = df_results[df_results['audio_lang'] == 'eng']
        df_vie = df_results[df_results['audio_lang'] == 'vie']
        
        if len(df_eng) > 0:
            print(f"\n  📢 Audio English ({len(df_eng)} samples):")
            if 'speech_eng_sim' in df_eng.columns:
                eng_eng_mean = df_eng['speech_eng_sim'].mean()
                eng_eng_std = df_eng['speech_eng_sim'].std()
                print(f"    Speech Eng ↔ Text Eng:  {eng_eng_mean:.4f} ± {eng_eng_std:.4f}")
            if 'speech_vie_sim' in df_eng.columns:
                eng_vie_mean = df_eng['speech_vie_sim'].mean()
                eng_vie_std = df_eng['speech_vie_sim'].std()
                print(f"    Speech Eng ↔ Text Vie:  {eng_vie_mean:.4f} ± {eng_vie_std:.4f}")
        
        if len(df_vie) > 0:
            print(f"\n  📢 Audio Vietnamese ({len(df_vie)} samples):")
            if 'speech_vie_sim' in df_vie.columns:
                vie_vie_mean = df_vie['speech_vie_sim'].mean()
                vie_vie_std = df_vie['speech_vie_sim'].std()
                print(f"    Speech Vie ↔ Text Vie:  {vie_vie_mean:.4f} ± {vie_vie_std:.4f}")
            if 'speech_eng_sim' in df_vie.columns:
                vie_eng_mean = df_vie['speech_eng_sim'].mean()
                vie_eng_std = df_vie['speech_eng_sim'].std()
                print(f"    Speech Vie ↔ Text Eng:  {vie_eng_mean:.4f} ± {vie_eng_std:.4f}")
        
        # Overall statistics
        if 'speech_eng_sim' in df_results.columns:
            print(f"\n  Overall Speech ↔ Text English:  {df_results['speech_eng_sim'].mean():.4f} ± {df_results['speech_eng_sim'].std():.4f}")
        if 'speech_vie_sim' in df_results.columns:
            print(f"  Overall Speech ↔ Text Vietnamese: {df_results['speech_vie_sim'].mean():.4f} ± {df_results['speech_vie_sim'].std():.4f}")
        if 'difference' in df_results.columns:
            print(f"  Average difference: {df_results['difference'].mean():.4f} ± {df_results['difference'].std():.4f}")
        
        print(f"\nDetailed results:")
        print(df_results.to_string(index=False))
        
        # Save results
        output_path = csv_path.parent / "encoder_similarity_results.csv"
        df_results.to_csv(output_path, index=False)
        print(f"\nResults saved to: {output_path}")
    else:
        print("No results to display.")


def test_speech_encoder_direct(
    audio_files_eng=None,
    audio_files_vie=None,
    model_name="facebook/seamless-m4t-v2-large",
    pooling_method="mean",  # "mean", "max", "cls"
    show_stats=False,
):
    """
    Test trực tiếp speech encoder cho audio files tiếng Anh và tiếng Việt
    Không sử dụng dataset, load audio trực tiếp
    
    Args:
        audio_files_eng: List các đường dẫn audio tiếng Anh
        audio_files_vie: List các đường dẫn audio tiếng Việt
        model_name: Tên model
    """
    # Default audio files nếu không có
    if audio_files_eng is None:
        audio_files_eng = [
            "Test_S2T_Bahnar/test_eng/audiotest1.wav",
            "Test_S2T_Bahnar/test_eng/audiotest2.wav",
            "Test_S2T_Bahnar/test_eng/audiotest3.wav",
        ]
    if audio_files_vie is None:
        audio_files_vie = [
            "Test_S2T_Bahnar/test_eng/vitest1.mp3",
            "Test_S2T_Bahnar/test_eng/vitest2.mp3",
            "Test_S2T_Bahnar/test_eng/vitest3.mp3",
        ]
    
    # Load model
    print(f"Loading model: {model_name}")
    config = TrainingConfig()
    model_s2t, model_config, _ = load_pretrained_model(config)
    
    # Load processor
    processor = AutoProcessor.from_pretrained(model_name)
    
    # Move model to device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_s2t = model_s2t.to(device)
    model_s2t.eval()
    
    print(f"Using device: {device}")
    print(f"Models loaded successfully\n")
    print("=" * 100)
    
    speech_encodings = []
    speech_audio_names = []
    speech_audio_langs = []
    
    # Process English audio files
    print("\n📢 Processing English audio files...")
    for audio_path in audio_files_eng:
        audio_path = Path(audio_path)
        if not audio_path.exists():
            print(f"  ⚠️  Audio file not found: {audio_path}")
            continue
        
        print(f"  Processing: {audio_path.name}")
        try:
            # Load audio
            audio, sampling_rate = sf.read(str(audio_path), dtype='float32')
            
            # Convert to mono if stereo
            if len(audio.shape) > 1 and audio.shape[1] > 1:
                audio = np.mean(audio, axis=1)
            
            # Resample to 16kHz if needed
            target_sr = 16000
            if sampling_rate != target_sr:
                audio = librosa.resample(audio, orig_sr=sampling_rate, target_sr=target_sr)
            
            # Process audio
            inputs = processor(audios=audio, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            # Encode với speech encoder
            with torch.no_grad():
                speech_outputs = model_s2t.speech_encoder(
                    input_features=inputs['input_features'],
                    attention_mask=inputs.get('attention_mask'),
                    output_hidden_states=False,
                    return_dict=True,
                )
            
            speech_hidden = speech_outputs.last_hidden_state  # (1, seq_len, hidden_size)
            
            # Tính lại attention mask sau adapter
            audio_mask = inputs.get('attention_mask')
            if audio_mask is not None:
                sub_sampled_lengths = model_s2t._compute_sub_sample_lengths_from_attention_mask(audio_mask).to(
                    speech_hidden.device
                )
                speech_mask = _compute_new_attention_mask(
                    hidden_states=speech_hidden, seq_lens=sub_sampled_lengths
                )
            else:
                speech_mask = None
            
            # Pool speech hidden states
            if pooling_method == "mean":
                speech_pooled = mean_pooling(speech_hidden, speech_mask, normalize=True).squeeze(0)
            elif pooling_method == "max":
                speech_pooled = max_pooling(speech_hidden, speech_mask, normalize=True).squeeze(0)
            elif pooling_method == "cls":
                speech_pooled = cls_pooling(speech_hidden, speech_mask, normalize=True).squeeze(0)
            else:
                speech_pooled = mean_pooling(speech_hidden, speech_mask, normalize=True).squeeze(0)
            
            # Show statistics if requested
            if show_stats:
                print(f"      Hidden states: mean={speech_hidden.mean():.4f}, std={speech_hidden.std():.4f}, shape={speech_hidden.shape}")
                print(f"      Pooled: mean={speech_pooled.mean():.4f}, std={speech_pooled.std():.4f}, norm={torch.norm(speech_pooled):.4f}")
            
            speech_encodings.append(speech_pooled.cpu().clone())
            speech_audio_names.append(audio_path.name)
            speech_audio_langs.append("eng")
            
            print(f"    ✓ Encoded successfully (pooling: {pooling_method})")
            
        except Exception as e:
            print(f"    ❌ Error: {e}")
            import traceback
            traceback.print_exc()
    
    # Process Vietnamese audio files
    print("\n📢 Processing Vietnamese audio files...")
    for audio_path in audio_files_vie:
        audio_path = Path(audio_path)
        if not audio_path.exists():
            print(f"  ⚠️  Audio file not found: {audio_path}")
            continue
        
        print(f"  Processing: {audio_path.name}")
        try:
            # Load audio
            audio, sampling_rate = sf.read(str(audio_path), dtype='float32')
            
            # Convert to mono if stereo
            if len(audio.shape) > 1 and audio.shape[1] > 1:
                audio = np.mean(audio, axis=1)
            
            # Resample to 16kHz if needed
            target_sr = 16000
            if sampling_rate != target_sr:
                audio = librosa.resample(audio, orig_sr=sampling_rate, target_sr=target_sr)
            
            # Process audio
            inputs = processor(audios=audio, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            # Encode với speech encoder
            with torch.no_grad():
                speech_outputs = model_s2t.speech_encoder(
                    input_features=inputs['input_features'],
                    attention_mask=inputs.get('attention_mask'),
                    output_hidden_states=False,
                    return_dict=True,
                )
            
            speech_hidden = speech_outputs.last_hidden_state
            
            # Tính lại attention mask sau adapter
            audio_mask = inputs.get('attention_mask')
            if audio_mask is not None:
                sub_sampled_lengths = model_s2t._compute_sub_sample_lengths_from_attention_mask(audio_mask).to(
                    speech_hidden.device
                )
                speech_mask = _compute_new_attention_mask(
                    hidden_states=speech_hidden, seq_lens=sub_sampled_lengths
                )
            else:
                speech_mask = None
            
            # Pool speech hidden states
            if pooling_method == "mean":
                speech_pooled = mean_pooling(speech_hidden, speech_mask, normalize=True).squeeze(0)
            elif pooling_method == "max":
                speech_pooled = max_pooling(speech_hidden, speech_mask, normalize=True).squeeze(0)
            elif pooling_method == "cls":
                speech_pooled = cls_pooling(speech_hidden, speech_mask, normalize=True).squeeze(0)
            else:
                speech_pooled = mean_pooling(speech_hidden, speech_mask, normalize=True).squeeze(0)
            
            # Show statistics if requested
            if show_stats:
                print(f"      Hidden states: mean={speech_hidden.mean():.4f}, std={speech_hidden.std():.4f}, shape={speech_hidden.shape}")
                print(f"      Pooled: mean={speech_pooled.mean():.4f}, std={speech_pooled.std():.4f}, norm={torch.norm(speech_pooled):.4f}")
            
            speech_encodings.append(speech_pooled.cpu().clone())
            speech_audio_names.append(audio_path.name)
            speech_audio_langs.append("vie")
            
            print(f"    ✓ Encoded successfully (pooling: {pooling_method})")
            
        except Exception as e:
            print(f"    ❌ Error: {e}")
            import traceback
            traceback.print_exc()
    
    # ========== SPEECH-TO-SPEECH SIMILARITY ==========
    if len(speech_encodings) > 1:
        print("\n" + "=" * 100)
        print("SPEECH-TO-SPEECH SIMILARITY MATRIX")
        print("=" * 100)
        
        # Convert to tensor
        speech_tensor = torch.stack(speech_encodings).to(device)  # (n_samples, hidden_size)
        
        # Compute pairwise cosine similarity matrix
        n_samples = len(speech_encodings)
        similarity_matrix = torch.zeros((n_samples, n_samples), device=device)
        
        for i in range(n_samples):
            for j in range(n_samples):
                if i <= j:
                    sim = cosine_similarity(speech_tensor[i], speech_tensor[j])
                    similarity_matrix[i, j] = sim
                    similarity_matrix[j, i] = sim  # Symmetric
        
        # Convert to numpy for display
        sim_matrix_np = similarity_matrix.cpu().numpy()
        
        # Create DataFrame for better display
        df_speech_sim = pd.DataFrame(
            sim_matrix_np,
            index=[f"{i+1}. {name} [{lang}]" for i, (name, lang) in enumerate(zip(speech_audio_names, speech_audio_langs))],
            columns=[f"{i+1}" for i in range(n_samples)]
        )
        
        print("\nPairwise Speech Similarity Matrix:")
        print(df_speech_sim.to_string())
        
        # Statistics
        upper_triangle = np.triu(sim_matrix_np, k=1)
        non_zero_values = upper_triangle[upper_triangle != 0]
        
        if len(non_zero_values) > 0:
            print(f"\n📊 Speech-to-Speech Similarity Statistics:")
            print(f"  Mean: {non_zero_values.mean():.4f} ± {non_zero_values.std():.4f}")
            print(f"  Min: {non_zero_values.min():.4f}")
            print(f"  Max: {non_zero_values.max():.4f}")
            
            # Random baseline để so sánh
            if len(speech_encodings) > 0:
                random_vec = torch.randn_like(speech_encodings[0])
                random_vec = F.normalize(random_vec, p=2, dim=-1)
                random_sims = []
                for enc in speech_encodings[1:]:
                    enc_norm = F.normalize(enc, p=2, dim=-1)
                    sim = torch.sum(random_vec * enc_norm).item()
                    random_sims.append(sim)
                if random_sims:
                    print(f"  Random baseline: {np.mean(random_sims):.4f} ± {np.std(random_sims):.4f}")
        
        # Phân loại theo pair type
        speech_sim_results = []
        for i in range(n_samples):
            for j in range(i+1, n_samples):
                lang1 = speech_audio_langs[i]
                lang2 = speech_audio_langs[j]
                pair_type = f"{lang1}-{lang2}" if lang1 <= lang2 else f"{lang2}-{lang1}"
                
                speech_sim_results.append({
                    'audio1': speech_audio_names[i],
                    'audio1_lang': lang1,
                    'audio2': speech_audio_names[j],
                    'audio2_lang': lang2,
                    'pair_type': pair_type,
                    'speech_speech_sim': sim_matrix_np[i, j]
                })
        
        if speech_sim_results:
            df_speech_sim_results = pd.DataFrame(speech_sim_results)
            df_speech_sim_results['pair_type_normalized'] = df_speech_sim_results['pair_type'].apply(
                lambda x: 'eng-vie' if x in ['eng-vie', 'vie-eng'] else x
            )
            
            print(f"\n📊 Speech-to-Speech Similarity by Pair Type:")
            pair_types = ['eng-eng', 'vie-vie', 'eng-vie']
            for pair_type in pair_types:
                df_pair = df_speech_sim_results[df_speech_sim_results['pair_type_normalized'] == pair_type]
                if len(df_pair) > 0:
                    mean_sim = df_pair['speech_speech_sim'].mean()
                    std_sim = df_pair['speech_speech_sim'].std()
                    min_sim = df_pair['speech_speech_sim'].min()
                    max_sim = df_pair['speech_speech_sim'].max()
                    
                    if pair_type == 'eng-eng':
                        print(f"  🔵 ENG-ENG (English ↔ English): {mean_sim:.4f} ± {std_sim:.4f} (range: {min_sim:.4f} - {max_sim:.4f}, {len(df_pair)} pairs)")
                    elif pair_type == 'vie-vie':
                        print(f"  🟢 VIE-VIE (Vietnamese ↔ Vietnamese): {mean_sim:.4f} ± {std_sim:.4f} (range: {min_sim:.4f} - {max_sim:.4f}, {len(df_pair)} pairs)")
                    elif pair_type == 'eng-vie':
                        print(f"  🟡 ENG-VIE (English ↔ Vietnamese): {mean_sim:.4f} ± {std_sim:.4f} (range: {min_sim:.4f} - {max_sim:.4f}, {len(df_pair)} pairs)")
            
            # So sánh cross-lingual vs same-lingual
            same_lang_pairs = df_speech_sim_results[
                df_speech_sim_results['pair_type_normalized'].isin(['eng-eng', 'vie-vie'])
            ]
            cross_lang_pairs = df_speech_sim_results[
                df_speech_sim_results['pair_type_normalized'] == 'eng-vie'
            ]
            
            if len(same_lang_pairs) > 0 and len(cross_lang_pairs) > 0:
                same_lang_mean = same_lang_pairs['speech_speech_sim'].mean()
                cross_lang_mean = cross_lang_pairs['speech_speech_sim'].mean()
                print(f"\n  📈 Comparison:")
                print(f"    Same-language pairs (ENG-ENG + VIE-VIE): {same_lang_mean:.4f}")
                print(f"    Cross-language pairs (ENG-VIE): {cross_lang_mean:.4f}")
                print(f"    Difference: {abs(same_lang_mean - cross_lang_mean):.4f}")
            
            print(f"\nDetailed Speech-to-Speech Similarities:")
            df_speech_sim_results_sorted = df_speech_sim_results.sort_values(['pair_type_normalized', 'speech_speech_sim'], ascending=[True, False])
            print(df_speech_sim_results_sorted[['audio1', 'audio1_lang', 'audio2', 'audio2_lang', 'pair_type', 'speech_speech_sim']].to_string(index=False))
            
            # Save to CSV
            output_path = Path("Test_S2T_Bahnar/test_eng") / "speech_encoder_direct_results.csv"
            df_speech_sim_results_sorted.to_csv(output_path, index=False)
            print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--direct":
        # Test trực tiếp speech encoder
        pooling_method = "mean"  # "mean", "max", "cls"
        show_stats = False
        
        # Parse arguments
        if "--pooling" in sys.argv:
            idx = sys.argv.index("--pooling")
            if idx + 1 < len(sys.argv):
                pooling_method = sys.argv[idx + 1]
        
        if "--stats" in sys.argv:
            show_stats = True
        
        print(f"Using pooling method: {pooling_method}")
        if show_stats:
            print("Statistics mode: ON")
        
        test_speech_encoder_direct(pooling_method=pooling_method, show_stats=show_stats)
    else:
        # Test với dataset (code cũ)
        csv_path = "Test_S2T_Bahnar/test_eng/audiotest.csv"
        if len(sys.argv) > 1:
            csv_path = sys.argv[1]
        
        test_encoder_similarity(csv_path)
