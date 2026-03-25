"""
Script để test và xuất file audio sau khi áp dụng augmentation từ dataset
"""

import os
import argparse
import logging
import soundfile as sf
import torch
import numpy as np
from transformers import AutoProcessor, SeamlessM4TFeatureExtractor

from datasets import ViBaSpeechToTextDataset, DataCollatorSpeechToText
from configs import TrainingConfig

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s"
)
logger = logging.getLogger(__name__)


def load_audio_original(audio_path: str, target_sr: int = 16000, mono: bool = True):
    """
    Load audio gốc (không có augmentation) để so sánh
    """
    import librosa
    
    waveform, sr = librosa.load(audio_path, sr=target_sr, mono=mono)
    
    if not mono and waveform.ndim == 1:
        waveform = waveform.reshape(1, -1)
    
    return waveform, sr


def save_spectrogram_image(features, output_path, title="Spectrogram"):
    """
    Lưu mel-spectrogram features dạng hình ảnh để visualize
    """
    try:
        import matplotlib
        matplotlib.use('Agg')  # Non-interactive backend
        import matplotlib.pyplot as plt
        
        # features có thể là (batch, seq_len, feat) hoặc (seq_len, feat)
        if features.ndim == 3:
            features = features[0]  # Lấy sample đầu tiên
        elif features.ndim == 2:
            pass  # Đã đúng format
        else:
            logger.warning(f"Unexpected features shape: {features.shape}")
            return
        
        # Transpose để có (feat, time) cho visualization
        if features.shape[0] < features.shape[1]:
            features = features.T
        
        plt.figure(figsize=(12, 6))
        plt.imshow(features, aspect='auto', origin='lower', cmap='viridis')
        plt.colorbar(label='Magnitude')
        plt.title(title)
        plt.xlabel('Time frames')
        plt.ylabel('Mel frequency bins')
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        logger.info(f"✓ Saved spectrogram image: {output_path}")
    except ImportError:
        logger.warning("matplotlib not available, skipping spectrogram visualization")
    except Exception as e:
        logger.warning(f"Failed to save spectrogram image: {e}")


def test_augmentation(
    excel_path: str,
    audio_col: str = "Audio_path",
    vie_col: str = "Tiếng Việt",
    eng_col: str = "Tiếng Anh",
    output_dir: str = "test_augmentation_output",
    sample_idx: int = 0,
    num_samples: int = 3,
    use_augmentation: bool = True,
    noise_dir: str = "data_aug/musan",
    rir_dir: str = "data_aug/rir_noises",
    aug_noise_prob: float = 0.6,
    aug_rir_prob: float = 0.5,
    aug_pitch_prob: float = 0.5,
    target_sr: int = 16000,
    use_spec_augment: bool = True,
):
    """
    Test augmentation và xuất file audio để so sánh
    
    Args:
        excel_path: Đường dẫn đến file CSV/Excel chứa data
        audio_col: Tên cột chứa đường dẫn audio
        vie_col: Tên cột chứa text tiếng Việt
        eng_col: Tên cột chứa text tiếng Anh
        output_dir: Thư mục để lưu file audio output
        sample_idx: Index của sample đầu tiên để test
        num_samples: Số lượng samples để test
        use_augmentation: Bật/tắt augmentation
        noise_dir: Thư mục chứa noise files
        rir_dir: Thư mục chứa RIR files
        aug_noise_prob: Xác suất áp dụng noise
        aug_rir_prob: Xác suất áp dụng RIR
        aug_pitch_prob: Xác suất áp dụng pitch shift
        target_sr: Sample rate mục tiêu
    """
    
    # Tạo output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Load processor và feature extractor
    logger.info("Loading processor and feature extractor...")
    processor = AutoProcessor.from_pretrained("facebook/seamless-m4t-v2-large")
    
    feature_extractor = SeamlessM4TFeatureExtractor(
        feature_size=80,
        sampling_rate=16000,
        num_mel_bins=80,
        padding_value=0.0,
        stride=2,
    )
    
    # Tạo dataset với augmentation
    logger.info("Creating dataset with augmentation...")
    dataset = ViBaSpeechToTextDataset(
        excel_path=excel_path,
        audio_col=audio_col,
        vie_col=vie_col,
        eng_col=eng_col,
        target_sr=target_sr,
        mono=True,
        use_cache=False,
        processor=processor,
        max_audio_length=None,  # Không giới hạn độ dài cho test
        max_text_length=None,
        use_augmentation=use_augmentation,
        noise_dir=noise_dir,
        rir_dir=rir_dir,
        aug_noise_prob=aug_noise_prob,
        aug_rir_prob=aug_rir_prob,
        aug_pitch_prob=aug_pitch_prob,
    )
    
    # Tạo data collator với SpecAugment
    logger.info("Creating data collator...")
    data_collator = DataCollatorSpeechToText(
        feature_extractor=feature_extractor,
        processor=processor,
        padding=True,
        pad_to_multiple_of=8,
        target_language="vie",
        pivot_language="eng",
        use_spec_augment=use_spec_augment,
    )
    
    # Kiểm tra augmentation pipeline
    logger.info("="*80)
    logger.info("🔍 Augmentation Status")
    logger.info("="*80)
    
    # Dataset augmentation (waveform level)
    if dataset.augment_pipeline is not None:
        logger.info("✓ Dataset augmentation (Audiomentations) is ENABLED")
        logger.info(f"  use_augmentation: {dataset.use_augmentation}")
        logger.info(f"  Noise probability: {aug_noise_prob}")
        logger.info(f"  RIR probability: {aug_rir_prob}")
        logger.info(f"  Pitch shift probability: {aug_pitch_prob}")
    else:
        if dataset.use_augmentation:
            logger.warning("✗ Dataset augmentation (Audiomentations) is DISABLED")
            logger.warning("  Reason: Audiomentations not available or no valid transforms configured")
        else:
            logger.info("  Dataset augmentation is disabled (use_augmentation=False)")
    
    # Collator augmentation (feature level - SpecAugment)
    if data_collator.use_spec_augment and data_collator.spec_augment is not None:
        logger.info("✓ Collator augmentation (SpecAugment) is ENABLED")
        logger.info(f"  use_spec_augment: {data_collator.use_spec_augment}")
    else:
        logger.info("  Collator augmentation (SpecAugment) is disabled")
    
    logger.info("="*80)
    
    # Test với một số samples
    logger.info(f"\nTesting with {num_samples} samples (starting from index {sample_idx})...")
    logger.info(f"Total dataset size: {len(dataset)}\n")
    
    for i in range(num_samples):
        idx = sample_idx + i
        if idx >= len(dataset):
            logger.warning(f"Index {idx} out of range. Dataset has {len(dataset)} samples.")
            break
        
        logger.info(f"\n{'='*80}")
        logger.info(f"Sample {i+1}/{num_samples} (Index: {idx})")
        logger.info(f"{'='*80}")
        
        try:
            # Lấy sample từ dataset (có augmentation)
            sample = dataset[idx]
            
            audio_source = sample["source"]
            waveform_augmented = sample["waveform"]
            vie_text = sample["raw_vie"]
            eng_text = sample["raw_eng"]
            
            logger.info(f"Audio source: {audio_source}")
            logger.info(f"Vietnamese text: {vie_text}")
            logger.info(f"English text: {eng_text}")
            logger.info(f"Waveform shape: {waveform_augmented.shape}")
            logger.info(f"Waveform dtype: {waveform_augmented.dtype}")
            
            # Load audio gốc để so sánh
            logger.info("Loading original audio (without augmentation)...")
            try:
                waveform_original, sr_original = load_audio_original(
                    audio_source, 
                    target_sr=target_sr, 
                    mono=True
                )
                logger.info(f"Original waveform shape: {waveform_original.shape}")
                logger.info(f"Original sample rate: {sr_original}")
            except Exception as e:
                logger.warning(f"Failed to load original audio: {e}")
                waveform_original = None
            
            # Convert augmented waveform to numpy
            if isinstance(waveform_augmented, torch.Tensor):
                waveform_augmented_np = waveform_augmented.numpy()
            else:
                waveform_augmented_np = waveform_augmented
            
            # Đảm bảo waveform là 1D
            if waveform_augmented_np.ndim > 1:
                waveform_augmented_np = waveform_augmented_np.squeeze()
            
            # Lưu file audio gốc
            if waveform_original is not None:
                original_output_path = os.path.join(
                    output_dir, 
                    f"sample_{idx:04d}_original.wav"
                )
                sf.write(original_output_path, waveform_original, target_sr)
                logger.info(f"✓ Saved original audio: {original_output_path}")
            
            # Lưu file audio sau augmentation từ dataset
            augmented_output_path = os.path.join(
                output_dir, 
                f"sample_{idx:04d}_augmented_dataset.wav"
            )
            sf.write(augmented_output_path, waveform_augmented_np, target_sr)
            logger.info(f"✓ Saved augmented audio (dataset): {augmented_output_path}")
            
            # Test SpecAugment từ collator
            logger.info("\nTesting SpecAugment from collator...")
            
            # Extract features từ waveform (chưa có SpecAugment)
            # Đảm bảo waveform là tensor cho feature extractor
            waveform_tensor = torch.from_numpy(waveform_augmented_np) if isinstance(waveform_augmented_np, np.ndarray) else waveform_augmented_np
            
            features_before_specaug = feature_extractor(
                raw_speech=[waveform_tensor],
                padding=False,
                return_tensors="pt",
                sampling_rate=target_sr,
                return_attention_mask=False,
                do_normalize_per_mel_bins=True,
            )["input_features"]
            
            logger.info(f"Features shape (before SpecAugment): {features_before_specaug.shape}")
            
            # Lưu spectrogram trước SpecAugment
            spec_before_path = os.path.join(
                output_dir,
                f"sample_{idx:04d}_spectrogram_before_specaug.png"
            )
            save_spectrogram_image(
                features_before_specaug.squeeze(0).numpy(),
                spec_before_path,
                title=f"Spectrogram Before SpecAugment (Sample {idx})"
            )
            
            # Lưu numpy array
            np_before_path = os.path.join(
                output_dir,
                f"sample_{idx:04d}_features_before_specaug.npy"
            )
            np.save(np_before_path, features_before_specaug.squeeze(0).numpy())
            logger.info(f"✓ Saved features (before SpecAugment): {np_before_path}")
            
            # Áp dụng collator để có SpecAugment
            if use_spec_augment and data_collator.spec_augment is not None:
                # Tạo batch với 1 sample
                batch_samples = [sample]
                batch = data_collator(batch_samples)
                
                features_after_specaug = batch["audio_input_features"]
                logger.info(f"Features shape (after SpecAugment): {features_after_specaug.shape}")
                
                # Lưu spectrogram sau SpecAugment
                spec_after_path = os.path.join(
                    output_dir,
                    f"sample_{idx:04d}_spectrogram_after_specaug.png"
                )
                save_spectrogram_image(
                    features_after_specaug.squeeze(0).numpy(),
                    spec_after_path,
                    title=f"Spectrogram After SpecAugment (Sample {idx})"
                )
                
                # Lưu numpy array
                np_after_path = os.path.join(
                    output_dir,
                    f"sample_{idx:04d}_features_after_specaug.npy"
                )
                np.save(np_after_path, features_after_specaug.squeeze(0).numpy())
                logger.info(f"✓ Saved features (after SpecAugment): {np_after_path}")
                
                # So sánh features
                logger.info("\n📊 SpecAugment Comparison:")
                feats_before = features_before_specaug.squeeze(0).numpy()
                feats_after = features_after_specaug.squeeze(0).numpy()
                
                logger.info(f"  Before - Mean: {feats_before.mean():.6f}, Std: {feats_before.std():.6f}, Max: {feats_before.max():.6f}, Min: {feats_before.min():.6f}")
                logger.info(f"  After  - Mean: {feats_after.mean():.6f}, Std: {feats_after.std():.6f}, Max: {feats_after.max():.6f}, Min: {feats_after.min():.6f}")
                
                # Đếm số điểm bị mask (giá trị = 0 hoặc gần 0)
                if feats_before.shape == feats_after.shape:
                    diff = np.abs(feats_before - feats_after)
                    masked_points = np.sum(diff > 1e-6)  # Điểm có sự khác biệt đáng kể
                    total_points = feats_before.size
                    mask_ratio = masked_points / total_points
                    logger.info(f"  Masked points: {masked_points}/{total_points} ({mask_ratio*100:.2f}%)")
            
            # Tính toán một số thống kê để so sánh waveform
            if waveform_original is not None:
                logger.info("\n📊 Waveform Comparison Statistics:")
                logger.info(f"  Original - Mean: {waveform_original.mean():.6f}, Std: {waveform_original.std():.6f}, Max: {waveform_original.max():.6f}, Min: {waveform_original.min():.6f}")
                logger.info(f"  Augmented - Mean: {waveform_augmented_np.mean():.6f}, Std: {waveform_augmented_np.std():.6f}, Max: {waveform_augmented_np.max():.6f}, Min: {waveform_augmented_np.min():.6f}")
                
                # Tính correlation nếu độ dài bằng nhau
                if len(waveform_original) == len(waveform_augmented_np):
                    correlation = np.corrcoef(waveform_original, waveform_augmented_np)[0, 1]
                    logger.info(f"  Correlation: {correlation:.6f}")
                else:
                    logger.info(f"  Length mismatch: original={len(waveform_original)}, augmented={len(waveform_augmented_np)}")
            
        except Exception as e:
            logger.error(f"Error processing sample {idx}: {e}", exc_info=True)
            continue
    
    logger.info(f"\n{'='*80}")
    logger.info(f"✅ Test completed! Output files saved to: {output_dir}")
    logger.info(f"{'='*80}")


def main():
    parser = argparse.ArgumentParser(
        description="Test audio augmentation và xuất file để so sánh"
    )
    
    parser.add_argument(
        "--excel_path",
        type=str,
        default="Bahnar_audio_nomalized/final_audio_labels_merged.csv",
        help="Đường dẫn đến file CSV/Excel chứa data"
    )
    parser.add_argument(
        "--audio_col",
        type=str,
        default="Audio_path",
        help="Tên cột chứa đường dẫn audio"
    )
    parser.add_argument(
        "--vie_col",
        type=str,
        default="Tiếng Việt",
        help="Tên cột chứa text tiếng Việt"
    )
    parser.add_argument(
        "--eng_col",
        type=str,
        default="Tiếng Anh",
        help="Tên cột chứa text tiếng Anh"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="test_augmentation_output",
        help="Thư mục để lưu file audio output"
    )
    parser.add_argument(
        "--sample_idx",
        type=int,
        default=0,
        help="Index của sample đầu tiên để test"
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=3,
        help="Số lượng samples để test"
    )
    parser.add_argument(
        "--use_augmentation",
        action="store_true",
        default=True,
        help="Bật augmentation"
    )
    parser.add_argument(
        "--no_augmentation",
        action="store_true",
        help="Tắt augmentation (để so sánh)"
    )
    parser.add_argument(
        "--noise_dir",
        type=str,
        default="data_aug/musan",
        help="Thư mục chứa noise files"
    )
    parser.add_argument(
        "--rir_dir",
        type=str,
        default="data_aug/rir_noises",
        help="Thư mục chứa RIR files"
    )
    parser.add_argument(
        "--aug_noise_prob",
        type=float,
        default=0.6,
        help="Xác suất áp dụng noise"
    )
    parser.add_argument(
        "--aug_rir_prob",
        type=float,
        default=0.5,
        help="Xác suất áp dụng RIR"
    )
    parser.add_argument(
        "--aug_pitch_prob",
        type=float,
        default=0.5,
        help="Xác suất áp dụng pitch shift"
    )
    parser.add_argument(
        "--use_spec_augment",
        action="store_true",
        default=True,
        help="Bật SpecAugment từ collator"
    )
    parser.add_argument(
        "--no_spec_augment",
        action="store_true",
        help="Tắt SpecAugment từ collator"
    )
    
    args = parser.parse_args()
    
    # Xử lý flag augmentation
    use_augmentation = args.use_augmentation and not args.no_augmentation
    use_spec_augment = args.use_spec_augment and not args.no_spec_augment
    
    test_augmentation(
        excel_path=args.excel_path,
        audio_col=args.audio_col,
        vie_col=args.vie_col,
        eng_col=args.eng_col,
        output_dir=args.output_dir,
        sample_idx=args.sample_idx,
        num_samples=args.num_samples,
        use_augmentation=use_augmentation,
        noise_dir=args.noise_dir,
        rir_dir=args.rir_dir,
        aug_noise_prob=args.aug_noise_prob,
        aug_rir_prob=args.aug_rir_prob,
        aug_pitch_prob=args.aug_pitch_prob,
        use_spec_augment=use_spec_augment,
    )


if __name__ == "__main__":
    main()

