#!/usr/bin/env python3
"""
Test script for HF Hub checkpoint upload
Tests the BytesIO buffer upload without writing to disk
"""

import os
import io
import torch
from pathlib import Path
from huggingface_hub import HfApi, login


def load_env_file(env_file: str = "key.env"):
    """Load environment variables from .env file"""
    env_path = Path(env_file)
    
    if not env_path.exists():
        return False
    
    try:
        with open(env_path, 'r') as f:
            for line in f:
                line = line.strip()
                # Skip empty lines and comments
                if not line or line.startswith('#'):
                    continue
                
                # Parse KEY=VALUE
                if '=' in line:
                    key, value = line.split('=', 1)
                    key = key.strip()
                    value = value.strip().strip('"').strip("'")
                    os.environ[key] = value
                    print(f"✅ Loaded {key} from {env_file}")
        
        return True
    except Exception as e:
        print(f"⚠️  Failed to load {env_file}: {e}")
        return False

def test_hf_hub_connection():
    """Test HF Hub connection and authentication"""
    print("=" * 70)
    print("TEST 1: HF Hub Connection")
    print("=" * 70)
    
    # Get token
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        print("❌ HF_TOKEN not found in environment variables")
        print("   Set it with: export HF_TOKEN='hf_xxxxxxxxxxxxxxxxxxxxx'")
        return False
    
    try:
        # Login
        login(token=hf_token)
        print("✅ Successfully authenticated with HF Hub")
        
        # Test API
        api = HfApi()
        user_info = api.whoami(token=hf_token)
        print(f"✅ Logged in as: {user_info['name']}")
        return True
        
    except Exception as e:
        print(f"❌ Failed to connect to HF Hub: {e}")
        return False


def test_create_repo(repo_id: str, private: bool = True):
    """Test creating a repository"""
    print("\n" + "=" * 70)
    print("TEST 2: Create Repository")
    print("=" * 70)
    
    hf_token = os.environ.get("HF_TOKEN")
    
    try:
        api = HfApi()
        
        # Create repo
        api.create_repo(
            repo_id=repo_id,
            repo_type="model",
            private=private,
            exist_ok=True,
            token=hf_token
        )
        
        print(f"✅ Repository ready: {repo_id}")
        print(f"   URL: https://huggingface.co/{repo_id}")
        return True
        
    except Exception as e:
        print(f"❌ Failed to create repository: {e}")
        return False


def test_buffer_upload(repo_id: str):
    """Test uploading via BytesIO buffer (no disk write)"""
    print("\n" + "=" * 70)
    print("TEST 3: Buffer Upload (No Disk Write)")
    print("=" * 70)
    
    hf_token = os.environ.get("HF_TOKEN")
    
    try:
        # Create a dummy checkpoint
        dummy_checkpoint = {
            "model": {
                "layer1.weight": torch.randn(100, 100),
                "layer1.bias": torch.randn(100),
                "layer2.weight": torch.randn(100, 100),
                "layer2.bias": torch.randn(100),
            },
            "optimizer": {"state": {}, "param_groups": []},
            "scheduler": {"last_epoch": 0},
            "epoch": 1,
            "step": 500,
            "stage": "test",
        }
        
        print("Creating checkpoint in memory...")
        
        # Save to BytesIO buffer (in-memory, no disk write)
        buf = io.BytesIO()
        torch.save(dummy_checkpoint, buf)
        buf.seek(0)
        
        # Calculate size
        size_mb = buf.getbuffer().nbytes / (1024 * 1024)
        print(f"✅ Checkpoint created in memory: {size_mb:.2f} MB")
        
        # Upload directly from buffer
        print("Uploading to HF Hub...")
        api = HfApi()
        
        api.upload_file(
            path_or_fileobj=buf,
            path_in_repo="test_checkpoints/test_upload.bin",
            repo_id=repo_id,
            repo_type="model",
            token=hf_token,
            commit_message="Test upload via BytesIO buffer"
        )
        
        print(f"✅ Successfully uploaded checkpoint to HF Hub")
        print(f"   URL: https://huggingface.co/{repo_id}/blob/main/test_checkpoints/test_upload.bin")
        print(f"   ⚠️  No disk write was performed!")
        return True
        
    except Exception as e:
        print(f"❌ Failed to upload: {e}")
        return False


def test_download_checkpoint(repo_id: str):
    """Test downloading the uploaded checkpoint"""
    print("\n" + "=" * 70)
    print("TEST 4: Download and Verify")
    print("=" * 70)
    
    hf_token = os.environ.get("HF_TOKEN")
    
    try:
        from huggingface_hub import hf_hub_download
        
        print("Downloading checkpoint...")
        
        checkpoint_path = hf_hub_download(
            repo_id=repo_id,
            filename="test_checkpoints/test_upload.bin",
            token=hf_token
        )
        
        print(f"✅ Downloaded to: {checkpoint_path}")
        
        # Load and verify
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        
        print("✅ Checkpoint loaded successfully")
        print(f"   Keys: {list(checkpoint.keys())}")
        print(f"   Step: {checkpoint.get('step')}")
        print(f"   Stage: {checkpoint.get('stage')}")
        
        return True
        
    except Exception as e:
        print(f"❌ Failed to download: {e}")
        return False


def cleanup_test_files(repo_id: str):
    """Clean up test files from repository"""
    print("\n" + "=" * 70)
    print("CLEANUP: Remove Test Files")
    print("=" * 70)
    
    hf_token = os.environ.get("HF_TOKEN")
    
    try:
        api = HfApi()
        
        # Delete test file
        api.delete_file(
            path_in_repo="test_checkpoints/test_upload.bin",
            repo_id=repo_id,
            repo_type="model",
            token=hf_token,
            commit_message="Cleanup test files"
        )
        
        print("✅ Test files cleaned up")
        return True
        
    except Exception as e:
        print(f"⚠️  Cleanup failed (may not exist): {e}")
        return False


def main():
    """Run all tests"""
    print("\n" + "=" * 70)
    print("HF HUB CHECKPOINT UPLOAD TEST")
    print("=" * 70)
    
    # Try to load .env file first
    print("\nLoading environment variables...")
    if load_env_file("key.env"):
        print("✅ Environment variables loaded from key.env")
    elif load_env_file(".env"):
        print("✅ Environment variables loaded from .env")
    else:
        print("⚠️  No .env file found, using system environment variables")
    
    # Configuration
    # CHANGE THIS to your HF username and desired repo name
    repo_id = "cuong06/test-checkpoint-upload"
    
    print(f"\nTest Configuration:")
    print(f"  Repository: {repo_id}")
    print(f"  Private: True")
    
    # Check if HF_TOKEN is set
    if not os.environ.get("HF_TOKEN"):
        print("\n" + "=" * 70)
        print("ERROR: HF_TOKEN not set")
        print("=" * 70)
        print("\nPlease set your Hugging Face token:")
        print("  Option 1: Create key.env file with:")
        print("    HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxx")
        print("  Option 2: Export in terminal:")
        print("    export HF_TOKEN='hf_xxxxxxxxxxxxxxxxxxxxx'")
        print("\nGet your token from: https://huggingface.co/settings/tokens")
        return
    
    # Run tests
    results = []
    
    # Test 1: Connection
    results.append(("Connection", test_hf_hub_connection()))
    
    if not results[0][1]:
        print("\n❌ Connection test failed. Stopping.")
        return
    
    # Test 2: Create repo
    results.append(("Create Repo", test_create_repo(repo_id, private=True)))
    
    # Test 3: Buffer upload
    results.append(("Buffer Upload", test_buffer_upload(repo_id)))
    
    # Test 4: Download
    results.append(("Download", test_download_checkpoint(repo_id)))
    
    # Cleanup
    results.append(("Cleanup", cleanup_test_files(repo_id)))
    
    # Summary
    print("\n" + "=" * 70)
    print("TEST SUMMARY")
    print("=" * 70)
    
    for test_name, passed in results:
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{status:10} {test_name}")
    
    all_passed = all(passed for _, passed in results[:-1])  # Exclude cleanup
    
    if all_passed:
        print("\n🎉 All tests passed!")
        print(f"\nYou can now use HF Hub for checkpoint uploads:")
        print(f"  1. Set hf_hub_repo_id='{repo_id}' in your config")
        print(f"  2. Set use_hf_hub=True")
        print(f"  3. Train and checkpoints will upload automatically")
    else:
        print("\n⚠️  Some tests failed. Check the errors above.")


if __name__ == "__main__":
    main()

