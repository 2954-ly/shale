#!/usr/bin/env python3
"""Test conversation cache default alignment with Strata."""

import sys
import os
import tempfile
from pathlib import Path

# Add the serve directory to path
sys.path.insert(0, str(Path(__file__).parent))

from server import conversation_cache_default_args, CONVERSATION_CACHE_DEFAULT_MIB


def create_mock_engine(supports_flag: bool = True) -> str:
    """Create a temporary file that mimics an engine binary."""
    fd, path = tempfile.mkstemp()
    with os.fdopen(fd, 'wb') as f:
        if supports_flag:
            f.write(b"some binary content --conversation-cache-mib more content")
        else:
            f.write(b"some binary content without the flag")
    return path


def test_default_added_when_not_present():
    """Test that conversation cache is added by default when not in args."""
    args = ["--model", "test.gguf"]
    cfg = {}
    
    # Create a mock engine file that supports the flag
    exe_path = create_mock_engine(supports_flag=True)
    try:
        result = conversation_cache_default_args(args, cfg, exe=exe_path)
        
        assert "--conversation-cache-mib" in result
        idx = result.index("--conversation-cache-mib")
        assert result[idx + 1] == str(CONVERSATION_CACHE_DEFAULT_MIB)
        print("✓ Default added when not present")
    finally:
        Path(exe_path).unlink()


def test_user_choice_respected():
    """Test that user's explicit choice is respected."""
    args = ["--model", "test.gguf", "--conversation-cache-mib", "4096"]
    cfg = {}
    
    exe_path = create_mock_engine(supports_flag=True)
    try:
        result = conversation_cache_default_args(args, cfg, exe=exe_path)
        
        # Should not add another --conversation-cache-mib
        assert result.count("--conversation-cache-mib") == 1
        idx = result.index("--conversation-cache-mib")
        assert result[idx + 1] == "4096"
        print("✓ User choice respected")
    finally:
        Path(exe_path).unlink()


def test_config_override():
    """Test that config can override the default."""
    args = ["--model", "test.gguf"]
    cfg = {"conversation_cache_mib": 16384}
    
    exe_path = create_mock_engine(supports_flag=True)
    try:
        result = conversation_cache_default_args(args, cfg, exe=exe_path)
        
        assert "--conversation-cache-mib" in result
        idx = result.index("--conversation-cache-mib")
        assert result[idx + 1] == "16384"
        print("✓ Config override works")
    finally:
        Path(exe_path).unlink()


def test_config_zero_disables():
    """Test that config value of 0 disables conversation cache."""
    args = ["--model", "test.gguf"]
    cfg = {"conversation_cache_mib": 0}
    
    exe_path = create_mock_engine(supports_flag=True)
    try:
        result = conversation_cache_default_args(args, cfg, exe=exe_path)
        
        # Should not add the flag
        assert "--conversation-cache-mib" not in result
        print("✓ Config 0 disables cache")
    finally:
        Path(exe_path).unlink()


def test_non_cuda_backend_skipped():
    """Test that non-CUDA backends are skipped (matching Strata)."""
    args = ["--model", "test.gguf"]
    cfg = {"backend": "hip"}
    
    exe_path = create_mock_engine(supports_flag=True)
    try:
        result = conversation_cache_default_args(args, cfg, exe=exe_path)
        
        # Should not add the flag for HIP backend
        assert "--conversation-cache-mib" not in result
        print("✓ Non-CUDA backend skipped")
    finally:
        Path(exe_path).unlink()


def test_engine_without_support_skipped():
    """Test that engines without support are skipped."""
    args = ["--model", "test.gguf"]
    cfg = {}
    
    exe_path = create_mock_engine(supports_flag=False)
    try:
        result = conversation_cache_default_args(args, cfg, exe=exe_path)
        
        # Should not add the flag
        assert "--conversation-cache-mib" not in result
        print("✓ Engine without support skipped")
    finally:
        Path(exe_path).unlink()


if __name__ == "__main__":
    test_default_added_when_not_present()
    test_user_choice_respected()
    test_config_override()
    test_config_zero_disables()
    test_non_cuda_backend_skipped()
    test_engine_without_support_skipped()
    print("\n✅ All tests passed!")
