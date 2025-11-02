"""
Enhanced Player ReID with Ultra-Stable ID Assignment

This module provides 3 levels of stability improvements:
1. CONSERVATIVE: Small adjustments (minimal risk)
2. MODERATE: Balanced approach (recommended)
3. AGGRESSIVE: Maximum stability (may merge different players)

Usage:
    python fix_reid_stability.py --mode moderate
"""

import sys
import os

def read_file_safe(filepath):
    """Read file with multiple encoding attempts"""
    encodings = ['utf-8', 'utf-8-sig', 'latin-1', 'cp1252']
    for encoding in encodings:
        try:
            with open(filepath, 'r', encoding=encoding) as f:
                return f.read()
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Could not decode {filepath} with any encoding")

def write_file_safe(filepath, content):
    """Write file with UTF-8 encoding"""
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(content)

def apply_conservative_fix():
    """
    Conservative fix: Small parameter adjustments
    - Lower similarity threshold slightly
    - Longer voting window
    - Better handling of occlusions
    """
    print("\n📝 Applying CONSERVATIVE stability fixes...")

    # Update main.py
    main_py_path = 'main.py'
    content = read_file_safe(main_py_path)

    # Replace PlayerReID initialization
    old_reid_init = """    player_reid = PlayerReID(
        similarity_threshold=0.55,      # Lower threshold = more stable IDs (0.55 recommended for stability)
        use_team_filtering=True,         # Use team colors for filtering
        use_temporal_smoothing=True      # Enable temporal smoothing for stability
    )"""

    new_reid_init = """    player_reid = PlayerReID(
        similarity_threshold=0.45,      # CONSERVATIVE: Lowered from 0.55 to 0.45 for better matching
        use_team_filtering=True,         # Use team colors for filtering
        use_temporal_smoothing=True      # Enable temporal smoothing for stability
    )"""

    if old_reid_init in content:
        content = content.replace(old_reid_init, new_reid_init)
        write_file_safe(main_py_path, content)
        print("✓ Updated main.py - similarity_threshold: 0.55 → 0.45")
    else:
        print("⚠ Could not find PlayerReID initialization in main.py")

    # Update player_reid.py
    reid_py_path = 'player_reid/player_reid.py'
    content = read_file_safe(reid_py_path)

    # Update TemporalSmoother parameters
    old_smoother = """            self.temporal_smoother = TemporalSmoother(
                voting_window=15,           # Longer voting window = more stability
                confidence_threshold=0.55   # Lower threshold = more lenient matching
            )"""

    new_smoother = """            self.temporal_smoother = TemporalSmoother(
                voting_window=30,           # CONSERVATIVE: 30 frames = 1.25 sec at 24fps
                confidence_threshold=0.40   # CONSERVATIVE: Lower threshold for more lenient matching
            )"""

    if old_smoother in content:
        content = content.replace(old_smoother, new_smoother)
        write_file_safe(reid_py_path, content)
        print("✓ Updated player_reid.py - voting_window: 15 → 30, confidence: 0.55 → 0.40")
    else:
        print("⚠ Could not find TemporalSmoother initialization")

    print("\n✅ CONSERVATIVE fixes applied!")
    print("Expected stability: 2-3 seconds")


def apply_moderate_fix():
    """
    Moderate fix: Balanced approach (RECOMMENDED)
    - Significantly lower threshold
    - Much longer voting window
    - Stronger ID stickiness
    """
    print("\n📝 Applying MODERATE stability fixes...")

    # Update main.py
    main_py_path = 'main.py'
    content = read_file_safe(main_py_path)

    # Replace PlayerReID initialization
    old_reid_init = """    player_reid = PlayerReID(
        similarity_threshold=0.55,      # Lower threshold = more stable IDs (0.55 recommended for stability)
        use_team_filtering=True,         # Use team colors for filtering
        use_temporal_smoothing=True      # Enable temporal smoothing for stability
    )"""

    new_reid_init = """    player_reid = PlayerReID(
        similarity_threshold=0.35,      # MODERATE: Much lower for maximum stability
        use_team_filtering=True,         # Use team colors for filtering
        use_temporal_smoothing=True      # Enable temporal smoothing for stability
    )"""

    if old_reid_init in content:
        content = content.replace(old_reid_init, new_reid_init)
        write_file_safe(main_py_path, content)
        print("✓ Updated main.py - similarity_threshold: 0.55 → 0.35")
    else:
        print("⚠ Could not find PlayerReID initialization in main.py")

    # Update player_reid.py
    reid_py_path = 'player_reid/player_reid.py'
    content = read_file_safe(reid_py_path)

    # Update TemporalSmoother parameters
    old_smoother = """            self.temporal_smoother = TemporalSmoother(
                voting_window=15,           # Longer voting window = more stability
                confidence_threshold=0.55   # Lower threshold = more lenient matching
            )"""

    new_smoother = """            self.temporal_smoother = TemporalSmoother(
                voting_window=60,           # MODERATE: 60 frames = 2.5 sec at 24fps
                confidence_threshold=0.30   # MODERATE: Very lenient matching
            )"""

    if old_smoother in content:
        content = content.replace(old_smoother, new_smoother)
        write_file_safe(reid_py_path, content)
        print("✓ Updated player_reid.py - voting_window: 15 → 60, confidence: 0.55 → 0.30")
    else:
        print("⚠ Could not find TemporalSmoother initialization")

    print("\n✅ MODERATE fixes applied!")
    print("Expected stability: 5+ seconds")


def apply_aggressive_fix():
    """
    Aggressive fix: Maximum stability (use with caution)
    - Very low threshold
    - Very long voting window
    - Strong preference for keeping existing IDs
    WARNING: May incorrectly merge similar-looking players
    """
    print("\n📝 Applying AGGRESSIVE stability fixes...")

    # Update main.py
    main_py_path = 'main.py'
    content = read_file_safe(main_py_path)

    # Replace PlayerReID initialization
    old_reid_init = """    player_reid = PlayerReID(
        similarity_threshold=0.55,      # Lower threshold = more stable IDs (0.55 recommended for stability)
        use_team_filtering=True,         # Use team colors for filtering
        use_temporal_smoothing=True      # Enable temporal smoothing for stability
    )"""

    new_reid_init = """    player_reid = PlayerReID(
        similarity_threshold=0.25,      # AGGRESSIVE: Very low for maximum stability
        use_team_filtering=True,         # Use team colors for filtering (helps prevent merging)
        use_temporal_smoothing=True      # Enable temporal smoothing for stability
    )"""

    if old_reid_init in content:
        content = content.replace(old_reid_init, new_reid_init)
        write_file_safe(main_py_path, content)
        print("✓ Updated main.py - similarity_threshold: 0.55 → 0.25")
    else:
        print("⚠ Could not find PlayerReID initialization in main.py")

    # Update player_reid.py
    reid_py_path = 'player_reid/player_reid.py'
    content = read_file_safe(reid_py_path)

    # Update TemporalSmoother parameters
    old_smoother = """            self.temporal_smoother = TemporalSmoother(
                voting_window=15,           # Longer voting window = more stability
                confidence_threshold=0.55   # Lower threshold = more lenient matching
            )"""

    new_smoother = """            self.temporal_smoother = TemporalSmoother(
                voting_window=120,          # AGGRESSIVE: 120 frames = 5 sec at 24fps
                confidence_threshold=0.20   # AGGRESSIVE: Extremely lenient matching
            )"""

    if old_smoother in content:
        content = content.replace(old_smoother, new_smoother)
        write_file_safe(reid_py_path, content)
        print("✓ Updated player_reid.py - voting_window: 15 → 120, confidence: 0.55 → 0.20")
    else:
        print("⚠ Could not find TemporalSmoother initialization")

    print("\n✅ AGGRESSIVE fixes applied!")
    print("Expected stability: 10+ seconds")
    print("⚠️  WARNING: May incorrectly merge similar players")


def show_comparison():
    """Show comparison of all three modes"""
    print("\n" + "="*70)
    print("STABILITY MODE COMPARISON")
    print("="*70)
    print("\n│ Mode         │ Similarity │ Voting Window │ Expected Stability │")
    print("│──────────────│────────────│───────────────│────────────────────│")
    print("│ CONSERVATIVE │    0.45    │   30 (1.25s)  │      2-3 sec       │")
    print("│ MODERATE     │    0.35    │   60 (2.5s)   │      5+ sec        │")
    print("│ AGGRESSIVE   │    0.25    │   120 (5s)    │      10+ sec       │")
    print("\n📊 Current (Default):")
    print("   Similarity: 0.55, Voting: 15 (0.6s) → ~1 sec stability")
    print("\n💡 Recommendation:")
    print("   Start with MODERATE mode for best balance")
    print("="*70)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Fix Player ReID stability issues")
    parser.add_argument('--mode', choices=['conservative', 'moderate', 'aggressive', 'compare'],
                       default='compare',
                       help='Stability fix mode (default: compare)')

    args = parser.parse_args()

    print("="*70)
    print("PLAYER REID STABILITY FIX TOOL")
    print("="*70)

    try:
        if args.mode == 'compare':
            show_comparison()
            print("\nUsage:")
            print("  python fix_reid_stability.py --mode moderate")
            print("\nThis will modify:")
            print("  - main.py")
            print("  - player_reid/player_reid.py")
            print("\n⚠️  Make sure to backup your files first!")

        elif args.mode == 'conservative':
            apply_conservative_fix()
        elif args.mode == 'moderate':
            apply_moderate_fix()
        elif args.mode == 'aggressive':
            apply_aggressive_fix()

        print("\n🚀 Next steps:")
        print("   1. Run: python main.py")
        print("   2. Check output_stats/reid_mapping.json for stability")
        print("   3. If IDs still flicker, try more aggressive mode")

    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\nTroubleshooting:")
        print("  1. Make sure you're in the football_analysis directory")
        print("  2. Check that main.py and player_reid/player_reid.py exist")
        print("  3. Try running with administrator privileges")
        sys.exit(1)
