"""
Cleanup script to delete all output files from the last case.
This script removes all generated outputs from previous analysis runs.
"""

import os
import shutil
from pathlib import Path


def cleanup_output():
    """Delete all output files and directories from the last case."""

    # Get the base directory (where this script is located)
    base_dir = Path(__file__).parent

    # Define output directories to clean
    output_dirs = [
        base_dir / "output_videos",
        base_dir / "output_stats",
        base_dir / "output_stats_corrected"
    ]

    # Track what was deleted
    deleted_items = []
    errors = []

    print("Starting cleanup of output files...\n")

    for output_dir in output_dirs:
        if not output_dir.exists():
            print(f"⏭️  Skipping {output_dir.name} (doesn't exist)")
            continue

        print(f"Cleaning {output_dir.name}...")

        try:
            # Get all items in the directory
            items = list(output_dir.iterdir())

            if not items:
                print(f"  └─ Directory is already empty")
                continue

            # Delete each item
            for item in items:
                try:
                    if item.is_file():
                        item.unlink()
                        deleted_items.append(str(item))
                        print(f"  └─ Deleted file: {item.name}")
                    elif item.is_dir():
                        shutil.rmtree(item)
                        deleted_items.append(str(item))
                        print(f"  └─ Deleted directory: {item.name}")
                except Exception as e:
                    error_msg = f"Failed to delete {item.name}: {str(e)}"
                    errors.append(error_msg)
                    print(f"  └─ ❌ {error_msg}")

        except Exception as e:
            error_msg = f"Error accessing {output_dir.name}: {str(e)}"
            errors.append(error_msg)
            print(f"  └─ ❌ {error_msg}")

    # Print summary
    print("\n" + "="*60)
    print("CLEANUP SUMMARY")
    print("="*60)
    print(f"Total items deleted: {len(deleted_items)}")

    if errors:
        print(f"\n⚠️  Errors encountered: {len(errors)}")
        for error in errors:
            print(f"  - {error}")
    else:
        print("\n✅ Cleanup completed successfully!")

    return len(deleted_items), len(errors)


if __name__ == "__main__":
    try:
        deleted_count, error_count = cleanup_output()

        # Exit with appropriate code
        exit(0 if error_count == 0 else 1)

    except KeyboardInterrupt:
        print("\n\n⚠️  Cleanup interrupted by user")
        exit(1)
    except Exception as e:
        print(f"\n❌ Unexpected error: {str(e)}")
        exit(1)
