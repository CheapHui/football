"""
Prepare YOLO dataset by splitting into train/val/test sets.

This script organizes the football players detection dataset into the proper
YOLO training format with train, validation, and test splits.
"""

import os
import shutil
import random
from pathlib import Path
import yaml


def prepare_yolo_dataset(
    source_dir,
    output_dir,
    train_ratio=0.7,
    val_ratio=0.2,
    test_ratio=0.1,
    seed=42
):
    """
    Prepare YOLO dataset with train/val/test splits.

    Args:
        source_dir: Path to source directory containing images/ and labels/
        output_dir: Path to output directory for organized dataset
        train_ratio: Ratio of data for training (default: 0.7)
        val_ratio: Ratio of data for validation (default: 0.2)
        test_ratio: Ratio of data for testing (default: 0.1)
        seed: Random seed for reproducibility
    """

    # Validate ratios
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 0.001:
        raise ValueError(f"Ratios must sum to 1.0, got {train_ratio + val_ratio + test_ratio}")

    # Set random seed for reproducibility
    random.seed(seed)

    # Convert to Path objects
    source_dir = Path(source_dir)
    output_dir = Path(output_dir)

    # Source directories
    source_images = source_dir / "images"
    source_labels = source_dir / "labels"

    # Verify source directories exist
    if not source_images.exists():
        raise FileNotFoundError(f"Images directory not found: {source_images}")
    if not source_labels.exists():
        raise FileNotFoundError(f"Labels directory not found: {source_labels}")

    # Get all image files
    image_files = list(source_images.glob("*.png")) + list(source_images.glob("*.jpg"))
    image_files = [f.name for f in image_files]

    print(f"Found {len(image_files)} images")

    # Verify corresponding labels exist
    valid_files = []
    for img_name in image_files:
        label_name = img_name.rsplit('.', 1)[0] + '.txt'
        label_path = source_labels / label_name
        if label_path.exists():
            valid_files.append(img_name)
        else:
            print(f"Warning: No label found for {img_name}")

    print(f"Found {len(valid_files)} valid image-label pairs")

    # Shuffle the files
    random.shuffle(valid_files)

    # Calculate split indices
    total_files = len(valid_files)
    train_end = int(total_files * train_ratio)
    val_end = train_end + int(total_files * val_ratio)

    # Split files
    train_files = valid_files[:train_end]
    val_files = valid_files[train_end:val_end]
    test_files = valid_files[val_end:]

    print(f"\nDataset split:")
    print(f"  Train: {len(train_files)} images ({len(train_files)/total_files*100:.1f}%)")
    print(f"  Val:   {len(val_files)} images ({len(val_files)/total_files*100:.1f}%)")
    print(f"  Test:  {len(test_files)} images ({len(test_files)/total_files*100:.1f}%)")

    # Create output directory structure
    splits = {
        'train': train_files,
        'val': val_files,
        'test': test_files
    }

    print(f"\nCreating directory structure in {output_dir}...")

    for split_name, files in splits.items():
        # Create directories
        split_images_dir = output_dir / split_name / "images"
        split_labels_dir = output_dir / split_name / "labels"
        split_images_dir.mkdir(parents=True, exist_ok=True)
        split_labels_dir.mkdir(parents=True, exist_ok=True)

        print(f"\nCopying {split_name} files...")

        # Copy files
        for img_name in files:
            # Copy image
            src_img = source_images / img_name
            dst_img = split_images_dir / img_name
            shutil.copy2(src_img, dst_img)

            # Copy label
            label_name = img_name.rsplit('.', 1)[0] + '.txt'
            src_label = source_labels / label_name
            dst_label = split_labels_dir / label_name
            shutil.copy2(src_label, dst_label)

        print(f"  Copied {len(files)} image-label pairs to {split_name}/")

    # Read classes from classes.txt
    classes_file = source_dir / "classes.txt"
    if classes_file.exists():
        with open(classes_file, 'r') as f:
            classes = [line.strip() for line in f if line.strip()]
        print(f"\nFound {len(classes)} classes: {classes}")
    else:
        # Default classes based on notes.json
        classes = ['ball', 'goal', 'goalkeeper', 'player']
        print(f"\nUsing default classes: {classes}")

    # Create dataset.yaml file
    yaml_path = output_dir / "dataset.yaml"
    dataset_config = {
        'path': str(output_dir.absolute()),
        'train': 'train/images',
        'val': 'val/images',
        'test': 'test/images',
        'nc': len(classes),
        'names': classes
    }

    with open(yaml_path, 'w') as f:
        yaml.dump(dataset_config, f, default_flow_style=False, sort_keys=False)

    print(f"\nCreated dataset.yaml at {yaml_path}")

    # Create a summary file
    summary_path = output_dir / "dataset_summary.txt"
    with open(summary_path, 'w') as f:
        f.write("YOLO Dataset Summary\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Total images: {total_files}\n")
        f.write(f"Train: {len(train_files)} images ({len(train_files)/total_files*100:.1f}%)\n")
        f.write(f"Val: {len(val_files)} images ({len(val_files)/total_files*100:.1f}%)\n")
        f.write(f"Test: {len(test_files)} images ({len(test_files)/total_files*100:.1f}%)\n")
        f.write(f"\nClasses ({len(classes)}):\n")
        for i, cls in enumerate(classes):
            f.write(f"  {i}: {cls}\n")
        f.write(f"\nRandom seed: {seed}\n")
        f.write(f"\nDataset config: {yaml_path}\n")

    print(f"Created summary at {summary_path}")
    print("\n" + "=" * 50)
    print("Dataset preparation complete!")
    print("=" * 50)
    print(f"\nYou can now train your YOLO model using:")
    print(f"  dataset.yaml: {yaml_path}")

    return dataset_config


if __name__ == "__main__":
    # Configure paths
    source_directory = Path(__file__).parent / "football-players-detection-1" / "EES_Football"
    output_directory = Path(__file__).parent / "football-players-detection-1" / "yolo_dataset"

    # Prepare dataset with 70% train, 20% val, 10% test
    prepare_yolo_dataset(
        source_dir=source_directory,
        output_dir=output_directory,
        train_ratio=0.7,
        val_ratio=0.2,
        test_ratio=0.1,
        seed=42
    )
