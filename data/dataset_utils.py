import os
import shutil
from pathlib import Path
from typing import List, Tuple

def create_dataset_structure(root_dir: str = "data/dataset") -> None:
    """
    Create standard dataset directory structure for thermal image super-resolution.
    
    Creates:
    - data/dataset/
      - train/
        - hr/  # High resolution images
        - lr/  # Low resolution images
      - val/
        - hr/  # High resolution images
        - lr/  # Low resolution images
      - test/
        - hr/  # High resolution images
        - lr/  # Low resolution images
    
    Args:
        root_dir: Root directory for the dataset structure
    """
    root_path = Path(root_dir)
    
    # Create main directories
    for split in ['train', 'val', 'test']:
        (root_path / split / 'hr').mkdir(parents=True, exist_ok=True)
        (root_path / split / 'lr').mkdir(parents=True, exist_ok=True)
    
    print(f"Dataset structure created at {root_path}")
    print("Directories:")
    print("  train/hr/ - High resolution training images")
    print("  train/lr/ - Low resolution training images")
    print("  val/hr/   - High resolution validation images")
    print("  val/lr/   - Low resolution validation images")
    print("  test/hr/  - High resolution test images")
    print("  test/lr/  - Low resolution test images")

def verify_dataset_pairs(lr_dir: str, hr_dir: str) -> Tuple[List[str], List[str]]:
    """
    Verify that LR and HR image pairs match by filename.
    
    Args:
        lr_dir: Directory containing low-resolution images
        hr_dir: Directory containing high-resolution images
    
    Returns:
        Tuple of (matching_files, missing_pairs) where matching_files are filenames 
        that exist in both directories and missing_pairs are files that don't have a pair.
    """
    lr_files = {f.stem: f for f in Path(lr_dir).glob("*.png")}
    hr_files = {f.stem: f for f in Path(hr_dir).glob("*.png")}
    
    matching_files = []
    missing_pairs = []
    
    # Check for matching pairs
    for stem in lr_files:
        if stem in hr_files:
            matching_files.append(stem)
        else:
            missing_pairs.append(f"{stem} (LR exists but no HR)")
    
    for stem in hr_files:
        if stem not in lr_files:
            missing_pairs.append(f"{stem} (HR exists but no LR)")
    
    return matching_files, missing_pairs

def get_dataset_stats(dataset_dir: str = "data/dataset") -> dict:
    """
    Get statistics about the dataset.
    
    Args:
        dataset_dir: Root directory of the dataset
    
    Returns:
        Dictionary with dataset statistics
    """
    dataset_path = Path(dataset_dir)
    stats = {}
    
    for split in ['train', 'val', 'test']:
        lr_dir = dataset_path / split / 'lr'
        hr_dir = dataset_path / split / 'hr'
        
        if lr_dir.exists() and hr_dir.exists():
            lr_count = len(list(lr_dir.glob("*.png")))
            hr_count = len(list(hr_dir.glob("*.png")))
            matching, missing = verify_dataset_pairs(str(lr_dir), str(hr_dir))
            
            stats[split] = {
                'lr_count': lr_count,
                'hr_count': hr_count,
                'paired_count': len(matching),
                'missing_pairs': len(missing),
                'completion_rate': len(matching) / max(lr_count + hr_count - len(matching), 1)
            }
        else:
            stats[split] = {
                'lr_count': 0,
                'hr_count': 0,
                'paired_count': 0,
                'missing_pairs': 0,
                'completion_rate': 0.0
            }
    
    return stats

def print_dataset_report(dataset_dir: str = "data/dataset") -> None:
    """
    Print a comprehensive report of the dataset status.
    
    Args:
        dataset_dir: Root directory of the dataset
    """
    stats = get_dataset_stats(dataset_dir)
    
    print("=" * 50)
    print("THERMAL IMAGE SUPER-RESOLUTION DATASET REPORT")
    print("=" * 50)
    
    total_paired = 0
    total_missing = 0
    
    for split, split_stats in stats.items():
        print(f"\n{split.upper()} SET:")
        print(f"  Low-Resolution Images: {split_stats['lr_count']}")
        print(f"  High-Resolution Images: {split_stats['hr_count']}")
        print(f"  Paired Images: {split_stats['paired_count']}")
        print(f"  Missing Pairs: {split_stats['missing_pairs']}")
        print(f"  Completion Rate: {split_stats['completion_rate']:.2%}")
        
        total_paired += split_stats['paired_count']
        total_missing += split_stats['missing_pairs']
    
    total_possible = total_paired + total_missing
    overall_completion = total_paired / max(total_possible, 1)
    
    print(f"\nOVERALL SUMMARY:")
    print(f"  Total Paired Images: {total_paired}")
    print(f"  Total Missing Pairs: {total_missing}")
    print(f"  Overall Completion Rate: {overall_completion:.2%}")
    
    if overall_completion < 0.9:
        print("\nWARNING: Dataset has significant missing pairs. Consider checking file naming convention.")
        print("LR and HR images must have identical filenames (except for _lr/_hr suffix if used)")
    
    print("=" * 50)