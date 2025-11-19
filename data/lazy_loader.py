# 文件: data/lazy_loader.py
# (RgbTsdLazyDataset - Final Robust Version)

import os
import glob
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Optional, List, Tuple, Dict, Any
from tqdm import tqdm
import warnings
import traceback # Import traceback for detailed error printing

# --- Robust Loaders (Added Checks and Error Context) ---

def rgb_loader(file_path: str) -> np.ndarray:
    """Loads RGB image with checks."""
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"[rgb_loader] File not found: {file_path}")
    try:
        rgb = cv2.imread(file_path, cv2.IMREAD_COLOR)
        if rgb is None:
            raise IOError(f"[rgb_loader] cv2.imread failed (corrupted/unsupported?): {file_path}")
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
        rgb = rgb.astype(np.float32) / 255.0
        return rgb
    except Exception as e:
        print(f"[rgb_loader] Error loading '{file_path}': {type(e).__name__} - {e}")
        raise

def tsd_loader(file_path: str) -> np.ndarray:
    """Loads TSD image with checks."""
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"[tsd_loader] File not found: {file_path}")
    try:
        tsd = cv2.imread(file_path, cv2.IMREAD_COLOR)
        if tsd is None:
            raise IOError(f"[tsd_loader] cv2.imread failed (corrupted/unsupported?): {file_path}")
        tsd = cv2.cvtColor(tsd, cv2.COLOR_BGR2RGB)
        tsd = tsd.astype(np.float32) / 255.0
        return tsd
    except Exception as e:
        print(f"[tsd_loader] Error loading '{file_path}': {type(e).__name__} - {e}")
        raise

def label_loader_txt(file_path: str) -> torch.Tensor:
    """Loads YOLO format .txt label with detailed checks."""
    labels = []
    if not os.path.isfile(file_path):
        # This case *should* be prevented by __init__, but check anyway
        warnings.warn(f"[label_loader_txt] Label file not found: {file_path}", RuntimeWarning, stacklevel=2)
        return torch.empty((0, 5), dtype=torch.float32)
    try:
        with open(file_path, 'r', encoding='utf-8') as f: # Specify encoding
            for line_num, line in enumerate(f):
                line = line.strip()
                if not line or line.startswith('#'): continue # Skip empty lines/comments

                parts_str = line.split()
                if len(parts_str) != 5:
                    warnings.warn(f"[label_loader_txt] File '{os.path.basename(file_path)}' line {line_num+1}: Expected 5 values, got {len(parts_str)}. Skipping line: '{line}'", RuntimeWarning, stacklevel=2)
                    continue
                try:
                    parts = [float(x) for x in parts_str]
                    # Basic validation (class_id>=0, coords between 0-1)
                    if parts[0] < 0:
                         warnings.warn(f"[label_loader_txt] File '{os.path.basename(file_path)}' line {line_num+1}: Invalid class ID {parts[0]}. Skipping line.", RuntimeWarning, stacklevel=2)
                         continue
                    if not all(0.0 <= coord <= 1.0 for coord in parts[1:]):
                         warnings.warn(f"[label_loader_txt] File '{os.path.basename(file_path)}' line {line_num+1}: Coordinates out of [0, 1] range. Skipping line: {parts[1:]}", RuntimeWarning, stacklevel=2)
                         continue
                    labels.append(parts)
                except ValueError:
                    warnings.warn(f"[label_loader_txt] File '{os.path.basename(file_path)}' line {line_num+1}: Cannot convert to float. Skipping line: '{line}'", RuntimeWarning, stacklevel=2)
                    continue

        if not labels:
            # Return empty tensor if file had no valid labels
            return torch.empty((0, 5), dtype=torch.float32)
        else:
            return torch.tensor(labels, dtype=torch.float32)

    except Exception as e:
        print(f"[label_loader_txt] Error loading '{file_path}': {type(e).__name__} - {e}")
        raise

# --- RgbTsdLazyDataset (Added Checks in __init__, Robust __getitem__) ---

class RgbTsdLazyDataset(Dataset):
    """Robust lazy loading Dataset for separate RGB & TSD PNGs with nested structure."""
    def __init__(self,
                 img_root: str,
                 label_root: str,
                 transforms: Optional[callable] = None):
        super().__init__()
        self.img_root = img_root
        self.label_root = label_root
        self.transforms = transforms
        self.samples: List[Tuple[str, str, str]] = []

        print(f"Initializing RgbTsdLazyDataset...")
        print(f"Scanning labels: {label_root}")
        if not os.path.isdir(label_root):
            raise FileNotFoundError(f"Label directory not found: {label_root}")
            
        label_files = sorted(glob.glob(os.path.join(label_root, '*.txt')))
        if not label_files:
            raise FileNotFoundError(f"No .txt label files found in {label_root}")

        print(f"Matching images in: {img_root}")
        if not os.path.isdir(img_root):
             raise FileNotFoundError(f"Image root directory not found: {img_root}")

        found_samples = 0
        skipped_clips = 0
        skipped_frames = 0
        
        for label_path in tqdm(label_files, desc="Processing labels/clips"):
            clip_name = os.path.basename(label_path).replace('.txt', '')
            clip_img_dir = os.path.join(self.img_root, clip_name)
            rgb_dir = os.path.join(clip_img_dir, 'rgb')
            tsd_dir = os.path.join(clip_img_dir, 'tsd')

            if not os.path.isdir(clip_img_dir) or not os.path.isdir(rgb_dir) or not os.path.isdir(tsd_dir):
                skipped_clips += 1
                continue # Skip if clip dir or subdirs don't exist

            # Use iglob for efficiency
            frame_found_in_clip = False
            for rgb_path in glob.iglob(os.path.join(rgb_dir, '*_gtResize.png')):
                if not os.path.isfile(rgb_path): continue

                base_filename = os.path.basename(rgb_path)
                frame_id = base_filename.replace('_gtResize.png', '')
                tsd_path = os.path.join(tsd_dir, f"{frame_id}_tsd.png")

                if os.path.isfile(tsd_path): # Check if corresponding TSD file exists
                    self.samples.append((rgb_path, tsd_path, label_path))
                    found_samples += 1
                    frame_found_in_clip = True
                else:
                    skipped_frames +=1 # Count frames missing TSD pair

            # if not frame_found_in_clip: # Optional: Warn if a clip had labels but no valid frames
            #    warnings.warn(f"Clip '{clip_name}' from label '{os.path.basename(label_path)}' found no matching RGB/TSD frames.", RuntimeWarning, stacklevel=2)


        if not self.samples:
            raise RuntimeError(f"Initialization failed: No matching (RGB, TSD, Label) pairs found between {img_root} and {label_root}. "
                               f"Checked {len(label_files)} labels. Skipped {skipped_clips} clips due to missing image folders. "
                               f"Skipped {skipped_frames} frames due to missing TSD pairs. "
                               f"Verify paths, subfolder structure ('rgb'/'tsd'), and filenames ('*_gtResize.png'/'*_tsd.png').")

        print(f"Initialization complete. Found {found_samples} valid frames across {len(label_files) - skipped_clips} clips.")
        if skipped_clips > 0: print(f"Skipped {skipped_clips} clips due to missing folders.")
        if skipped_frames > 0: print(f"Skipped {skipped_frames} frames due to missing TSD pairs.")


    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        """Loads, resizes, and prepares a single sample."""
        if index >= len(self.samples):
            # This should ideally not happen if DataLoader is used correctly
            raise IndexError(f"Index {index} out of bounds for dataset of size {len(self.samples)}")

        rgb_path, tsd_path, label_path = self.samples[index]

        try:
            # 1. Load data using robust loaders
            rgb_image = rgb_loader(rgb_path) # NumPy (H_orig, W_orig, C), [0, 1]
            tsd_image = tsd_loader(tsd_path) # NumPy (H_orig, W_orig, C), [0, 1]
            labels_tensor = label_loader_txt(label_path) # Tensor (N, 5)

            # 2. Resize images
            target_h, target_w = 256, 352
            target_size_cv2 = (target_w, target_h) # OpenCV format (W, H)

            if rgb_image.shape[0] != target_h or rgb_image.shape[1] != target_w:
                rgb_image_resized = cv2.resize(rgb_image, target_size_cv2, interpolation=cv2.INTER_LINEAR)
            else:
                rgb_image_resized = rgb_image # Avoid unnecessary copy

            if tsd_image.shape[0] != target_h or tsd_image.shape[1] != target_w:
                tsd_image_resized = cv2.resize(tsd_image, target_size_cv2, interpolation=cv2.INTER_LINEAR)
            else:
                tsd_image_resized = tsd_image

            # 3. Prepare sample dictionary
            sample = {
                'image': rgb_image_resized,   # NumPy (256, 352, 3)
                'events': tsd_image_resized,  # NumPy (256, 352, 3)
                'labels': labels_tensor       # Tensor (N, 5)
            }

            # 4. Apply transforms if provided
            if self.transforms:
                sample = self.transforms(sample)
                # Assume transforms handle ToTensor and Permute
            else:
                # Manual ToTensor and Permute (H,W,C) -> (C,H,W)
                img_tensor = torch.from_numpy(sample['image'])
                evt_tensor = torch.from_numpy(sample['events'])
                sample['image'] = img_tensor.permute(2, 0, 1).contiguous()
                sample['events'] = evt_tensor.permute(2, 0, 1).contiguous()
                # Labels are already Tensor

            # Final check of shapes before returning (optional)
            # print(f"DEBUG __getitem__({index}): event shape={sample['events'].shape}, image shape={sample['image'].shape}, label shape={sample['labels'].shape}")

            return sample

        except Exception as e:
            # Enhanced error message including the problematic index and file paths
            print(f"\n!!!!!! FATAL ERROR in RgbTsdLazyDataset __getitem__ (Index: {index}) !!!!!!")
            print(f"Failed processing sample:")
            print(f"  RGB Path: {rgb_path}")
            print(f"  TSD Path: {tsd_path}")
            print(f"  Label Path: {label_path}")
            print(f"Error Type: {type(e).__name__}")
            print(f"Error Details: {e}")
            print("Traceback:")
            traceback.print_exc() # Print full traceback from worker
            print("!!!!!! END OF ERROR !!!!!!\n")
            # Re-raise the exception so the DataLoader worker fails cleanly
            raise e