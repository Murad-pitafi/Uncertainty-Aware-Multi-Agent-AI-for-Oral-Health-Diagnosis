"""
Caries segmentation dataset (COCO bounding boxes -> filled-rectangle masks).

The Zenodo release has box annotations, not pixel masks, so each box is drawn as a
filled rectangle. This is a proxy for segmentation and should be described as such
in any write-up.

Annotation discovery lives in coco_utils.py: it skips the benchmarking subset and
merges the full release, which is what the first run got wrong (232 images instead
of ~6,300).
"""
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset

try:
    from caries_agent.coco_utils import load_merged_coco
except ImportError:  # when run from inside src/caries_agent
    from coco_utils import load_merged_coco


class CariesSegmentationDataset(Dataset):
    def __init__(self, data_root, img_size=256, split="train", val_fraction=0.15,
                 seed=42, ann_file=None, include_benchmark=False, records=None, presplit=False):
        self.img_size = img_size
        if records is None:
            records, _ = load_merged_coco(data_root, ann_file=ann_file,
                                          include_benchmark=include_benchmark,
                                          verbose=(split == "train"))
        if presplit:  # records already belong to one split (official benchmark)
            self.samples = list(records)
            return
        # deterministic split on sorted paths so train/val never overlap across runs
        records = sorted(records, key=lambda r: r[0])
        rng = np.random.RandomState(seed)
        order = rng.permutation(len(records))
        n_val = int(len(records) * val_fraction)
        val_idx = set(order[:n_val].tolist())
        self.samples = [r for i, r in enumerate(records)
                        if (i in val_idx) == (split == "val")]
        if not self.samples:
            raise RuntimeError(f"No samples for split='{split}'.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, w, h, boxes, _ = self.samples[idx]
        img = cv2.imread(img_path)
        if img is None:
            raise FileNotFoundError(f"Could not read image: {img_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]  # trust the pixels over the JSON

        mask = np.zeros((h, w), dtype=np.uint8)
        for (x, y, bw, bh) in boxes:
            x0, y0 = max(0, int(x)), max(0, int(y))
            x1, y1 = min(w, int(x + bw)), min(h, int(y + bh))
            mask[y0:y1, x0:x1] = 1

        img = cv2.resize(img, (self.img_size, self.img_size))
        mask = cv2.resize(mask, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)

        img_t = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        mask_t = torch.from_numpy(mask).unsqueeze(0).float()
        return img_t, mask_t
