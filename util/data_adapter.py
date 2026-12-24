"""Read-only dataset adaptation shared by all compared methods."""
import json
from pathlib import Path
import numpy as np
from PIL import Image


class DataAdapter:
    def __init__(self, config_path, dataset_name):
        self.config_path = Path(config_path).resolve()
        self.config = json.loads(self.config_path.read_text(encoding='utf-8'))
        self.name = dataset_name
        self.options = self.config['datasets'][dataset_name]
        self.root = Path(self.config['data_root']) / self.options['directory']
        self.split_root = Path(self.config.get('split_root', './datasets')) / dataset_name / 'img_idx'
        self.threshold = int(self.config.get('mask_threshold', 127))
        if not 0 <= self.threshold < 255:
            raise ValueError('mask_threshold must be in [0,254]')

    def paths(self, sample_id):
        suffix = self.options.get('mask_suffix', '')
        def resolve(directory, stem):
            candidates = [self.root / directory / (stem + ext) for ext in ('.png', '.bmp')]
            existing = [p for p in candidates if p.is_file()]
            if len(existing) != 1:
                raise ValueError(f'{self.name}/{stem}: expected exactly one file: {existing}')
            return existing[0]
        return resolve('images', sample_id), resolve('masks', sample_id + suffix)

    def ids(self, split):
        path = self.split_root / f'{split}_{self.name}.txt'
        ids = [s.strip() for s in path.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
        if len(ids) != len(set(ids)):
            raise ValueError(f'Duplicate IDs in {path}')
        return ids

    def usable_ids(self, split):
        kept, skipped = [], []
        for ident in self.ids(split):
            ip, mp = self.paths(ident)
            with Image.open(ip) as image, Image.open(mp) as mask:
                if image.size != mask.size:
                    skipped.append({'id': ident, 'reason': 'unaligned_size',
                                    'image_size': image.size, 'mask_size': mask.size})
                else:
                    kept.append(ident)
        return kept, skipped

    def load(self, sample_id):
        ip, mp = self.paths(sample_id)
        with Image.open(ip) as image, Image.open(mp) as mask:
            if image.size != mask.size:
                raise ValueError(f'{sample_id}: unequal sizes; no automatic mask resizing allowed')
            image_array = np.array(image.convert('I'), dtype=np.float32)  # [H,W]
            mask_array = np.array(mask)
        if mask_array.ndim == 3:
            if not np.all(mask_array == mask_array[..., :1]):
                raise ValueError(f'{sample_id}: unequal mask channels')
            mask_array = mask_array[..., 0]
        binary = (mask_array > self.threshold).astype(np.float32)  # [H,W], exactly 0/1
        return image_array, binary
