"""
ShadowHand side-grasp image dataset for diffusion policy training.

Reads zarr data (zarr v2 format) with zarr 3.x, bypassing the ReplayBuffer
class to avoid API incompatibilities.
"""

from typing import Dict
import copy
import torch
import numpy as np
import zarr

from diffusion_policy.common.pytorch_util import dict_apply
from diffusion_policy.common.sampler import (
    SequenceSampler, create_indices, get_val_mask, downsample_mask)
from diffusion_policy.model.common.normalizer import LinearNormalizer
from diffusion_policy.dataset.base_dataset import BaseImageDataset
from diffusion_policy.common.normalize_util import get_image_range_normalizer


class _ZarrReplayBufferWrapper:
    """
    Thin wrapper around a zarr v2 store opened with zarr 3.x,
    exposing the same interface that SequenceSampler expects from ReplayBuffer.
    Preloads all data into RAM to avoid zarr mmap issues with DataLoader workers.
    """
    def __init__(self, zarr_path, keys=None):
        root = zarr.open(store=zarr_path, mode='r')
        self._episode_ends = np.asarray(root['meta']['episode_ends'])
        self._keys = keys if keys is not None else list(root['data'].keys())
        # Preload all arrays into RAM (~2.2 GB for 44K steps)
        self._data = {}
        for key in self._keys:
            self._data[key] = np.asarray(root['data'][key])
            print(f"  Preloaded {key}: {self._data[key].shape} {self._data[key].dtype}")

    @property
    def episode_ends(self):
        return self._episode_ends

    @property
    def n_episodes(self):
        return len(self._episode_ends)

    @property
    def n_steps(self):
        if len(self._episode_ends) == 0:
            return 0
        return int(self._episode_ends[-1])

    def keys(self):
        return self._keys

    def __getitem__(self, key):
        return self._data[key]

    def __contains__(self, key):
        return key in self._data


class ShadowHandImageDataset(BaseImageDataset):
    def __init__(self,
            zarr_path,
            horizon=1,
            pad_before=0,
            pad_after=0,
            seed=42,
            val_ratio=0.0,
            max_train_episodes=None,
            ):
        super().__init__()

        self.replay_buffer = _ZarrReplayBufferWrapper(
            zarr_path, keys=['img_fixed', 'state', 'action'])

        val_mask = get_val_mask(
            n_episodes=self.replay_buffer.n_episodes,
            val_ratio=val_ratio,
            seed=seed)
        train_mask = ~val_mask
        train_mask = downsample_mask(
            mask=train_mask,
            max_n=max_train_episodes,
            seed=seed)

        indices = create_indices(
            self.replay_buffer.episode_ends,
            sequence_length=horizon,
            pad_before=pad_before,
            pad_after=pad_after,
            episode_mask=train_mask)

        self.indices = indices
        self.train_mask = train_mask
        self.horizon = horizon
        self.pad_before = pad_before
        self.pad_after = pad_after
        self.sequence_length = horizon

    def get_validation_dataset(self):
        val_set = copy.copy(self)
        val_mask = ~self.train_mask
        if not np.any(val_mask):
            val_set.indices = np.zeros((0, 4), dtype=np.int64)
        else:
            val_set.indices = create_indices(
                self.replay_buffer.episode_ends,
                sequence_length=self.horizon,
                pad_before=self.pad_before,
                pad_after=self.pad_after,
                episode_mask=val_mask)
        val_set.train_mask = val_mask
        return val_set

    def get_normalizer(self, mode='limits', **kwargs):
        # Load action and state arrays for normalizer fitting
        action = np.asarray(self.replay_buffer['action'])
        state = np.asarray(self.replay_buffer['state'])

        data = {
            'action': action,
            'state': state,
        }
        normalizer = LinearNormalizer()
        normalizer.fit(data=data, last_n_dims=1, mode=mode, **kwargs)
        normalizer['img_fixed'] = get_image_range_normalizer()
        return normalizer

    def __len__(self) -> int:
        return len(self.indices)

    def _sample_sequence(self, idx):
        buffer_start_idx, buffer_end_idx, sample_start_idx, sample_end_idx = self.indices[idx]
        result = dict()
        for key in self.replay_buffer.keys():
            input_arr = self.replay_buffer[key]
            sample = np.asarray(input_arr[buffer_start_idx:buffer_end_idx])
            data = sample
            if (sample_start_idx > 0) or (sample_end_idx < self.sequence_length):
                data = np.zeros(
                    shape=(self.sequence_length,) + input_arr.shape[1:],
                    dtype=input_arr.dtype)
                if sample_start_idx > 0:
                    data[:sample_start_idx] = sample[0]
                if sample_end_idx < self.sequence_length:
                    data[sample_end_idx:] = sample[-1]
                data[sample_start_idx:sample_end_idx] = sample
            result[key] = data
        return result

    def _sample_to_data(self, sample):
        # img: (T, H, W, 3) uint8 -> (T, 3, H, W) float32 [0, 1]
        image = np.moveaxis(sample['img_fixed'], -1, 1).astype(np.float32) / 255.0
        state = sample['state'].astype(np.float32)
        action = sample['action'].astype(np.float32)

        data = {
            'obs': {
                'img_fixed': image,   # T, 3, 128, 128
                'state': state,       # T, 34
            },
            'action': action,         # T, 26
        }
        return data

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self._sample_sequence(idx)
        data = self._sample_to_data(sample)
        torch_data = dict_apply(data, lambda x: torch.from_numpy(x.copy()))
        return torch_data
