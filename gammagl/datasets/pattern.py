import os
import os.path as osp
import pickle
from typing import Callable, Optional

import numpy as np
import tensorlayerx as tlx
from gammagl.data import Graph, InMemoryDataset, download_url, extract_zip


class _DotDict(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as error:
            raise AttributeError(name) from error


class _PatternUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if name == 'DotDict':
            return _DotDict
        return super().find_class(module, name)


def _load_records(path):
    with open(path, 'rb') as raw_file:
        records = _PatternUnpickler(raw_file).load()
    if not isinstance(records, (list, tuple)):
        raise ValueError('Expected an official PATTERN split containing graph records.')
    return records


def _convert_record(record):
    adjacency = np.asarray(record.W)
    node_features = np.asarray(record.node_feat, dtype=np.int64).reshape(-1)
    node_labels = np.asarray(record.node_label, dtype=np.int64).reshape(-1)
    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError('Expected a square PATTERN adjacency matrix.')
    if adjacency.shape[0] != node_features.size or node_features.size != node_labels.size:
        raise ValueError('PATTERN adjacency, node features, and labels must align.')

    edge_index = np.stack(np.nonzero(adjacency), axis=0).astype(np.int64)
    return Graph(
        x=tlx.convert_to_tensor(node_features.reshape(-1, 1), dtype=tlx.int64),
        edge_index=tlx.convert_to_tensor(edge_index, dtype=tlx.int64),
        edge_attr=tlx.ones((edge_index.shape[1], 1), dtype=tlx.float32),
        y=tlx.convert_to_tensor(node_labels, dtype=tlx.int64),
    )


class Pattern(InMemoryDataset):
    """The official PATTERN SBM node-classification dataset."""

    url = 'https://www.dropbox.com/s/qvu0r11tjyt6jyb/SBM_PATTERN.zip?dl=1'
    splits = ('train', 'val', 'test')

    def __init__(
        self,
        root: str = './data',
        split: str = 'train',
        transform: Optional[Callable] = None,
        pre_transform: Optional[Callable] = None,
        pre_filter: Optional[Callable] = None,
        force_reload: bool = False,
    ):
        self.split = split.lower()
        if self.split not in self.splits:
            raise ValueError(
                f"Invalid split '{split}'; expected one of {self.splits}."
            )
        super().__init__(
            root,
            transform,
            pre_transform,
            pre_filter,
            force_reload=force_reload,
        )
        split_path = self.processed_paths[self.splits.index(self.split)]
        self.data, self.slices = self.load_data(split_path)

    @property
    def processed_dir(self) -> str:
        return osp.join(self.root, 'PATTERN', 'official', 'processed')

    @property
    def raw_dir(self) -> str:
        return osp.join(self.root, 'PATTERN', 'raw')

    @property
    def raw_file_names(self):
        return [f'SBM_PATTERN_{split}.pkl' for split in self.splits]

    @property
    def processed_file_names(self):
        return [f'{tlx.BACKEND}_official_{split}.pt' for split in self.splits]

    @property
    def num_node_types(self) -> int:
        return 3

    @property
    def num_classes(self) -> int:
        return 2

    def download(self) -> None:
        path = download_url(self.url, self.raw_dir, filename='SBM_PATTERN.zip')
        extract_zip(path, self.raw_dir)
        os.unlink(path)

    def process(self) -> None:
        for raw_path, processed_path in zip(self.raw_paths, self.processed_paths):
            data_list = []
            for record in _load_records(raw_path):
                data = _convert_record(record)
                if self.pre_filter is not None and not self.pre_filter(data):
                    continue
                if self.pre_transform is not None:
                    data = self.pre_transform(data)
                data_list.append(data)
            self.save_data(self.collate(data_list), processed_path)

    def __repr__(self) -> str:
        return f'Pattern({self.split}, {len(self)})'
