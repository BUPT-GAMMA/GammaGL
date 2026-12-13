from types import SimpleNamespace

import tensorlayerx as tlx

from gammagl.datasets.pattern import _convert_record


def test_pattern_official_record_conversion():
    record = SimpleNamespace(
        W=[[0, 1, 0], [1, 0, 1], [0, 1, 0]],
        node_feat=[0, 1, 2],
        node_label=[0, 1, 0],
    )
    graph = _convert_record(record)
    node_labels = tlx.convert_to_numpy(graph.y)

    assert tlx.get_tensor_shape(graph.x) == [graph.num_nodes, 1]
    assert tlx.get_tensor_shape(graph.edge_index)[0] == 2
    assert tlx.get_tensor_shape(graph.edge_attr) == [
        tlx.get_tensor_shape(graph.edge_index)[1],
        1,
    ]
    assert node_labels.shape[0] == graph.num_nodes
    assert node_labels.tolist() == [0, 1, 0]
    assert set(tlx.convert_to_numpy(graph.x).reshape(-1).tolist()) <= {0, 1, 2}
