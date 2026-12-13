from types import SimpleNamespace

import tensorlayerx as tlx

from gammagl.datasets.cluster import _convert_record


def test_cluster_official_record_conversion():
    record = SimpleNamespace(
        W=[
            [0, 1, 0, 0, 0, 0],
            [1, 0, 1, 0, 0, 0],
            [0, 1, 0, 1, 0, 0],
            [0, 0, 1, 0, 1, 0],
            [0, 0, 0, 1, 0, 1],
            [0, 0, 0, 0, 1, 0],
        ],
        node_feat=[1, 2, 3, 4, 5, 6],
        node_label=[0, 1, 2, 3, 4, 5],
    )
    graph = _convert_record(record)
    node_features = tlx.convert_to_numpy(graph.x).reshape(-1).tolist()
    node_labels = tlx.convert_to_numpy(graph.y).tolist()
    marked_features = sorted(feature for feature in node_features if feature > 0)

    assert tlx.get_tensor_shape(graph.x) == [graph.num_nodes, 1]
    assert tlx.get_tensor_shape(graph.edge_index)[0] == 2
    assert tlx.get_tensor_shape(graph.edge_attr) == [
        tlx.get_tensor_shape(graph.edge_index)[1],
        1,
    ]
    assert len(node_labels) == graph.num_nodes
    assert set(node_labels) == {0, 1, 2, 3, 4, 5}
    assert marked_features == [1, 2, 3, 4, 5, 6]
