from assistant.data import create_sequences


def test_create_sequences() -> None:
    inputs, targets = create_sequences([0, 1, 2, 3, 4, 5], sequence_length=2)
    assert inputs.tolist() == [[0, 1], [2, 3]]
    assert targets.tolist() == [[1, 2], [3, 4]]


def test_create_sequences_with_stride() -> None:
    inputs, targets = create_sequences(
        [0, 1, 2, 3, 4, 5], sequence_length=2, stride=1
    )
    assert inputs.tolist() == [[0, 1], [1, 2], [2, 3], [3, 4]]
    assert targets.tolist() == [[1, 2], [2, 3], [3, 4], [4, 5]]
