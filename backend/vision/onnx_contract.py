"""Check the depth model's ONNX metadata before giving the pinned bytes to OpenCV."""

# ONNX protobuf field numbers. Follow only messages that can contain tensors.
# https://github.com/onnx/onnx/blob/main/onnx/onnx.proto
TENSOR_CONTAINERS = {
    "model": {7: "graph", 20: "training", 25: "function"},
    "training": {1: "graph", 2: "graph"},
    "function": {7: "node", 11: "attribute"},
    "graph": {1: "node", 5: "tensor", 15: "sparse"},
    "node": {5: "attribute"},
    "attribute": {5: "tensor", 6: "graph", 10: "tensor", 11: "graph", 22: "sparse", 23: "sparse"},
    "sparse": {1: "tensor", 2: "tensor"},
    "tensor": {},
}


def _varint(data, offset):
    value = 0
    for shift in range(0, 70, 7):
        if offset == len(data):
            break
        byte = data[offset]
        offset += 1
        value |= (byte & 127) << shift
        if byte < 128 and value < 1 << 64:
            return value, offset
    raise ValueError("invalid protobuf integer in ONNX metadata")


def _fields(data):
    offset = 0
    while offset < len(data):
        tag, offset = _varint(data, offset)
        number, wire = tag >> 3, tag & 7
        if not 0 < number < 1 << 29:
            raise ValueError("invalid protobuf tag in ONNX metadata")
        if wire == 0:
            value, offset = _varint(data, offset)
            yield number, value
            continue
        if wire == 2:
            size, offset = _varint(data, offset)
        elif wire == 1 or wire == 5:
            size = 8 if wire == 1 else 4
        else:
            raise ValueError("unsupported protobuf field in ONNX metadata")
        end = offset + size
        if end > len(data):
            raise ValueError("truncated protobuf field in ONNX metadata")
        yield number, data[offset:end] if wire == 2 else None
        offset = end


def _inspect_tensors(model):
    pending = [("model", model)]
    while pending:
        kind, message = pending.pop()
        children = TENSOR_CONTAINERS[kind]
        for number, value in _fields(message):
            if kind == "tensor" and (number == 13 or (number == 14 and value != 0)):
                raise ValueError("metric depth ONNX must embed all tensor data in the pinned file")
            if number in children:
                if not isinstance(value, memoryview):
                    raise ValueError("invalid nested message in ONNX metadata")
                pending.append((children[number], value))


def _values(data, number):
    return [value for field, value in _fields(data) if number == field]


def _message(data, number):
    values = _values(data, number)
    if len(values) != 1 or not isinstance(values[0], memoryview):
        raise ValueError("expected one declared message in ONNX metadata")
    return values[0]


def _tensor_shape(info):
    # ValueInfoProto.type -> TypeProto.tensor_type -> Tensor.shape.
    tensor = _message(_message(info, 2), 1)
    if _values(tensor, 1) != [1]:  # ONNX FLOAT
        raise ValueError("metric depth ONNX input and output must both be float32")
    dimensions = []
    for field, dim in _fields(_message(tensor, 2)):
        if field == 1:
            if not isinstance(dim, memoryview):
                raise ValueError("invalid ONNX tensor shape")
            size = _values(dim, 1)
            if len(size) != 1 or type(size[0]) is not int or _values(dim, 2):
                raise ValueError("metric depth ONNX requires fixed tensor dimensions")
            dimensions.append(size[0])
    return tuple(dimensions)


def check_onnx_contract(weights, input_size):
    model = memoryview(weights)
    _inspect_tensors(model)
    graph = _message(model, 7)
    width, height = input_size
    for field, label, expected in ((11, "input", (1, 3, height, width)),
                                   (12, "output", (1, 1, height, width))):
        if _tensor_shape(_message(graph, field)) != expected:
            raise ValueError(f"metric depth ONNX {label} shape must be {expected}")
