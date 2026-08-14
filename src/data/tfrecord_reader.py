"""Hand-rolled TFRecord + protobuf tf.train.Example parser.

Reads the Next Day Wildfire Spread dataset's TFRecord shards directly,
without a TensorFlow dependency. Only the wire-format subset actually used
by tf.train.Example is implemented (varint tags, packed FloatList/Int64List,
unpacked BytesList) -- this is not a general protobuf parser.
"""

import gzip
import struct

import numpy as np


def _read_varint(buf, pos):
    result = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            break
        shift += 7
    return result, pos


def _read_tag(buf, pos):
    tag, pos = _read_varint(buf, pos)
    return tag >> 3, tag & 0x7, pos


def _read_length_delimited(buf, pos):
    length, pos = _read_varint(buf, pos)
    payload = buf[pos:pos + length]
    return payload, pos + length


def _parse_float_list(buf):
    pos, n = 0, len(buf)
    values = np.array([], dtype=np.float32)
    while pos < n:
        field_number, wire_type, pos = _read_tag(buf, pos)
        payload, pos = _read_length_delimited(buf, pos)
        if field_number == 1:
            values = np.frombuffer(payload, dtype="<f4")
    return values


def _parse_int64_list(buf):
    pos, n = 0, len(buf)
    values = np.array([], dtype=np.int64)
    while pos < n:
        field_number, wire_type, pos = _read_tag(buf, pos)
        payload, pos = _read_length_delimited(buf, pos)
        if field_number == 1:
            out, ppos, plen = [], 0, len(payload)
            while ppos < plen:
                v, ppos = _read_varint(payload, ppos)
                out.append(v)
            values = np.array(out, dtype=np.int64)
    return values


def _parse_bytes_list(buf):
    pos, n = 0, len(buf)
    values = []
    while pos < n:
        field_number, wire_type, pos = _read_tag(buf, pos)
        payload, pos = _read_length_delimited(buf, pos)
        if field_number == 1:
            values.append(payload)
    return values


def _parse_feature(buf):
    """tf.train.Feature: a oneof of bytes_list / float_list / int64_list."""
    pos, n = 0, len(buf)
    while pos < n:
        field_number, wire_type, pos = _read_tag(buf, pos)
        payload, pos = _read_length_delimited(buf, pos)
        if field_number == 1:
            return _parse_bytes_list(payload)
        elif field_number == 2:
            return _parse_float_list(payload)
        elif field_number == 3:
            return _parse_int64_list(payload)
    return np.array([])


def _parse_map_entry(buf):
    """tf.train.Features.feature map entry: {key: string, value: Feature}."""
    pos, n = 0, len(buf)
    key, value = None, None
    while pos < n:
        field_number, wire_type, pos = _read_tag(buf, pos)
        payload, pos = _read_length_delimited(buf, pos)
        if field_number == 1:
            key = payload.decode("utf-8")
        elif field_number == 2:
            value = _parse_feature(payload)
    return key, value


def _parse_features(buf):
    pos, n = 0, len(buf)
    feature_map = {}
    while pos < n:
        field_number, wire_type, pos = _read_tag(buf, pos)
        payload, pos = _read_length_delimited(buf, pos)
        if field_number == 1:
            key, value = _parse_map_entry(payload)
            feature_map[key] = value
    return feature_map


def parse_example(buf):
    """Parses a serialized tf.train.Example into {feature_name: np.ndarray}."""
    pos, n = 0, len(buf)
    while pos < n:
        field_number, wire_type, pos = _read_tag(buf, pos)
        payload, pos = _read_length_delimited(buf, pos)
        if field_number == 1:
            return _parse_features(payload)
    return {}


def _is_gzip(path):
    with open(path, "rb") as f:
        return f.read(2) == b"\x1f\x8b"


def read_tfrecord(path):
    """Yields serialized tf.train.Example byte strings from a TFRecord file."""
    opener = gzip.open if _is_gzip(path) else open
    with opener(path, "rb") as f:
        data = f.read()

    pos, n = 0, len(data)
    while pos < n:
        length = struct.unpack("<Q", data[pos:pos + 8])[0]
        pos += 8 + 4  # length + masked_crc32_of_length (unchecked)
        record = data[pos:pos + length]
        pos += length + 4  # data + masked_crc32_of_data (unchecked)
        yield record


def iterate_examples(path):
    """Yields {feature_name: np.ndarray} dicts for every Example in a shard."""
    for raw in read_tfrecord(path):
        yield parse_example(raw)
