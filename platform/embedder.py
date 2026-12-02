# -*- coding: utf-8 -*-
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd. All rights reserved.

"""OpenAI-compatible embeddings for a user-supplied model profile."""
import math

def parse_vectors(payload, count):
    rows = payload["data"]
    if not isinstance(rows, list) or len(rows) != count:
        raise ValueError("向量返回数量与输入数量不一致")
    indexed = {}
    dimensions = None
    for position, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError("向量返回格式有误")
        index = row.get("index", position)
        vector = row.get("embedding")
        if (type(index) is not int or not 0 <= index < count or index in indexed
                or not valid_vector(vector, dimensions)):
            raise ValueError("向量索引、维数或数值格式有误")
        indexed[index] = vector
        dimensions = len(vector)
    return [indexed[index] for index in range(count)]


def valid_vector(vector, dimensions=None):
    return (
        isinstance(vector, list) and bool(vector)
        and (dimensions is None or len(vector) == dimensions)
        and all(type(value) in {int, float} and math.isfinite(value) for value in vector)
    )


def request_vectors(client, profile, texts):
    from model_profiles import post_embeddings

    response = post_embeddings(client, profile, texts)
    response.raise_for_status()
    return parse_vectors(response.json(), len(texts))


class ProfileEmbedder:
    def __init__(self, client, profile):
        self.client = client
        self.profile = profile
        self.last_error = None
        self.dimensions = None

    def __call__(self, texts):
        import httpx

        try:
            vectors = request_vectors(self.client, self.profile, texts)
            dimensions = len(vectors[0])
            if self.dimensions is not None and dimensions != self.dimensions:
                self.last_error = "同一次检索收到不同维数的向量"
                return None
            self.dimensions = dimensions
            return vectors
        except httpx.HTTPStatusError as exc:
            self.last_error = f"向量服务返回 HTTP {exc.response.status_code}"
        except (httpx.HTTPError, KeyError, TypeError, ValueError, OverflowError):
            self.last_error = "无法连接向量服务或读取有效向量"
        return None
