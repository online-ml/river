from __future__ import annotations

import pytest

from river import stream


def test_twitter_live_stream_deprecation() -> None:
    with pytest.warns(DeprecationWarning, match="TwitterLiveStream"):
        client = stream.TwitterLiveStream(
            rules=["example"],
            bearer_token="test-token",
        )

    assert client.rules == ["example"]
    assert client.bearer_token == "test-token"
