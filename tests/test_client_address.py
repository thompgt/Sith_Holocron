"""Tests for working out whose rate limit a request counts against."""

import pytest

from src.api.client_address import client_address, parse_trusted_proxies

TRUSTED = parse_trusted_proxies("10.0.0.0/8, 2001:db8:ffff::/48")


@pytest.mark.parametrize(
    ("peer", "forwarded_for", "expected"),
    [
        ("203.0.113.1", [], "203.0.113.1"),
        ("203.0.113.1", ["1.1.1.1"], "203.0.113.1"),
        ("10.0.0.1", [], "10.0.0.1"),
        ("10.0.0.1", ["203.0.113.1"], "203.0.113.1"),
        ("10.0.0.1", ["1.1.1.1, 203.0.113.1"], "203.0.113.1"),
        ("10.0.0.1", ["1.1.1.1, 203.0.113.1, 10.0.0.2"], "203.0.113.1"),
        ("10.0.0.1", ["1.1.1.1", "203.0.113.1"], "203.0.113.1"),
        ("10.0.0.1", ["10.0.0.3, 10.0.0.2"], "10.0.0.3"),
        ("10.0.0.1", ["1.1.1.1, nonsense"], "10.0.0.1"),
        ("10.0.0.1", ["203.0.113.1:4711"], "203.0.113.1"),
        ("10.0.0.1", ["[2001:db8::7]:4711"], "2001:db8::7"),
        ("::ffff:10.0.0.1", ["203.0.113.1"], "203.0.113.1"),
        ("2001:db8:ffff::1", ["2001:db8::7"], "2001:db8::7"),
        ("testclient", ["1.1.1.1"], "testclient"),
        (None, ["1.1.1.1"], "unknown"),
    ],
    ids=[
        "direct", "untrusted-peer", "trusted-without-header", "one-proxy", "spoofed-prefix",
        "two-proxies", "repeated-header", "only-proxies", "unreadable", "port", "ipv6-port",
        "mapped-ipv4", "ipv6", "not-an-address", "no-peer",
    ],
)
def test_client_address(peer, forwarded_for, expected):
    assert client_address(peer, forwarded_for, TRUSTED) == expected


def test_nothing_is_trusted_by_default():
    assert parse_trusted_proxies("") == ()
    assert client_address("10.0.0.1", ["203.0.113.1"], ()) == "10.0.0.1"


@pytest.mark.parametrize("raw", ["*", "proxy.internal", "10.0.0.0/99"])
def test_a_bad_setting_is_an_error(raw):
    with pytest.raises(ValueError):
        parse_trusted_proxies(raw)
