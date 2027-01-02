"""Which address a request is rate limited by.

Behind a proxy the TCP peer is the proxy, so keying on it puts every visitor in
one bucket. The proxy names the visitor in ``X-Forwarded-For``, but anyone can
send that header, so it is read only when the peer is a proxy the operator
listed in ``HOLOCRON_TRUSTED_PROXIES``. By default none is.
"""

import ipaddress
import re
from collections.abc import Iterable

Network = ipaddress.IPv4Network | ipaddress.IPv6Network
Address = ipaddress.IPv4Address | ipaddress.IPv6Address

#: "203.0.113.7:51234" or "[2001:db8::1]:51234", as some proxies write it.
_WITH_PORT = re.compile(r"^(?:\[([^\]]+)\](?::\d+)?|([^:]+):\d+)$")


def parse_trusted_proxies(raw: str) -> tuple[Network, ...]:
    """Comma-separated addresses or CIDR ranges. Raises ValueError on anything else.

    A typo must stop startup: skipping it would put every visitor back in one
    bucket without saying so. ``*`` is refused because it would let any client
    choose its own address.
    """
    return tuple(
        ipaddress.ip_network(entry.strip(), strict=False)
        for entry in raw.split(",")
        if entry.strip()
    )


def _parse_address(raw: str) -> Address | None:
    raw = raw.strip()
    if match := _WITH_PORT.match(raw):
        raw = match.group(1) or match.group(2)
    try:
        address = ipaddress.ip_address(raw)
    except ValueError:
        return None
    # ::ffff:203.0.113.7 and 203.0.113.7 are the same visitor.
    return getattr(address, "ipv4_mapped", None) or address


def client_address(
    peer: str | None, forwarded_for: Iterable[str], trusted: tuple[Network, ...]
) -> str:
    """The visitor's address, given the TCP peer and any X-Forwarded-For headers.

    Each proxy appends the address it was called from, so the list is read from
    the right, past trusted proxies, to the first address that is not one.
    Everything left of that was supplied by the visitor and is ignored.
    """
    current = _parse_address(peer or "")
    if current is None:
        return peer or "unknown"

    hops = [hop for header in forwarded_for for hop in header.split(",")]
    while hops and any(current in network for network in trusted):
        previous = _parse_address(hops.pop())
        if previous is None:
            # Unreadable, so nothing further left can be believed either.
            break
        current = previous
    return str(current)
