# SPDX-License-Identifier: Apache-2.0
import os
from ipaddress import ip_address


def gethostip() -> str:
    return os.environ.get("AREAL_WORKER_IP", "127.0.0.1")


def format_host_for_url(host: str) -> str:
    if host.startswith("[") and host.endswith("]"):
        return host
    if ":" in host:
        return f"[{host}]"
    return host


def format_hostport(host: str, port: int) -> str:
    return f"{format_host_for_url(host)}:{port}"


def split_hostport(addr: str) -> tuple[str, int]:
    if addr.startswith("["):
        end = addr.find("]")
        if end == -1:
            raise ValueError(f"Invalid bracketed address: {addr}")
        host = addr[1:end]
        rest = addr[end + 1 :]
        if not rest.startswith(":"):
            raise ValueError(f"Invalid bracketed address: {addr}")
        host_for_validate = host.split("%", 1)[0]
        try:
            ip_address(host_for_validate)
        except ValueError as e:
            raise ValueError(f"Invalid bracketed address: {addr}") from e
        return host, int(rest[1:])

    if addr.count(":") == 1:
        host, port_s = addr.split(":", 1)
        return host, int(port_s)

    host, port_s = addr.rsplit(":", 1)
    host_for_validate = host.split("%", 1)[0]
    try:
        ip_address(host_for_validate)
    except ValueError as e:
        raise ValueError(f"Invalid host:port address: {addr}") from e
    return host, int(port_s)
