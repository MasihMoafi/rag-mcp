"""Check FastEmbed's download transports without changing the process environment."""

import os
from importlib.util import find_spec
from urllib.request import getproxies


class FastEmbedProxyError(RuntimeError):
    """A user-facing proxy diagnostic that contains no proxy URL or credentials."""


def unsupported_download_proxy() -> str | None:
    """Return the proxy variable that the model downloader cannot use."""
    proxies = getproxies()
    if '*' in (host.strip() for host in proxies.get('no', '').split(',')):
        return None
    for key in ('https', 'http', 'all'):
        value = proxies.get(key, '')
        if '://' not in value:  # HTTPX and Requests default a bare host:port to HTTP.
            continue
        scheme = value.partition('://')[0].lower()
        if scheme in {'http', 'https'}:
            continue
        # FastEmbed uses HTTPX for the Hub and Requests for the archive fallback.
        if scheme in {'socks', 'socks5', 'socks5h'} and find_spec('socksio') and find_spec('socks'):
            continue
        return f'{key.upper()}_PROXY'
    return None


def normalized_download_environment() -> dict[str, str] | None:
    """Translate the common SOCKS alias only in a downloader child environment.

    Resolve destination names at the proxy, matching socks5h and avoiding local
    DNS requests. Preserve credentials, exclusions and every unrelated variable.
    """
    environment = os.environ.copy()
    uses_socks = False
    for name in ('http_proxy', 'https_proxy', 'all_proxy',
                 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY'):
        value = environment.get(name, '')
        scheme, separator, address = value.partition('://')
        if separator and scheme.lower() in {'socks', 'socks5', 'socks5h'}:
            uses_socks = True
            if scheme.lower() == 'socks':
                environment[name] = 'socks5h://' + address
    if uses_socks:
        # Older Xet transports cannot use SOCKS. Keep downloads on HTTP clients.
        environment['HF_HUB_DISABLE_XET'] = '1'
        return environment
    return None
