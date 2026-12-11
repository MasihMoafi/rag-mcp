"""Check FastEmbed's download transports without changing the process environment."""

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
        if scheme in {'socks5', 'socks5h'} and find_spec('socksio') and find_spec('socks'):
            continue
        return f'{key.upper()}_PROXY'
    return None
