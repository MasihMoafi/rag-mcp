"""Resolve and validate explicit file or directory scopes before indexing."""

from __future__ import annotations

from dataclasses import dataclass
from fnmatch import fnmatch
from functools import lru_cache
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any, cast

from rag import tracing
from rag.formats import INDEXABLE_EXTENSIONS

workspace_root = Path(
    os.environ.get("RAG_MCP_WORKSPACE_ROOT") or os.getcwd()
).expanduser().resolve()

_INDEXABLE_EXTENSIONS = set(INDEXABLE_EXTENSIONS)
_UNSAFE_PATH_COMPONENTS = {"node_modules", ".git", ".venv", "venv", "dist", "build", "target", "__pycache__", "rag_db_v2"}
_INDEX_EXCLUDED_PATH_COMPONENTS = {".ipynb_checkpoints", "migrations", "rag_db_v2"}
_INDEX_EXCLUDED_FILE_PATTERNS = ("test_*.py", "*_test.py", "*__pycache__*", "*.pyc")
_DEFAULT_MAX_INDEXED_FILES = 5_000
_DEFAULT_INDEX_MAX_DEPTH = 12
_DEFAULT_MAX_DEPTH = 20
_DEFAULT_MAX_TOKENS = 2_000_000
_PDF_TOKENS_PER_PAGE = 1_000


@dataclass(frozen=True)
class ScopeManifest:
    files: tuple[str, ...]
    watched_paths: tuple[tuple[str, int, int, bool], ...]
    ignored: tuple[tuple[str, frozenset[str]], ...]

    def is_current(self) -> bool:
        for path, mtime_ns, size, is_file in self.watched_paths:
            try:
                stat = Path(path).stat()
            except OSError:
                return False
            if stat.st_mtime_ns != mtime_ns:
                return False
            if is_file and stat.st_size != size:
                return False
        global_ignore = _global_git_exclude(self.ignored[0][0]) if self.ignored else ''
        if any(_git_ignored_set(directory, global_ignore) != names for directory, names in self.ignored):
            return False
        return True


_validated_scope_cache: dict[tuple[Any, ...], ScopeManifest] = {}


def normalize_path(path: str) -> str:
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = workspace_root / candidate
    is_link = any(part.is_symlink() for part in (candidate, *candidate.parents))
    candidate = candidate.resolve()
    configured = os.environ.get('RAG_MCP_ALLOWED_ROOTS', '')
    if configured:
        roots = [Path(root).expanduser().resolve() for root in configured.split(os.pathsep) if root.strip()]
        if not roots or not any(candidate.is_relative_to(root) for root in roots):
            raise ValueError('Path is outside the configured allowed roots.')
    if is_link:
        raise ValueError('Symbolic links are not allowed as a document scope.')
    return str(candidate)


def _estimated_tokens(path: Path, size: int) -> int:
    """Estimate a file's text, counting a PDF by pages because its bytes are mostly images and fonts."""
    if path.suffix.lower() == '.pdf':
        try:
            import pymupdf
            with pymupdf.open(path) as document:
                return len(document) * _PDF_TOKENS_PER_PAGE
        except (ImportError, OSError, RuntimeError, ValueError):
            return size // 4 + 1  # An unreadable PDF keeps the cautious byte estimate.
    return size // 4 + 1


def _configured_limit(name: str, default: int) -> int:
    """Read a positive RAG scan limit, falling back to its safe default."""
    try:
        value = int(os.environ.get(name, default))
    except ValueError:
        return default
    return value if value > 0 else default


def _matches_excluded_file(path: Path) -> bool:
    return any(
        fnmatch(str(path), pattern) or fnmatch(path.name, pattern)
        for pattern in _INDEX_EXCLUDED_FILE_PATTERNS
    )


def _global_git_exclude(directory: str) -> str:
    """Resolve Git's configured global exclude once per scope check."""
    try:
        result = subprocess.run(
            ['git', '-C', directory, 'config', '--path', '--get', 'core.excludesFile'],
            capture_output=True, check=False, text=True, timeout=30,
        )
        if result.returncode == 0 and result.stdout.strip():
            path = Path(result.stdout.strip()).expanduser()
            return str(path if path.is_absolute() else Path(directory) / path)
    except (OSError, subprocess.SubprocessError):
        pass
    return str(Path(os.environ.get('XDG_CONFIG_HOME') or Path.home() / '.config') / 'git' / 'ignore')


class _NotGitRepository(Exception):
    pass


def _is_git_repository_marker(marker: Path) -> bool:
    if marker.is_dir():
        return (marker / 'HEAD').is_file()
    try:
        return marker.is_file() and marker.read_text(encoding='utf-8').startswith('gitdir:')
    except (OSError, UnicodeError):
        return False


def _git_ignored_set(directory: str, global_ignore: str = '') -> frozenset[str]:
    if shutil.which('git') is None:
        path = Path(directory)
        for parent in (path, *path.parents):
            if _is_git_repository_marker(parent / '.git'):
                raise ValueError('Cannot check ignore rules; install git so .gitignore rules are honoured.')
        return frozenset()
    path = Path(directory)
    signatures: list[tuple[str, int, int]] = []
    if global_ignore:
        try:
            stat = Path(global_ignore).stat()
            signatures.append((global_ignore, stat.st_mtime_ns, stat.st_size))
        except OSError:
            signatures.append((global_ignore, 0, 0))
    for parent in (path, *path.parents):
        candidates = [parent / '.gitignore']
        git_dir = parent / '.git'
        if git_dir.is_file():
            try:
                line = git_dir.read_text(encoding='utf-8').strip()
                if line.startswith('gitdir:'):
                    git_dir = (parent / line[7:].strip()).resolve()
            except OSError:
                pass
        candidates.append(git_dir / 'index')
        common_dir = git_dir / 'commondir'
        try:
            git_dir = (git_dir / common_dir.read_text(encoding='utf-8').strip()).resolve()
        except OSError:
            pass
        candidates.append(git_dir / 'info' / 'exclude')
        for candidate in candidates:
            try:
                stat = candidate.stat()
                signatures.append((str(candidate), stat.st_mtime_ns, stat.st_size))
            except OSError:
                signatures.append((str(candidate), 0, 0))
    try:
        listing_mtime = path.stat().st_mtime_ns
    except OSError:
        listing_mtime = 0
    try:
        return _cached_git_ignored_set(directory, listing_mtime, tuple(signatures))
    except _NotGitRepository:
        return frozenset()


@lru_cache(maxsize=4096)
def _cached_git_ignored_set(directory: str, listing_mtime: int,
                            signatures: tuple[tuple[str, int, int], ...]) -> frozenset[str]:
    """Names git ignores in one directory, empty outside a work tree."""
    try:
        listing = os.listdir(directory)
    except OSError as error:
        raise ValueError('Cannot check Git ignore rules.') from error
    if not listing:
        return frozenset()
    try:
        completed = subprocess.run(
            ["git", "-C", directory, "check-ignore", "--stdin", "-z"],
            input="\0".join(listing),
            capture_output=True,
            text=True,
            timeout=30,
        )
    except FileNotFoundError:
        raise ValueError('Cannot check ignore rules; install git so .gitignore rules are honoured.') from None
    except (OSError, subprocess.SubprocessError) as error:
        raise ValueError('Cannot check Git ignore rules.') from error
    # 0 = something ignored, 1 = nothing ignored.
    if completed.returncode not in (0, 1):
        if 'not a git repository' in completed.stderr.lower():
            raise _NotGitRepository()
        raise ValueError('Cannot check Git ignore rules.')
    return frozenset(name for name in completed.stdout.split("\0") if name)


def _is_git_ignored(candidate: Path, global_ignore: str = '') -> bool:
    """Whether git ignores this file, so ignored data cannot consume the budget."""
    return candidate.name in _git_ignored_set(str(candidate.parent), global_ignore)


def allowed_extensions(extensions: list[str] | None) -> frozenset[str]:
    if extensions is None:
        return frozenset(_INDEXABLE_EXTENSIONS)
    if not isinstance(cast(object, extensions), list) or not extensions:
        raise ValueError("extensions must be a non-empty list when supplied")
    allowed: set[str] = set()
    for value in extensions:
        if not isinstance(cast(object, value), str) or not value.strip():
            raise ValueError("each extension must be a non-empty string")
        extension = value.strip().lower()
        if not extension.startswith("."):
            extension = f".{extension}"
        if extension not in _INDEXABLE_EXTENSIONS:
            raise ValueError(f"Unsupported document extension: {extension}")
        allowed.add(extension)
    return frozenset(allowed)


@tracing.traced('scope.discovery')
def validate_scope(path: Path, extensions: list[str] | None = None, *, workspace_store: bool = False) -> ScopeManifest | None:
    """Validate a scope and retain its safe file manifest for reuse."""
    allowed = allowed_extensions(extensions)
    if not path.exists():
        raise ValueError(f"Path does not exist: {path}")
    if not workspace_store and path.is_dir() and any(part in _UNSAFE_PATH_COMPONENTS for part in path.parts):
        raise ValueError(
            "RAG will not scan dependency or build folders such as node_modules. "
            "Choose the project source folder instead."
        )
    try:
        components = path.relative_to(workspace_root).parts
    except ValueError:
        components = path.parts[1:]
    if not workspace_store and any(part.startswith('.') for part in components):
        raise ValueError('The selected path is excluded from indexing.')
    global_ignore = '' if workspace_store else _global_git_exclude(str(path.parent if path.is_file() else path))
    if not workspace_store and shutil.which('git') is None:
        _git_ignored_set(str(path.parent if path.is_file() else path))
    if path.is_file():
        extension = path.suffix.lower()
        if extension not in _INDEXABLE_EXTENSIONS:
            raise ValueError(f"Unsupported document extension: {extension or '(none)'}")
        if extension not in allowed:
            raise ValueError(f"The selected file does not match the requested extensions: {extension}")
        try:
            components = path.relative_to(workspace_root).parts
        except ValueError:
            components = path.parts[1:]
        if (path.is_symlink() or any(part.startswith('.') for part in components)
                or _is_git_ignored(path, global_ignore)):
            raise ValueError('The selected file is excluded from indexing.')
        max_tokens = _configured_limit('RAG_MCP_MAX_TOKENS', _DEFAULT_MAX_TOKENS)
        if _estimated_tokens(path, path.stat().st_size) > max_tokens:
            raise ValueError(f'RAG scan exceeds the configured {max_tokens:,}-token limit.')
        return None

    max_depth = _configured_limit("RAG_MCP_MAX_DEPTH", _DEFAULT_MAX_DEPTH)
    max_tokens = _configured_limit("RAG_MCP_MAX_TOKENS", _DEFAULT_MAX_TOKENS)
    max_files = _configured_limit("RAG_MCP_MAX_FILES", _DEFAULT_MAX_INDEXED_FILES)
    index_max_depth = _configured_limit("RAG_MCP_INDEX_MAX_DEPTH", _DEFAULT_INDEX_MAX_DEPTH)
    cache_key = (str(path), tuple(sorted(allowed)), max_depth, max_tokens, max_files, index_max_depth, workspace_store)
    cached = _validated_scope_cache.get(cache_key)
    if cached is not None and cached.is_current():
        return cached

    estimated_tokens = 0
    indexed_files: list[str] = []
    noise_files: list[tuple[str, int]] = []
    has_non_noise = False
    watched_paths: dict[str, tuple[int, int, bool]] = {}
    def fail_scan(error: OSError) -> None:
        raise error

    for current, dirs, files in os.walk(path, onerror=fail_scan):
        current_path = Path(current)
        current_stat = current_path.stat()
        watched_paths[str(current_path)] = (current_stat.st_mtime_ns, 0, False)
        depth = len(current_path.relative_to(path).parts)
        # Sorted names give the same file order on every scan and filesystem.
        dirs[:] = [
            directory
            for directory in sorted(dirs)
            if directory not in _UNSAFE_PATH_COMPONENTS and not directory.startswith(".")
            and not (current_path / directory).is_symlink()
        ]
        if depth >= max_depth and dirs:
            raise ValueError(
                f"RAG scan exceeds the configured {max_depth}-folder depth limit. "
                "Choose a narrower folder or raise RAG_MCP_MAX_DEPTH deliberately."
            )
        for name in sorted(files):
            candidate = current_path / name
            if candidate.is_symlink():
                continue
            if candidate.suffix.lower() not in _INDEXABLE_EXTENSIONS:
                continue
            candidate_stat = candidate.stat()
            watched_paths[str(candidate)] = (
                candidate_stat.st_mtime_ns,
                candidate_stat.st_size,
                True,
            )
            # Every filter below decides a file will never be indexed, so applying
            # them before the budget keeps ignored data out of the token count.
            # Counting first made a repository with a large ignored data directory
            # unscannable even though its tracked sources fit comfortably.
            if depth > index_max_depth:
                continue
            relative_parts = candidate.relative_to(path).parts
            if (
                name.startswith(".")
                or any(part in _INDEX_EXCLUDED_PATH_COMPONENTS for part in relative_parts[:-1])
            ):
                continue
            if not workspace_store and _is_git_ignored(candidate, global_ignore):
                continue
            if _matches_excluded_file(Path(name) if workspace_store else candidate):
                if candidate.suffix.lower() in allowed:
                    noise_files.append((str(candidate), candidate_stat.st_size))
                continue
            has_non_noise = True
            if candidate.suffix.lower() not in allowed:
                continue
            estimated_tokens += _estimated_tokens(candidate, candidate_stat.st_size)
            if estimated_tokens > max_tokens:
                raise ValueError(
                    f"RAG scan exceeds the configured {max_tokens:,}-token limit. "
                    "Retry with doc_path set to the canonical file or a smaller folder. "
                    "Raise RAG_MCP_MAX_TOKENS only when the broader corpus is deliberate."
                )
            if len(indexed_files) >= max_files:
                raise ValueError(
                    f"Folder exceeds the {max_files}-document limit; select a smaller folder."
                )
            indexed_files.append(str(candidate))

    if not has_non_noise:
        for candidate, size in noise_files:
            estimated_tokens += size // 4 + 1
            if estimated_tokens > max_tokens:
                raise ValueError(f'RAG scan exceeds the configured {max_tokens:,}-token limit.')
            if len(indexed_files) >= max_files:
                raise ValueError(f'Folder exceeds the {max_files}-document limit; select a smaller folder.')
            indexed_files.append(candidate)

    manifest = ScopeManifest(
        files=tuple(indexed_files),
        watched_paths=tuple(
            (path_string, mtime_ns, size, is_file)
            for path_string, (mtime_ns, size, is_file) in watched_paths.items()
        ),
        ignored=tuple((name, _git_ignored_set(name, global_ignore)) for name, (_, _, is_file) in watched_paths.items() if not is_file and not workspace_store),
    )
    _validated_scope_cache[cache_key] = manifest
    return manifest
