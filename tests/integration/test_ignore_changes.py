import subprocess

import pytest

from rag import workspace_import
from rag import scope as document_scope
from rag.workspaces import WorkspaceStore


def test_ignore_changes_take_effect_in_a_running_server(tmp_path):
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)
    document = tmp_path / 'document.md'
    document.write_text('A searchable document.\n')
    rules = tmp_path / '.gitignore'
    rules.write_text('other.md\n')
    assert str(document) in document_scope.validate_scope(tmp_path).files
    rules.write_text('document.md\n')
    assert str(document) not in document_scope.validate_scope(tmp_path).files
    rules.write_text('other.md\n')
    assert str(document) in document_scope.validate_scope(tmp_path).files


def test_warm_scan_reuses_ignore_decisions(tmp_path, monkeypatch):
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)
    (tmp_path / 'document.md').write_text('content')
    real_run = subprocess.run
    calls = []

    def run(*args, **kwargs):
        if 'check-ignore' in args[0]:
            calls.append(args[0])
        return real_run(*args, **kwargs)

    monkeypatch.setattr(subprocess, 'run', run)
    document_scope.validate_scope(tmp_path)
    first = len(calls)
    document_scope.validate_scope(tmp_path)
    assert first > 0
    assert len(calls) == first
    (tmp_path / '.gitignore').write_text('document.md\n')
    assert str(tmp_path / 'document.md') not in document_scope.validate_scope(tmp_path).files


def test_git_info_exclude_changes_are_seen(tmp_path):
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)
    document = tmp_path / 'document.md'
    document.write_text('content')
    exclude = tmp_path / '.git' / 'info' / 'exclude'
    assert str(document) in document_scope.validate_scope(tmp_path).files
    exclude.write_text('document.md\n')
    assert str(document) not in document_scope.validate_scope(tmp_path).files
    exclude.write_text('other.md\n')
    assert str(document) in document_scope.validate_scope(tmp_path).files


def test_configured_global_exclude_changes_are_seen(tmp_path):
    folder = tmp_path / 'repo'
    folder.mkdir()
    subprocess.run(['git', 'init', '-q', str(folder)], check=True)
    document = folder / 'document.md'
    document.write_text('content')
    exclude = tmp_path / 'global-ignore'
    exclude.write_text('other.md\n')
    subprocess.run(['git', '-C', str(folder), 'config', 'core.excludesFile', str(exclude)], check=True)
    assert str(document) in document_scope.validate_scope(folder).files
    exclude.write_text('document.md\n')
    assert str(document) not in document_scope.validate_scope(folder).files
    exclude.write_text('other.md\n')
    assert str(document) in document_scope.validate_scope(folder).files


def test_git_worktree_uses_common_info_exclude(tmp_path):
    repo = tmp_path / 'repo'
    repo.mkdir()
    subprocess.run(['git', 'init', '-q', str(repo)], check=True)
    subprocess.run(['git', '-C', str(repo), 'config', 'user.email', 'test@example.test'], check=True)
    subprocess.run(['git', '-C', str(repo), 'config', 'user.name', 'Test'], check=True)
    subprocess.run(['git', '-C', str(repo), 'commit', '-q', '--allow-empty', '-m', 'initial'], check=True)
    folder = tmp_path / 'worktree'
    subprocess.run(['git', '-C', str(repo), 'worktree', 'add', '-q', '-b', 'test', str(folder)], check=True)
    document = folder / 'document.md'
    document.write_text('content')
    exclude = repo / '.git' / 'info' / 'exclude'
    assert str(document) in document_scope.validate_scope(folder).files
    exclude.write_text('document.md\n')
    assert str(document) not in document_scope.validate_scope(folder).files
    exclude.write_text('other.md\n')
    assert str(document) in document_scope.validate_scope(folder).files


def test_import_rechecks_ignore_rules_before_publish(tmp_path, monkeypatch):
    folder = tmp_path / 'corpus'
    folder.mkdir()
    subprocess.run(['git', 'init', '-q', str(folder)], check=True)
    (folder / 'document.md').write_text('content')
    (folder / '.gitignore').write_text('other.md\n')
    store = WorkspaceStore(tmp_path / 'store')
    extract = workspace_import.extract_content

    def change_rules(path):
        content = extract(path)
        (folder / '.gitignore').write_text('document.md\n')
        return content

    monkeypatch.setattr(workspace_import, 'extract_content', change_rules)
    with pytest.raises(ValueError, match='changed during import'):
        workspace_import.import_workspace_sources(store, 'book', folder)
    assert not (store.root / 'book' / 'manifest.json').exists()


def test_index_changes_invalidate_cached_ignore_decision(tmp_path):
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)
    doc = tmp_path / 'document.md'
    doc.write_text('content')
    subprocess.run(['git', '-C', str(tmp_path), 'add', 'document.md'], check=True)
    (tmp_path / '.gitignore').write_text('document.md\n')
    assert str(doc) in document_scope.validate_scope(tmp_path).files
    subprocess.run(['git', '-C', str(tmp_path), 'rm', '--cached', '-q', 'document.md'], check=True)
    assert str(doc) not in document_scope.validate_scope(tmp_path).files


def test_failed_git_check_is_not_cached_or_treated_as_unignored(tmp_path, monkeypatch):
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)
    (tmp_path / 'document.md').write_text('content')
    (tmp_path / '.gitignore').write_text('document.md\n')
    real_run = subprocess.run
    failed = False
    def run(*args, **kwargs):
        nonlocal failed
        if 'check-ignore' in args[0] and not failed:
            failed = True
            raise OSError('git unavailable')
        return real_run(*args, **kwargs)
    monkeypatch.setattr(subprocess, 'run', run)
    with pytest.raises(ValueError, match='ignore'):
        document_scope.validate_scope(tmp_path)
    assert str(tmp_path / 'document.md') not in document_scope.validate_scope(tmp_path).files


def test_scope_without_git_and_outside_repository(tmp_path, monkeypatch):
    document = tmp_path / 'document.md'
    document.write_text('content')
    assert str(document) in document_scope.validate_scope(tmp_path).files
    monkeypatch.setenv('PATH', str(tmp_path / 'empty-bin'))
    assert str(document) in document_scope.validate_scope(tmp_path).files
    assert document_scope.validate_scope(document) is None


def test_scope_without_git_inside_repository(tmp_path, monkeypatch):
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)
    document = tmp_path / 'document.md'
    document.write_text('content')
    (tmp_path / '.gitignore').write_text('document.md\n')
    assert str(document) not in document_scope.validate_scope(tmp_path).files
    monkeypatch.setenv('PATH', str(tmp_path / 'empty-bin'))
    for scope in (tmp_path, document):
        with pytest.raises(ValueError, match='install git so .gitignore rules are honoured'):
            document_scope.validate_scope(scope)


def test_scope_without_git_inside_linked_worktree(tmp_path, monkeypatch):
    (tmp_path / '.git').write_text('gitdir: /elsewhere/worktree\n')
    nested = tmp_path / 'nested'
    nested.mkdir()
    monkeypatch.setenv('PATH', str(tmp_path / 'empty-bin'))
    with pytest.raises(ValueError, match='install git so .gitignore rules are honoured'):
        document_scope.validate_scope(nested)


def test_scope_without_git_fails_closed_on_git_directory_marker(tmp_path, monkeypatch):
    (tmp_path / '.git').mkdir()
    (tmp_path / '.git' / 'HEAD').write_text('ref: refs/heads/main\n')  # a real repository
    (tmp_path / 'secret.md').write_text('secret')
    monkeypatch.setenv('PATH', str(tmp_path / 'empty-bin'))
    with pytest.raises(ValueError, match='install git so .gitignore rules are honoured'):
        document_scope.validate_scope(tmp_path)
