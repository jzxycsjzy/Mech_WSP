"""Opt-in project-local Copilot configuration for isolated editing sessions."""
import hashlib
import json
import os
from pathlib import Path
import stat


def client_storage_options(workspace):
    source = os.environ.get('LRP_COPILOT_CONFIG_SOURCE')
    if source is None:
        return {}
    root = Path(os.environ['LRP_PROJECT_ROOT']).resolve()
    source, workspace = Path(source).resolve(), Path(workspace).resolve()
    if not source.is_relative_to(root) or not workspace.is_relative_to(root):
        raise ValueError('Copilot configuration and workspace must stay inside the project')
    key = hashlib.sha256(str(workspace).encode()).hexdigest()
    directory = root
    for part in ('temp', 'copilot_sdk', key):
        directory = directory/part
        if directory.is_symlink():
            raise ValueError('Copilot storage cannot use symlink ancestors')
        directory.mkdir(mode=0o700, exist_ok=True)
        if not directory.resolve().is_relative_to(root) or not directory.is_dir():
            raise ValueError('Copilot storage escaped the project')
    destination = directory/'config.json'
    if destination.is_symlink():
        raise ValueError('Copilot config cannot be a symlink')
    flags = getattr(os, 'O_NOFOLLOW', 0)
    try:
        descriptor = os.open(destination, os.O_CREAT | os.O_EXCL | os.O_WRONLY | flags, 0o600)
    except FileExistsError:
        descriptor = os.open(destination, os.O_RDONLY | flags)
        try:
            metadata = os.fstat(descriptor)
            if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
                raise ValueError('Copilot config must be an unlinked regular file')
            if os.name == 'posix':
                os.fchmod(descriptor, 0o600)
        finally:
            os.close(descriptor)
    else:
        with os.fdopen(descriptor, 'wb') as stream:
            stream.write(source.read_bytes())
    # CLI copies may not automatically adopt cached login state across hosts.
    # Pass the selected account's existing token directly in memory; never log options.
    config = json.loads('\n'.join(line for line in source.read_text().splitlines()
                                  if not line.lstrip().startswith('//')))
    user = config.get('lastLoggedInUser', {})
    account = f"{user.get('host', '')}:{user.get('login', '')}"
    entries = config.get('authTokens', {})
    matches = [entries[key]['token'] for key in (account + ':github', account)
               if key in entries and isinstance(entries[key].get('token'), str)]
    if not matches or len(set(matches)) != 1:
        raise ValueError('Missing or ambiguous selected Copilot account authentication')
    return {'base_directory': str(directory), 'github_token': matches[0],
            'use_logged_in_user': False}
