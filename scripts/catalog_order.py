"""Canonical navigation order for all dashboard viewers."""
import re

def ordered(entries):
    def key(e):
        match = re.fullmatch(r'(.+?)-(\d+)(?:-(.+))?', e['id'])
        if not match:
            raise ValueError('Expected a numbered experiment ID: ' + e['id'])
        project, number, suffix = match.groups()
        return project, -int(number), suffix or ''
    return sorted(entries, key=key)
