"""Chronological, area-budget protocol; the draft is intentionally not runnable."""

from datetime import date

import numpy as np


def splits(days, covered, plan, gold, sha):
    if plan.get('gold_manifest_sha256') != sha or plan.get('status') != 'frozen' or not plan.get('approval_note'):
        raise ValueError('Freeze the protocol against the audited Gold manifest before building a dataset')
    if plan.get('target_clock') != gold['target_clock'] or plan.get('support') != gold['support']:
        raise ValueError('Protocol clock/support does not match Gold')
    start, val, test, end = map(date.fromisoformat, (plan['start'], plan['train_end'], plan['validation_end'], plan['end']))
    if not days[0] == start < val < test < end or (end - days[-1]).days != 1 or plan['train_end'] != gold['train_end']:
        raise ValueError('Protocol needs three nonempty chronological splits matching the Gold date span')
    if not gold['fixture_only'] and (end > date(2026, 1, 1) or any((d.month, d.day) != (1, 1) for d in (start, val, test, end))
                                     or end.year - test.year != 2 or test.year - val.year != 1):
        raise ValueError('Real confirmation needs whole years, one validation year and two test years through 2025')
    out = np.array([0 if d < val else 1 if d < test else 2 for d in days], dtype=np.int8)
    for i in range(3):
        if not np.all(covered[out == i]):
            raise ValueError('A confirmatory split includes dates without explicit coverage')
    return out
