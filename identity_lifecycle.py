"""Confirm public identities before rendering or sending evidence to the VLM."""
from collections import defaultdict, deque
import numpy as np


def continuous(left, right):
    """Loose motion gate for confirmation, expressed in body heights per second."""
    a, b = np.asarray(left['box']), np.asarray(right['box'])
    elapsed = right['time']-left['time']
    height = max(.02, (a[3]-a[1]+b[3]-b[1])/2)
    displacement = np.linalg.norm((a[:2]+a[2:]-b[:2]-b[2:])/2)/height
    return elapsed > 0 and displacement <= .65+2.0*elapsed


def confirm(rows, required_hits=3, window=5, cancelled=lambda:False):
    """Backfill confirmed tracks offline; keep every other box visibly unassigned.

    This confirms observations, not a real-world identity. A confirmed native ID
    may still contain a switch; the audit never treats fewer IDs as accuracy.
    """
    if not 1 <= required_hits <= window:
        raise ValueError('Confirmation hits must fit inside the sample window')
    histories = defaultdict(deque); identities = {}; confirmed = set()
    for index, row in enumerate(rows):
        if cancelled():raise InterruptedError('身份确认已取消')
        for point in row['points']:
            pid = point['person_id']
            if pid is None:raise ValueError('Confirmation requires native identity observations')
            key = (int(row.get('shot', 1)), str(pid))
            info = identities.setdefault(key, {'shot':key[0], 'native_id':key[1],
                'start':row['time'], 'end':row['time'], 'observations':0})
            info['end'] = row['time']; info['observations'] += 1
            observation = {'box':point['box'], 'time':row['time'], 'index':index}
            history = histories[key]
            while history and index-history[0]['index'] >= window:history.popleft()
            if history and not continuous(history[-1], observation):history.clear()
            history.append(observation)
            if len(history) >= required_hits:
                confirmed.add(key);info.setdefault('confirmed_at', row['time'])
    output = []; unassigned = 0
    for row in rows:
        if cancelled():raise InterruptedError('身份确认已取消')
        points = []
        for point in row['points']:
            key = (int(row.get('shot', 1)), str(point['person_id']))
            accepted = key in confirmed
            points.append({**point, 'person_id':point['person_id'] if accepted else None,
                'candidate_id':point['person_id'],
                'source_native_id':point.get('source_native_id',point['person_id']),
                'identity_status':'confirmed' if accepted else 'tentative'})
            unassigned += not accepted
        output.append({**row,'points':points})
    tentative = [dict(info, reason='insufficient_consistent_observations')
                 for key,info in identities.items() if key not in confirmed]
    return output, {'version':1, 'required_hits':required_hits, 'window_samples':window,
        'raw_identities':len(identities), 'confirmed_identities':len(confirmed),
        'tentative_identities':len(tentative), 'unassigned_observations':unassigned,
        'candidates':tentative, 'confirmed':[info for key,info in identities.items() if key in confirmed],
        'note':'Tentative boxes remain as ID? and do not receive behaviour descriptions. Raw tracks are retained.'}
