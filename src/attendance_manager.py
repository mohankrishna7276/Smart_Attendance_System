from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, Deque, Tuple, Optional, Any


@dataclass
class VoteEvent:
    timestamp: datetime
    identity: str
    distance: float


@dataclass
class AttendanceEntry:
    student_id: str
    student_name: str
    student_label: str
    date: str
    first_seen: str
    last_seen: str
    status: str = 'Present'
    best_confidence: float = 0.0
    valid_detections: int = 0
    source_name: str = ''
    snapshot_path: str = ''


class AttendanceManager:
    def __init__(self, required_votes: int = 5, vote_window_seconds: float = 2.0, cooldown_seconds: float = 15.0) -> None:
        self.required_votes = required_votes
        self.vote_window = timedelta(seconds=vote_window_seconds)
        self.cooldown = timedelta(seconds=cooldown_seconds)
        self.votes: Dict[str, Deque[VoteEvent]] = defaultdict(deque)
        self.entries: Dict[str, AttendanceEntry] = {}
        self.last_marked: Dict[str, datetime] = {}

    def register_vote(self, label_info: Dict[str, Any], timestamp: datetime, distance: float, source_name: str, snapshot_path: str = '') -> Tuple[bool, Optional[AttendanceEntry]]:
        student_label = label_info['student_label']
        q = self.votes[student_label]
        q.append(VoteEvent(timestamp=timestamp, identity=student_label, distance=distance))
        while q and (timestamp - q[0].timestamp) > self.vote_window:
            q.popleft()

        if len(q) < self.required_votes:
            return False, None

        last = self.last_marked.get(student_label)
        if last and (timestamp - last) < self.cooldown:
            if student_label in self.entries:
                entry = self.entries[student_label]
                entry.last_seen = timestamp.strftime('%H:%M:%S')
                entry.valid_detections += 1
                entry.best_confidence = max(entry.best_confidence, 1.0 - distance)
                return False, entry
            return False, None

        entry = self.entries.get(student_label)
        if entry is None:
            entry = AttendanceEntry(
                student_id=label_info['student_id'],
                student_name=label_info['student_name'],
                student_label=student_label,
                date=timestamp.strftime('%Y-%m-%d'),
                first_seen=timestamp.strftime('%H:%M:%S'),
                last_seen=timestamp.strftime('%H:%M:%S'),
                best_confidence=max(0.0, 1.0 - distance),
                valid_detections=len(q),
                source_name=source_name,
                snapshot_path=snapshot_path,
            )
            self.entries[student_label] = entry
        else:
            entry.last_seen = timestamp.strftime('%H:%M:%S')
            entry.valid_detections += 1
            entry.best_confidence = max(entry.best_confidence, 1.0 - distance)
            if snapshot_path and not entry.snapshot_path:
                entry.snapshot_path = snapshot_path

        self.last_marked[student_label] = timestamp
        return True, entry

    def to_rows(self):
        return [vars(v) for _, v in sorted(self.entries.items(), key=lambda x: x[1].student_label)]
