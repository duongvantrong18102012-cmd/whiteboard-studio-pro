"""Undo / Redo snapshot history cho Whiteboard Studio Pro."""
import copy
from typing import Any, Dict, List, Optional


class CommandHistory:
    def __init__(self, max_steps: int = 40):
        self.max_steps = max_steps
        self._undo_stack: List[Dict[str, Any]] = []
        self._redo_stack: List[Dict[str, Any]] = []

    def clear(self):
        self._undo_stack.clear()
        self._redo_stack.clear()

    def push(self, snapshot: Dict[str, Any]):
        self._undo_stack.append(copy.deepcopy(snapshot))
        if len(self._undo_stack) > self.max_steps:
            self._undo_stack.pop(0)
        self._redo_stack.clear()

    def can_undo(self) -> bool:
        return len(self._undo_stack) > 0

    def can_redo(self) -> bool:
        return len(self._redo_stack) > 0

    def undo(self, current_snapshot: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if not self._undo_stack:
            return None
        self._redo_stack.append(copy.deepcopy(current_snapshot))
        return self._undo_stack.pop()

    def redo(self, current_snapshot: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if not self._redo_stack:
            return None
        self._undo_stack.append(copy.deepcopy(current_snapshot))
        return self._redo_stack.pop()
