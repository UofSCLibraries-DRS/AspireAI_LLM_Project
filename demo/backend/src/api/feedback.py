"""Save visitor feedback (thumbs up/down plus an optional comment) as JSON Lines."""

import fcntl
import json
import os
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from src.api.chatbots.conversation import ConversationTurn

# Relative to the backend's working directory. Set FEEDBACK_PATH to a directory
# the service user can write to when the checkout itself is read-only.
DEFAULT_FEEDBACK_PATH = "data/feedback.jsonl"
MAX_COMMENT_CHARS = 2000
MAX_CONVERSATION_TURNS = 100


class FeedbackTurn(ConversationTurn):
    """A chat turn as logged with feedback: answers also record who wrote them."""

    model: str | None = Field(
        None, max_length=32, description="Chatbot that wrote this answer"
    )
    system: Literal["System1", "System2"] | None = Field(
        None, description="SGC solver that wrote this answer, null for other chatbots"
    )

    def record(self) -> dict:
        # Questions are logged as role and text only; the answer that follows
        # says which chatbot the question went to.
        if self.role == "user":
            return {"role": self.role, "text": self.text}
        return self.model_dump()


class FeedbackRequest(BaseModel):
    rating: Literal["up", "down"]
    comment: str | None = Field(None, max_length=MAX_COMMENT_CHARS)
    model: str | None = Field(
        None, max_length=32, description="Chatbot selected when feedback was sent"
    )
    conversation: list[FeedbackTurn] = Field(
        default_factory=list, max_length=MAX_CONVERSATION_TURNS
    )


class FeedbackResponse(BaseModel):
    id: str


def feedback_path() -> Path:
    return Path(os.environ.get("FEEDBACK_PATH") or DEFAULT_FEEDBACK_PATH)


def save_feedback(req: FeedbackRequest, path: Path | None = None) -> str:
    """Append one record and return its id. Raises OSError if it can't be written."""
    path = path or feedback_path()
    record = {
        "id": uuid.uuid4().hex,
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "rating": req.rating,
        "comment": (req.comment or "").strip() or None,
        "model": req.model,
        "conversation": [turn.record() for turn in req.conversation],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with path.open("a", encoding="utf-8") as file:
        # Both Gunicorn workers append to the same file.
        fcntl.flock(file, fcntl.LOCK_EX)
        file.write(line)
    return record["id"]
