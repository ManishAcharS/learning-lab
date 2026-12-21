"""Domain models kept in their own package for newer TaskFlow features."""

from app.models.conversation import Conversation, Message

__all__ = ["Conversation", "Message"]
