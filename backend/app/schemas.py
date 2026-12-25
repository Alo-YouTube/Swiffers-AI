"""Pydantic request models for the SWIFFERS backend."""

from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field

MAX_MESSAGE_CHARS = 8000


class ChatMessage(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)


class ChatRequest(BaseModel):
    messages: List[ChatMessage] = Field(min_length=1, max_length=100)
    conversation_id: Optional[int] = None
    max_new_tokens: int = Field(default=2048, ge=1, le=4096)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_k: int = Field(default=40, ge=0, le=500)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    repetition_penalty: float = Field(default=1.1, ge=1.0, le=2.0)
    seed: Optional[int] = None
    images: List[str] = Field(default_factory=list, max_length=4)


class ApprovalDecision(BaseModel):
    id: str = Field(min_length=1, max_length=64)
    approved: bool


class ConversationCreate(BaseModel):
    title: Optional[str] = Field(default=None, max_length=120)
    workspace: Optional[str] = Field(default=None, max_length=1000)


class ConversationRename(BaseModel):
    title: str = Field(min_length=1, max_length=120)


class ModelLoadRequest(BaseModel):
    checkpoint: Optional[str] = Field(default=None, max_length=300)


class EngineSettingsRequest(BaseModel):
    vram_budget_gb: Optional[float] = Field(default=None, ge=0.5, le=16.0)
    ram_budget_gb: Optional[float] = Field(default=None, ge=0.5, le=8.0)
    gpu_layers: Optional[int] = Field(default=None, ge=0, le=36)
    context_size: Optional[int] = Field(default=None, ge=512, le=8192)
    threads: Optional[int] = Field(default=None, ge=1, le=16)


class WorkspaceSetRequest(BaseModel):
    path: Optional[str] = Field(default=None, max_length=1000)
    conversation_id: Optional[int] = None


class WorkspaceBrowseRequest(BaseModel):
    path: Optional[str] = Field(default=None, max_length=1000)


class WorkspacePickRequest(BaseModel):
    initial: Optional[str] = Field(default=None, max_length=1000)
