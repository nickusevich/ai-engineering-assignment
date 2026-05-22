"""Tests for LLMClient.call_structured."""

from unittest.mock import AsyncMock

import pytest
from pydantic import BaseModel, Field, ValidationError

from src.services.llm import LLMClient


class _Sample(BaseModel):
    score: float = Field(ge=0.0, le=1.0)
    note: str = ""


def _fake_completion(content: str):
    """Build a stand-in for `openai.chat.completions.create(...).choices[0].message.content`."""
    msg = AsyncMock()
    msg.content = content
    choice = AsyncMock()
    choice.message = msg
    completion = AsyncMock()
    completion.choices = [choice]
    return completion


def _client_with_response(content: str) -> LLMClient:
    client = LLMClient()
    client.client.chat.completions.create = AsyncMock(
        return_value=_fake_completion(content)
    )
    return client


async def test_call_structured_happy_path():
    client = _client_with_response('{"score": 0.7, "note": "fine"}')
    result = await client.call_structured("prompt", _Sample)
    assert isinstance(result, _Sample)
    assert result.score == 0.7
    assert result.note == "fine"


async def test_call_structured_invalid_json_raises():
    client = _client_with_response("not even close to json")
    with pytest.raises(ValueError, match="invalid JSON"):
        await client.call_structured("prompt", _Sample)


async def test_call_structured_schema_mismatch_raises():
    client = _client_with_response('{"score": 99.0}')  # score out of range
    with pytest.raises(ValidationError):
        await client.call_structured("prompt", _Sample)


async def test_call_structured_passes_system():
    """The system argument is added as a `system` role in the messages."""
    client = _client_with_response('{"score": 0.5}')
    await client.call_structured("user prompt", _Sample, system="you are a grader")

    args, kwargs = client.client.chat.completions.create.call_args
    messages = kwargs["messages"]
    assert messages[0] == {"role": "system", "content": "you are a grader"}
    assert messages[1] == {"role": "user", "content": "user prompt"}
    assert kwargs["response_format"] == {"type": "json_object"}


async def test_call_structured_no_system_omits_system_role():
    client = _client_with_response('{"score": 0.5}')
    await client.call_structured("user prompt", _Sample)

    _, kwargs = client.client.chat.completions.create.call_args
    messages = kwargs["messages"]
    assert len(messages) == 1
    assert messages[0]["role"] == "user"
