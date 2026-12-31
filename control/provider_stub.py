"""OpenAI-compatible local test provider. Run only in the Compose test profile."""

import uuid

from fastapi import FastAPI, HTTPException, Request

app = FastAPI()


@app.post("/v1/chat/completions")
async def completion(request: Request):
    if request.headers.get("authorization") != "Bearer local-test-key":
        raise HTTPException(401, "Invalid test key")
    body = await request.json()
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": 0,
        "model": body.get("model", "local-stub"),
        "choices": [{"index": 0, "finish_reason": "stop", "message": {
            "role": "assistant", "content": "Evidence reviewed. Investigate the incident and verify the target."}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
