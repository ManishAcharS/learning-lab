#!/usr/bin/env python3
"""Run an end-to-end smoke test against a live TaskFlow API.

Required environment variable:
    TASKFLOW_BASE_URL   Public base URL, for example https://taskflow-api.onrender.com

Optional environment variable:
    TASKFLOW_SMOKE_TIMEOUT   Per-request timeout in seconds (default: 15)

The script creates a unique throwaway account and task on every run. It never
prints the generated password or access token. The API has no user-delete or
hard-delete endpoint, so the test task is soft-deleted and the test account
remains in the database.
"""

from __future__ import annotations

import json
import os
import secrets
import sys
import urllib.error
import urllib.parse
import urllib.request
import uuid
from typing import Any

DEFAULT_TIMEOUT_SECONDS = 15.0


class SmokeFailure(RuntimeError):
    """A required smoke-test check failed."""


def pass_step(step: str, detail: str = "") -> None:
    suffix = f": {detail}" if detail else ""
    print(f"PASS {step}{suffix}")


def fail_step(step: str, detail: str) -> None:
    print(f"FAIL {step}: {detail}")


def _safe_error_detail(payload: Any, raw: bytes) -> str:
    """Return a short error summary without echoing request credentials."""
    if isinstance(payload, dict):
        for key in ("detail", "error"):
            value = payload.get(key)
            if isinstance(value, str):
                return value
        return "response contained an error object"
    if raw:
        return raw.decode("utf-8", errors="replace")[:200]
    return "empty error response"


def request(
    method: str,
    url: str,
    *,
    timeout: float,
    headers: dict[str, str] | None = None,
    json_body: dict[str, Any] | None = None,
    form_body: dict[str, str] | None = None,
) -> tuple[int, Any, bytes]:
    """Send one request and return status, decoded JSON or None, and raw bytes."""
    request_headers = dict(headers or {})
    data: bytes | None = None

    if json_body is not None:
        data = json.dumps(json_body).encode("utf-8")
        request_headers["Content-Type"] = "application/json"
    elif form_body is not None:
        data = urllib.parse.urlencode(form_body).encode("utf-8")
        request_headers["Content-Type"] = "application/x-www-form-urlencoded"

    http_request = urllib.request.Request(
        url,
        data=data,
        headers=request_headers,
        method=method,
    )

    try:
        with urllib.request.urlopen(http_request, timeout=timeout) as response:
            status = response.status
            raw = response.read()
    except urllib.error.HTTPError as exc:
        status = exc.code
        raw = exc.read()
    except urllib.error.URLError as exc:
        raise SmokeFailure(f"{method} {url} could not connect: {exc.reason}") from None

    payload: Any = None
    if raw:
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            payload = None

    return status, payload, raw


def expect_status(
    step: str,
    actual: int,
    expected: int,
    *,
    payload: Any = None,
    raw: bytes = b"",
) -> None:
    if actual != expected:
        detail = _safe_error_detail(payload, raw)
        raise SmokeFailure(f"{step} returned HTTP {actual}, expected {expected} ({detail})")


def require_object(step: str, payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise SmokeFailure(f"{step} did not return a JSON object")
    return payload


def require_list(step: str, payload: Any) -> list[Any]:
    if not isinstance(payload, list):
        raise SmokeFailure(f"{step} did not return a JSON array")
    return payload


def cleanup_task(
    base_url: str,
    auth_header: str | None,
    task_id: int | None,
    timeout: float,
) -> None:
    """Best-effort cleanup if a failure happens before the normal DELETE step."""
    if auth_header is None or task_id is None:
        return
    try:
        status, _, _ = request(
            "DELETE",
            f"{base_url}/tasks/{task_id}",
            timeout=timeout,
            headers={"Authorization": auth_header},
        )
        if status in (204, 404):
            print("INFO cleanup removed the temporary task from the active set")
        else:
            print(f"INFO cleanup returned HTTP {status}; manual cleanup may be needed")
    except SmokeFailure as exc:
        print(f"INFO cleanup failed: {exc}")


def main() -> int:
    base_url = os.getenv("TASKFLOW_BASE_URL", "").strip().rstrip("/")
    if not base_url:
        print("FAIL configuration: TASKFLOW_BASE_URL is required")
        return 1

    parsed = urllib.parse.urlparse(base_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        print("FAIL configuration: TASKFLOW_BASE_URL must be an absolute http(s) URL")
        return 1

    try:
        timeout = float(os.getenv("TASKFLOW_SMOKE_TIMEOUT", DEFAULT_TIMEOUT_SECONDS))
    except ValueError:
        print("FAIL configuration: TASKFLOW_SMOKE_TIMEOUT must be a number")
        return 1
    if timeout <= 0:
        print("FAIL configuration: TASKFLOW_SMOKE_TIMEOUT must be greater than zero")
        return 1

    run_id = uuid.uuid4().hex[:12]
    email = f"taskflow-smoke-{run_id}@example.com"
    password = secrets.token_urlsafe(24)
    task_title = f"Smoke test {run_id}"

    auth_header: str | None = None
    task_id: int | None = None
    task_deleted = False

    try:
        status, payload, raw = request(
            "GET", f"{base_url}/health", timeout=timeout
        )
        expect_status("health", status, 200, payload=payload, raw=raw)
        health = require_object("health", payload)
        if health.get("status") != "healthy":
            raise SmokeFailure("health did not report status=healthy")
        if health.get("database") != "connected":
            raise SmokeFailure("health did not report database=connected")
        pass_step("health", "200, database connected")

        status, payload, raw = request(
            "POST",
            f"{base_url}/auth/register",
            timeout=timeout,
            json_body={"email": email, "password": password},
        )
        expect_status("register", status, 201, payload=payload, raw=raw)
        user = require_object("register", payload)
        if user.get("email") != email:
            raise SmokeFailure("register returned a different email")
        if not isinstance(user.get("id"), int):
            raise SmokeFailure("register did not return a numeric user id")
        pass_step("register", "201, unique test account created")

        status, payload, raw = request(
            "POST",
            f"{base_url}/auth/login",
            timeout=timeout,
            form_body={"username": email, "password": password},
        )
        expect_status("login", status, 200, payload=payload, raw=raw)
        token_response = require_object("login", payload)
        token = token_response.get("access_token")
        if not isinstance(token, str) or not token:
            raise SmokeFailure("login did not return an access token")
        if str(token_response.get("token_type", "")).lower() != "bearer":
            raise SmokeFailure("login did not return token_type=bearer")
        auth_header = f"Bearer {token}"
        pass_step("login", "200, bearer token issued")

        status, payload, raw = request(
            "GET",
            f"{base_url}/auth/me",
            timeout=timeout,
            headers={"Authorization": auth_header},
        )
        expect_status("profile", status, 200, payload=payload, raw=raw)
        profile = require_object("profile", payload)
        if profile.get("email") != email:
            raise SmokeFailure("profile email did not match the registered account")
        pass_step("profile", "200, authenticated identity matches")

        status, payload, raw = request(
            "POST",
            f"{base_url}/tasks",
            timeout=timeout,
            headers={"Authorization": auth_header},
            json_body={"title": task_title, "description": "Created by scripts/smoke_test.py"},
        )
        expect_status("create task", status, 201, payload=payload, raw=raw)
        task = require_object("create task", payload)
        task_id = task.get("id")
        if not isinstance(task_id, int):
            raise SmokeFailure("create task did not return a numeric task id")
        if task.get("title") != task_title:
            raise SmokeFailure("create task returned a different title")
        pass_step("create task", f"201, task id {task_id}")

        query = urllib.parse.urlencode({"search": task_title, "limit": 100})
        status, payload, raw = request(
            "GET",
            f"{base_url}/tasks?{query}",
            timeout=timeout,
            headers={"Authorization": auth_header},
        )
        expect_status("list tasks", status, 200, payload=payload, raw=raw)
        tasks = require_list("list tasks", payload)
        if not any(
            isinstance(item, dict) and item.get("id") == task_id for item in tasks
        ):
            raise SmokeFailure("created task was not present in GET /tasks")
        pass_step("list tasks", "200, created task is present")

        status, payload, raw = request(
            "DELETE",
            f"{base_url}/tasks/{task_id}",
            timeout=timeout,
            headers={"Authorization": auth_header},
        )
        expect_status("delete task", status, 204, payload=payload, raw=raw)
        if raw:
            raise SmokeFailure("delete task returned a response body")
        task_deleted = True
        pass_step("delete task", "204, empty body")

        status, payload, raw = request(
            "GET",
            f"{base_url}/tasks/{task_id}",
            timeout=timeout,
            headers={"Authorization": auth_header},
        )
        expect_status("verify deleted task", status, 404, payload=payload, raw=raw)
        deleted = require_object("verify deleted task", payload)
        if deleted.get("detail") != "Task not found":
            raise SmokeFailure("deleted task did not return the expected 404 detail")
        pass_step("verify deleted task", "404, task no longer accessible")

    except SmokeFailure as exc:
        fail_step("smoke test", str(exc))
        return 1
    except Exception as exc:  # noqa: BLE001 - report a safe failure summary
        fail_step("smoke test", f"unexpected {type(exc).__name__}: {exc}")
        return 1
    finally:
        if not task_deleted:
            cleanup_task(base_url, auth_header, task_id, timeout)

    print("PASS smoke test: all required checks completed")
    print("NOTE test account remains because the API has no user-delete endpoint")
    return 0


if __name__ == "__main__":
    sys.exit(main())
