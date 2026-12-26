/* TaskFlow AI — streaming chat client
 *
 * Reuses the existing FastAPI contracts:
 *   POST /auth/login              form-urlencoded login
 *   GET  /auth/me                 session check
 *   POST /documents/upload        multipart upload
 *   POST /documents/{id}/ingest   queue indexing
 *   POST /ask/stream              SSE: token*, sources, done | error
 *
 * The access token lives in sessionStorage for this tab only. It is attached
 * as a Bearer header and is never rendered, logged, or placed in a URL. Every
 * piece of server or model text is written with textContent, never innerHTML.
 */
(() => {
    "use strict";

    const TOKEN_KEY = "taskflow.chat.token";
    const MAX_QUESTION_LENGTH = 2000;
    const MAX_ERROR_LENGTH = 300;
    const MIME_BY_EXTENSION = {
        txt: "text/plain",
        md: "text/markdown",
        pdf: "application/pdf",
    };

    const $ = (id) => document.getElementById(id);

    const elements = {
        bootView: $("boot-view"),
        authView: $("auth-view"),
        chatView: $("chat-view"),
        authAlert: $("auth-alert"),
        loginForm: $("login-form"),
        loginEmail: $("login-email"),
        loginPassword: $("login-password"),
        loginSubmit: $("login-submit"),
        userEmail: $("user-email"),
        uploadButton: $("upload-button"),
        uploadButtonLabel: $("upload-button").querySelector(".button-label"),
        fileInput: $("file-input"),
        uploadStatus: $("upload-status"),
        logoutButton: $("logout-button"),
        chatScroll: $("chat-scroll"),
        emptyState: $("empty-state"),
        messages: $("messages"),
        chatAlert: $("chat-alert"),
        composer: $("composer"),
        question: $("question"),
        sendButton: $("send-button"),
        sendButtonLabel: $("send-button").querySelector(".button-label"),
    };

    let token = readStoredToken();
    let userEmail = "";
    let loginBusy = false;
    let uploadBusy = false;
    let isStreaming = false;
    let streamController = null;
    let sessionEpoch = 0;
    let sourcePanelSeq = 0;

    class ApiError extends Error {
        constructor(status, message) {
            super(message);
            this.name = "ApiError";
            this.status = status;
        }
    }

    /* ---------------------------------------------------------------- */
    /* Small helpers                                                     */
    /* ---------------------------------------------------------------- */

    function readStoredToken() {
        try {
            const value = window.sessionStorage.getItem(TOKEN_KEY);
            return typeof value === "string" && value ? value : null;
        } catch {
            return null;
        }
    }

    function storeToken(value) {
        try {
            window.sessionStorage.setItem(TOKEN_KEY, value);
        } catch {
            /* Session storage can be unavailable; the in-memory token still works. */
        }
    }

    function removeStoredToken() {
        try {
            window.sessionStorage.removeItem(TOKEN_KEY);
        } catch {
            /* Nothing to clean up. */
        }
    }

    function setAlert(element, message) {
        if (message) {
            element.textContent = message;
            element.hidden = false;
        } else {
            element.textContent = "";
            element.hidden = true;
        }
    }

    function cleanMessage(value, fallback) {
        const text = typeof value === "string" ? value.replace(/\s+/g, " ").trim() : "";
        if (!text) {
            return fallback;
        }
        if (text.length > MAX_ERROR_LENGTH) {
            return `${text.slice(0, MAX_ERROR_LENGTH - 1)}…`;
        }
        return text;
    }

    function detailFromPayload(payload) {
        if (!payload || typeof payload !== "object") {
            return "";
        }
        if (typeof payload.detail === "string") {
            return cleanMessage(payload.detail, "");
        }
        if (Array.isArray(payload.detail)) {
            const parts = payload.detail
                .map((item) => (item && typeof item.msg === "string" ? item.msg : ""))
                .filter(Boolean);
            if (parts.length) {
                return cleanMessage(parts.join("; "), "");
            }
        }
        if (payload.error === "validation_error" && Array.isArray(payload.fields)) {
            const parts = payload.fields
                .map((item) => (item && typeof item.message === "string" ? item.message : ""))
                .filter(Boolean);
            if (parts.length) {
                return cleanMessage(parts.join("; "), "");
            }
        }
        if (typeof payload.message === "string") {
            return cleanMessage(payload.message, "");
        }
        return "";
    }

    async function errorMessageFromResponse(response, fallback) {
        let text = "";
        try {
            text = await response.text();
        } catch {
            return fallback;
        }
        if (text) {
            try {
                const payload = JSON.parse(text);
                const detail = detailFromPayload(payload);
                if (detail) {
                    return detail;
                }
            } catch {
                /* Only safe, structured server messages are shown. */
            }
        }
        return fallback;
    }

    function shortText(value, maxLength) {
        const text = typeof value === "string" ? value : "";
        if (text.length <= maxLength) {
            return text;
        }
        return `${text.slice(0, maxLength - 1)}…`;
    }

    /* ---------------------------------------------------------------- */
    /* Views and session state                                           */
    /* ---------------------------------------------------------------- */

    function showBootView() {
        elements.bootView.hidden = false;
        elements.authView.hidden = true;
        elements.chatView.hidden = true;
    }

    function setLoginBusy(busy) {
        loginBusy = busy;
        elements.loginSubmit.disabled = busy;
        elements.loginSubmit.classList.toggle("is-loading", busy);
        elements.loginSubmit.setAttribute("aria-busy", busy ? "true" : "false");
        elements.loginSubmit.querySelector(".button-label").textContent = busy
            ? "Signing in…"
            : "Sign in";
    }

    function showLoginView(message) {
        elements.bootView.hidden = true;
        elements.chatView.hidden = true;
        elements.authView.hidden = false;
        setAlert(elements.authAlert, message || "");
        setLoginBusy(false);
        if (elements.loginEmail.value.trim()) {
            elements.loginPassword.focus();
        } else {
            elements.loginEmail.focus();
        }
    }

    function showChatView() {
        elements.bootView.hidden = true;
        elements.authView.hidden = true;
        elements.chatView.hidden = false;
        elements.userEmail.textContent = userEmail;
        elements.userEmail.title = userEmail;
        setAlert(elements.authAlert, "");
        updateSendButton();
        scrollToBottom();
        elements.question.focus();
    }

    function resizeQuestion() {
        elements.question.style.height = "auto";
        const nextHeight = Math.min(elements.question.scrollHeight || 26, 160);
        elements.question.style.height = `${Math.max(nextHeight, 26)}px`;
    }

    function updateSendButton() {
        const hasText = elements.question.value.trim().length > 0;
        elements.sendButton.disabled = isStreaming || !hasText;
    }

    function setStreaming(active) {
        isStreaming = active;
        elements.chatView.setAttribute("aria-busy", active ? "true" : "false");
        elements.sendButtonLabel.textContent = active ? "Answering…" : "Send";
        updateSendButton();
    }

    function clearUploadStatus() {
        elements.uploadStatus.hidden = true;
        elements.uploadStatus.className = "upload-status";
        elements.uploadStatus.replaceChildren();
    }

    function setUploadBusy(busy) {
        uploadBusy = busy;
        elements.uploadButton.disabled = busy;
        elements.uploadButton.classList.toggle("is-loading", busy);
        elements.uploadButton.setAttribute("aria-busy", busy ? "true" : "false");
        elements.uploadButtonLabel.textContent = busy ? "Uploading…" : "Upload";
    }

    function resetWorkspace() {
        sessionEpoch += 1;
        if (streamController) {
            try {
                streamController.abort();
            } catch {
                /* The request may already be finished. */
            }
            streamController = null;
        }
        isStreaming = false;
        setStreaming(false);
        elements.messages.replaceChildren();
        elements.emptyState.hidden = false;
        setAlert(elements.chatAlert, "");
        elements.question.value = "";
        resizeQuestion();
        updateSendButton();
        clearUploadStatus();
        setUploadBusy(false);
    }

    function clearSession() {
        token = null;
        userEmail = "";
        removeStoredToken();
        resetWorkspace();
    }

    function expireSession(message) {
        clearSession();
        showLoginView(message || "Your session expired. Please sign in again.");
    }

    /* ---------------------------------------------------------------- */
    /* API helpers                                                       */
    /* ---------------------------------------------------------------- */

    async function authorizedFetch(url, options) {
        const headers = new Headers(options && options.headers ? options.headers : {});
        if (token) {
            headers.set("Authorization", `Bearer ${token}`);
        }
        const response = await fetch(url, {
            ...options,
            headers,
            cache: "no-store",
        });
        if (response.status === 401) {
            expireSession("Your session expired. Please sign in again.");
            throw new ApiError(401, "Your session expired. Please sign in again.");
        }
        return response;
    }

    /* ---------------------------------------------------------------- */
    /* Authentication                                                    */
    /* ---------------------------------------------------------------- */

    async function handleLoginSubmit(event) {
        event.preventDefault();
        if (loginBusy) {
            return;
        }
        setAlert(elements.authAlert, "");

        const emailValue = elements.loginEmail.value.trim().toLowerCase();
        const passwordValue = elements.loginPassword.value;
        if (!emailValue || !passwordValue) {
            setAlert(elements.authAlert, "Enter your email and password.");
            (emailValue ? elements.loginPassword : elements.loginEmail).focus();
            return;
        }

        setLoginBusy(true);
        try {
            const response = await fetch("/auth/login", {
                method: "POST",
                headers: {
                    "Content-Type": "application/x-www-form-urlencoded",
                    "Accept": "application/json",
                },
                body: new URLSearchParams({
                    username: emailValue,
                    password: passwordValue,
                }).toString(),
                cache: "no-store",
            });

            if (!response.ok) {
                const fallback = response.status === 401
                    ? "Incorrect email or password."
                    : response.status === 429
                        ? "Too many sign-in attempts. Please wait a minute and try again."
                        : `Sign in failed (${response.status}).`;
                throw new ApiError(
                    response.status,
                    await errorMessageFromResponse(response, fallback),
                );
            }

            let data;
            try {
                data = await response.json();
            } catch {
                throw new ApiError(500, "Sign in failed. Please try again.");
            }
            const accessToken = data && typeof data.access_token === "string"
                ? data.access_token
                : "";
            if (!accessToken) {
                throw new ApiError(500, "Sign in failed. Please try again.");
            }

            const profileResponse = await fetch("/auth/me", {
                headers: {
                    "Accept": "application/json",
                    "Authorization": `Bearer ${accessToken}`,
                },
                cache: "no-store",
            });
            if (!profileResponse.ok) {
                throw new ApiError(
                    profileResponse.status,
                    await errorMessageFromResponse(
                        profileResponse,
                        "Sign in failed. Please try again.",
                    ),
                );
            }

            let profile;
            try {
                profile = await profileResponse.json();
            } catch {
                throw new ApiError(500, "Sign in failed. Please try again.");
            }

            token = accessToken;
            storeToken(token);
            userEmail = profile && typeof profile.email === "string"
                ? profile.email
                : emailValue;
            elements.loginPassword.value = "";
            resetWorkspace();
            showChatView();
        } catch (error) {
            if (error instanceof ApiError) {
                setAlert(elements.authAlert, error.message);
            } else {
                setAlert(
                    elements.authAlert,
                    "Could not reach the server. Check your connection and try again.",
                );
            }
        } finally {
            setLoginBusy(false);
        }
    }

    function handleLogout() {
        clearSession();
        showLoginView("");
        elements.loginEmail.focus();
    }

    async function restoreSession() {
        if (!token) {
            showLoginView("");
            return;
        }

        showBootView();
        try {
            const response = await fetch("/auth/me", {
                headers: {
                    "Accept": "application/json",
                    "Authorization": `Bearer ${token}`,
                },
                cache: "no-store",
            });
            if (!response.ok) {
                const message = response.status === 401
                    ? "Your session expired. Please sign in again."
                    : await errorMessageFromResponse(
                        response,
                        "Could not restore your session. Please sign in again.",
                    );
                clearSession();
                showLoginView(message);
                return;
            }
            let profile;
            try {
                profile = await response.json();
            } catch {
                clearSession();
                showLoginView("Could not restore your session. Please sign in again.");
                return;
            }
            userEmail = profile && typeof profile.email === "string" ? profile.email : "";
            resetWorkspace();
            showChatView();
        } catch {
            clearSession();
            showLoginView("Could not reach the server. Please sign in again.");
        }
    }

    /* ---------------------------------------------------------------- */
    /* Document upload                                                   */
    /* ---------------------------------------------------------------- */

    function showUploadStatus(state, message) {
        const spinner = document.createElement("span");
        spinner.className = "spinner";
        spinner.setAttribute("aria-hidden", "true");

        const text = document.createElement("span");
        text.textContent = message;

        elements.uploadStatus.className = `upload-status is-${state}`;
        elements.uploadStatus.replaceChildren();
        if (state === "loading") {
            elements.uploadStatus.append(spinner);
        }
        elements.uploadStatus.append(text);
        elements.uploadStatus.hidden = false;
    }

    async function handleFileSelected() {
        const file = elements.fileInput.files && elements.fileInput.files[0];
        elements.fileInput.value = "";
        if (!file || uploadBusy) {
            return;
        }
        if (!token) {
            expireSession("Your session expired. Please sign in again.");
            return;
        }

        setAlert(elements.chatAlert, "");
        setUploadBusy(true);
        showUploadStatus("loading", `Uploading “${shortText(file.name, 80)}”…`);

        try {
            const form = new FormData();
            const extension = file.name.toLowerCase().includes(".")
                ? file.name.toLowerCase().split(".").pop()
                : "";
            const mime = MIME_BY_EXTENSION[extension];
            let uploadFile = file;
            if (mime && file.type !== mime) {
                try {
                    uploadFile = new File([file], file.name, { type: mime });
                } catch {
                    uploadFile = file;
                }
            }
            form.append("file", uploadFile, file.name);

            const response = await authorizedFetch("/documents/upload", {
                method: "POST",
                headers: { "Accept": "application/json" },
                body: form,
            });
            if (!response.ok) {
                const fallback = `Upload failed (${response.status}).`;
                throw new ApiError(
                    response.status,
                    await errorMessageFromResponse(response, fallback),
                );
            }

            let documentData;
            try {
                documentData = await response.json();
            } catch {
                throw new ApiError(500, "Upload succeeded but the response could not be read.");
            }
            const documentId = documentData && typeof documentData.id === "string"
                ? documentData.id
                : "";
            const filename = documentData && typeof documentData.filename === "string"
                ? documentData.filename
                : file.name;
            if (!documentId) {
                throw new ApiError(500, "Upload succeeded but no document ID was returned.");
            }

            showUploadStatus("loading", `Uploaded “${shortText(filename, 80)}”. Starting indexing…`);

            let ingestResponse;
            try {
                ingestResponse = await authorizedFetch(
                    `/documents/${encodeURIComponent(documentId)}/ingest`,
                    {
                        method: "POST",
                        headers: { "Accept": "application/json" },
                    },
                );
            } catch (error) {
                if (error instanceof ApiError && error.status === 401) {
                    throw error;
                }
                showUploadStatus(
                    "warning",
                    `Uploaded “${shortText(filename, 80)}”, but indexing could not start. Check the connection and try again.`,
                );
                return;
            }

            if (!ingestResponse.ok) {
                const detail = await errorMessageFromResponse(
                    ingestResponse,
                    `Indexing request failed (${ingestResponse.status}).`,
                );
                showUploadStatus(
                    "warning",
                    `Uploaded “${shortText(filename, 80)}”, but indexing could not start: ${detail}`,
                );
                return;
            }

            let job = null;
            try {
                job = await ingestResponse.json();
            } catch {
                job = null;
            }
            const status = job && typeof job.status === "string" ? job.status : "queued";
            if (status === "ingest_failed") {
                const detail = job && typeof job.error === "string"
                    ? cleanMessage(job.error, "")
                    : "";
                showUploadStatus(
                    "error",
                    `Uploaded “${shortText(filename, 80)}”, but indexing failed${detail ? `: ${detail}` : "."}`,
                );
            } else {
                showUploadStatus(
                    "success",
                    `Uploaded “${shortText(filename, 80)}”. Indexing ${status}. You can ask questions once it finishes.`,
                );
            }
        } catch (error) {
            if (error instanceof ApiError && error.status === 401) {
                return;
            }
            if (error instanceof ApiError) {
                showUploadStatus("error", error.message);
            } else {
                showUploadStatus(
                    "error",
                    "Could not reach the server. Check your connection and try again.",
                );
            }
        } finally {
            setUploadBusy(false);
        }
    }

    /* ---------------------------------------------------------------- */
    /* SSE parsing and streaming                                         */
    /* ---------------------------------------------------------------- */

    function parseSseFrame(raw) {
        let eventName = "message";
        const dataLines = [];

        for (const line of raw.split(/\r?\n/)) {
            if (!line || line.startsWith(":")) {
                continue;
            }
            const colon = line.indexOf(":");
            const field = colon === -1 ? line : line.slice(0, colon);
            let value = colon === -1 ? "" : line.slice(colon + 1);
            if (value.startsWith(" ")) {
                value = value.slice(1);
            }
            if (field === "event") {
                eventName = value || "message";
            } else if (field === "data") {
                dataLines.push(value);
            }
        }

        if (!dataLines.length) {
            return null;
        }
        const rawData = dataLines.join("\n");
        if (!rawData) {
            return { event: eventName, data: null };
        }
        let data;
        try {
            data = JSON.parse(rawData);
        } catch {
            throw new Error("Received an invalid event from the server.");
        }
        return { event: eventName, data };
    }

    async function streamQuestion(questionText, handlers, signal) {
        const response = await fetch("/ask/stream", {
            method: "POST",
            headers: {
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
                "Authorization": `Bearer ${token}`,
            },
            body: JSON.stringify({ question: questionText }),
            cache: "no-store",
            signal,
        });

        if (!response.ok) {
            if (response.status === 401) {
                expireSession("Your session expired. Please sign in again.");
                throw new ApiError(401, "Your session expired. Please sign in again.");
            }
            const fallback = response.status === 503
                ? "The server could not search your documents right now."
                : `Request failed (${response.status}).`;
            throw new ApiError(
                response.status,
                await errorMessageFromResponse(response, fallback),
            );
        }
        if (!response.body) {
            throw new Error("Streaming is not supported by this browser.");
        }

        const reader = response.body.getReader();
        const decoder = new TextDecoder("utf-8");
        const separator = /\r?\n\r?\n/;
        let buffer = "";
        let finished = false;
        let sawDone = false;
        let sawError = false;

        const handleFrame = (raw) => {
            const parsed = parseSseFrame(raw);
            if (!parsed) {
                return;
            }
            const { event, data } = parsed;

            if (event === "token") {
                if (data && typeof data.text === "string") {
                    handlers.onToken(data.text);
                }
            } else if (event === "sources") {
                const sources = data && Array.isArray(data.sources) ? data.sources : [];
                handlers.onSources(sources);
            } else if (event === "done") {
                sawDone = true;
                finished = true;
                handlers.onDone();
            } else if (event === "error") {
                sawError = true;
                finished = true;
                const detail = data && typeof data.detail === "string"
                    ? cleanMessage(data.detail, "The answer could not be completed.")
                    : "The answer could not be completed.";
                handlers.onError(detail);
            }
        };

        try {
            while (!finished) {
                const { value, done } = await reader.read();
                if (done) {
                    break;
                }
                buffer += decoder.decode(value, { stream: true });
                let match;
                while (!finished && (match = separator.exec(buffer))) {
                    const raw = buffer.slice(0, match.index);
                    buffer = buffer.slice(match.index + match[0].length);
                    if (raw.trim()) {
                        handleFrame(raw);
                    }
                }
            }

            if (!finished) {
                buffer += decoder.decode();
                if (buffer.trim()) {
                    handleFrame(buffer);
                }
            }
            if (!sawDone && !sawError) {
                throw new Error("The answer stream ended unexpectedly.");
            }
        } finally {
            try {
                await reader.cancel();
            } catch {
                /* The stream may already be closed. */
            }
        }
    }

    /* ---------------------------------------------------------------- */
    /* Chat messages                                                     */
    /* ---------------------------------------------------------------- */

    function scrollToBottom() {
        elements.chatScroll.scrollTop = elements.chatScroll.scrollHeight;
    }

    function appendUserMessage(text) {
        elements.emptyState.hidden = true;
        const row = document.createElement("div");
        row.className = "message message--user";
        const bubble = document.createElement("div");
        bubble.className = "message-bubble";
        bubble.textContent = text;
        row.append(bubble);
        elements.messages.append(row);
    }

    function createAssistantMessage() {
        elements.emptyState.hidden = true;

        const row = document.createElement("div");
        row.className = "message message--assistant";

        const avatar = document.createElement("span");
        avatar.className = "message-avatar";
        avatar.setAttribute("aria-hidden", "true");
        avatar.textContent = "AI";

        const bubble = document.createElement("div");
        bubble.className = "message-bubble";

        const thinking = document.createElement("div");
        thinking.className = "thinking";
        const dots = document.createElement("span");
        dots.className = "thinking-dots";
        dots.setAttribute("aria-hidden", "true");
        for (let index = 0; index < 3; index += 1) {
            dots.append(document.createElement("span"));
        }
        const thinkingLabel = document.createElement("span");
        thinkingLabel.textContent = "Searching your documents…";
        thinking.append(dots, thinkingLabel);

        const answerWrap = document.createElement("div");
        answerWrap.className = "answer-wrap";
        answerWrap.hidden = true;

        const answerText = document.createElement("span");
        answerText.className = "answer-text";

        const cursor = document.createElement("span");
        cursor.className = "answer-cursor";
        cursor.setAttribute("aria-hidden", "true");
        cursor.hidden = true;

        answerWrap.append(answerText, cursor);
        bubble.append(thinking, answerWrap);
        row.append(avatar, bubble);
        elements.messages.append(row);

        return {
            row,
            bubble,
            thinking,
            answerWrap,
            answerText,
            cursor,
            hasText: false,
            failed: false,
            finalized: false,
            sourcesRendered: false,
            errorNote: null,
        };
    }

    function finalizeAssistantMessage(context) {
        if (context.finalized) {
            return;
        }
        context.finalized = true;
        context.cursor.hidden = true;
        context.thinking.hidden = true;
        if (!context.hasText && !context.failed) {
            context.answerWrap.hidden = true;
            const note = document.createElement("p");
            note.className = "message-note";
            note.textContent = "No answer was returned.";
            context.bubble.append(note);
        }
    }

    function showAssistantError(context, detail) {
        context.thinking.hidden = true;
        context.cursor.hidden = true;
        if (!context.hasText) {
            context.answerWrap.hidden = true;
        }
        if (context.errorNote) {
            context.errorNote.remove();
        }
        const note = document.createElement("div");
        note.className = "message-error";
        note.setAttribute("role", "alert");
        note.textContent = cleanMessage(detail, "The answer could not be completed.");
        context.bubble.append(note);
        context.errorNote = note;
    }

    function renderSources(context, sources) {
        if (context.sourcesRendered) {
            return;
        }
        context.sourcesRendered = true;

        const section = document.createElement("div");
        section.className = "sources";

        const title = document.createElement("p");
        title.className = "sources-title";
        title.textContent = sources.length ? `Sources (${sources.length})` : "Sources";
        section.append(title);

        if (!sources.length) {
            const note = document.createElement("p");
            note.className = "message-note";
            note.textContent = "No sources were cited.";
            section.append(note);
            context.bubble.append(section);
            return;
        }

        const list = document.createElement("div");
        list.className = "source-list";

        sources.forEach((source, index) => {
            if (!source || typeof source !== "object") {
                return;
            }
            const documentId = typeof source.document_id === "string" && source.document_id
                ? source.document_id
                : "unknown";
            const chunkIndex = Number.isInteger(source.chunk_index)
                ? source.chunk_index
                : null;
            const snippet = typeof source.snippet === "string" ? source.snippet : "";

            sourcePanelSeq += 1;
            const panelId = `source-panel-${sourcePanelSeq}`;

            const item = document.createElement("div");
            item.className = "source";

            const button = document.createElement("button");
            button.type = "button";
            button.className = "citation";
            button.setAttribute("aria-expanded", "false");
            button.setAttribute("aria-controls", panelId);

            const number = document.createElement("span");
            number.className = "citation-number";
            number.textContent = `[${index + 1}]`;

            const label = document.createElement("span");
            label.className = "citation-title";
            const shortId = documentId.length > 10
                ? `${documentId.slice(0, 8)}…`
                : documentId;
            label.textContent = chunkIndex === null
                ? `Document ${shortId}`
                : `Document ${shortId} · chunk ${chunkIndex}`;
            label.title = chunkIndex === null
                ? `Document ${documentId}`
                : `Document ${documentId}, chunk ${chunkIndex}`;

            const toggle = document.createElement("span");
            toggle.className = "citation-toggle";
            toggle.textContent = "View";

            button.append(number, label, toggle);

            const panel = document.createElement("div");
            panel.className = "source-panel";
            panel.id = panelId;
            panel.hidden = true;
            panel.textContent = snippet || "No snippet was provided.";

            button.addEventListener("click", () => {
                const expanded = button.getAttribute("aria-expanded") === "true";
                button.setAttribute("aria-expanded", expanded ? "false" : "true");
                panel.hidden = expanded;
                toggle.textContent = expanded ? "View" : "Hide";
            });

            item.append(button, panel);
            list.append(item);
        });

        section.append(list);
        context.bubble.append(section);
    }

    async function handleSend(event) {
        event.preventDefault();
        setAlert(elements.chatAlert, "");

        const questionText = elements.question.value.trim();
        if (!questionText) {
            updateSendButton();
            return;
        }
        if (questionText.length > MAX_QUESTION_LENGTH) {
            setAlert(
                elements.chatAlert,
                `Questions can be at most ${MAX_QUESTION_LENGTH} characters.`,
            );
            return;
        }
        if (isStreaming) {
            return;
        }
        if (!token) {
            expireSession("Your session expired. Please sign in again.");
            return;
        }

        elements.question.value = "";
        resizeQuestion();
        updateSendButton();

        appendUserMessage(questionText);
        const context = createAssistantMessage();
        scrollToBottom();

        const epoch = sessionEpoch;
        const controller = new AbortController();
        streamController = controller;
        setStreaming(true);

        try {
            await streamQuestion(
                questionText,
                {
                    onToken(text) {
                        if (!text) {
                            return;
                        }
                        context.thinking.hidden = true;
                        context.answerWrap.hidden = false;
                        context.cursor.hidden = false;
                        context.answerText.textContent += text;
                        context.hasText = true;
                        scrollToBottom();
                    },
                    onSources(sources) {
                        renderSources(context, sources);
                        scrollToBottom();
                    },
                    onDone() {
                        finalizeAssistantMessage(context);
                        scrollToBottom();
                    },
                    onError(detail) {
                        context.failed = true;
                        showAssistantError(context, detail);
                        scrollToBottom();
                    },
                },
                controller.signal,
            );
        } catch (error) {
            if (error && error.name === "AbortError") {
                return;
            }
            if (error instanceof ApiError && error.status === 401) {
                return;
            }
            const detail = error instanceof ApiError
                ? error.message
                : error && error.name === "TypeError"
                    ? "Could not reach the server. Check your connection and try again."
                    : cleanMessage(
                        error && error.message,
                        "Something went wrong while streaming the answer.",
                    );
            if (epoch === sessionEpoch && context.row.isConnected) {
                context.failed = true;
                showAssistantError(context, detail);
                scrollToBottom();
            }
        } finally {
            if (epoch === sessionEpoch) {
                if (streamController === controller) {
                    streamController = null;
                }
                if (context.row.isConnected) {
                    finalizeAssistantMessage(context);
                }
                setStreaming(false);
                updateSendButton();
            }
        }
    }

    /* ---------------------------------------------------------------- */
    /* Event wiring                                                      */
    /* ---------------------------------------------------------------- */

    elements.loginForm.addEventListener("submit", handleLoginSubmit);
    elements.logoutButton.addEventListener("click", handleLogout);

    elements.uploadButton.addEventListener("click", () => {
        if (uploadBusy) {
            return;
        }
        if (!token) {
            expireSession("Your session expired. Please sign in again.");
            return;
        }
        elements.fileInput.click();
    });
    elements.fileInput.addEventListener("change", () => {
        void handleFileSelected();
    });

    elements.composer.addEventListener("submit", (event) => {
        void handleSend(event);
    });

    elements.question.addEventListener("input", () => {
        resizeQuestion();
        updateSendButton();
    });

    elements.question.addEventListener("keydown", (event) => {
        if (
            event.key === "Enter" &&
            !event.shiftKey &&
            !event.isComposing &&
            !isStreaming
        ) {
            event.preventDefault();
            if (!elements.sendButton.disabled) {
                elements.composer.requestSubmit();
            }
        }
    });

    updateSendButton();
    void restoreSession();
})();
