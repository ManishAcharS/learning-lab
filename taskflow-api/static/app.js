/* TaskFlow AI — browser client
 *
 * The access token lives in sessionStorage for this tab only and is attached
 * automatically to protected API calls. Messages are rendered with textContent;
 * model and user text are never interpreted as HTML.
 */
(() => {
    "use strict";

    const TOKEN_KEY = "taskflow.ai.token";
    const EMAIL_KEY = "taskflow.ai.email";
    const MESSAGES_KEY = "taskflow.ai.messages";
    const MAX_PROMPT = 2000;
    const MAX_STORED_MESSAGES = 60;

    const $ = (id) => document.getElementById(id);

    const elements = {
        boot: $("boot-screen"),
        authView: $("auth-view"),
        appView: $("app-view"),
        authAlert: $("auth-alert"),
        authHeading: $("auth-heading"),
        authSubtitle: $("auth-subtitle"),
        loginTab: $("login-tab"),
        registerTab: $("register-tab"),
        loginForm: $("login-form"),
        registerForm: $("register-form"),
        loginEmail: $("login-email"),
        loginPassword: $("login-password"),
        registerEmail: $("register-email"),
        registerPassword: $("register-password"),
        registerConfirm: $("register-confirm"),
        loginSubmit: $("login-submit"),
        registerSubmit: $("register-submit"),
        sidebar: $("sidebar"),
        sidebarBackdrop: $("sidebar-backdrop"),
        menuButton: $("menu-button"),
        newChat: $("new-chat"),
        currentConversation: $("current-conversation"),
        conversationMeta: $("conversation-meta"),
        logoutButton: $("logout-button"),
        userEmail: $("user-email"),
        userAvatar: $("user-avatar"),
        clearChat: $("clear-chat"),
        chatScroll: $("chat-scroll"),
        emptyState: $("empty-state"),
        messages: $("messages"),
        typing: $("typing"),
        chatAlert: $("chat-alert"),
        composer: $("composer"),
        prompt: $("prompt"),
        charCount: $("char-count"),
        sendButton: $("send-button"),
        toast: $("toast"),
    };

    let token = readStorage(TOKEN_KEY);
    let userEmail = readStorage(EMAIL_KEY) || "";
    let messages = loadMessages();
    let isSending = false;
    let authBusy = false;
    let activeAuthMode = "login";
    let toastTimer = null;
    let sessionVersion = 0;

    class ApiError extends Error {
        constructor(status, message, data) {
            super(message);
            this.name = "ApiError";
            this.status = status;
            this.data = data || null;
        }
    }

    /* ---------------------------------------------------------------- */
    /* Storage helpers                                                   */
    /* ---------------------------------------------------------------- */

    function readStorage(key) {
        try {
            return window.sessionStorage.getItem(key);
        } catch {
            return null;
        }
    }

    function writeStorage(key, value) {
        try {
            window.sessionStorage.setItem(key, value);
        } catch {
            /* Storage can be unavailable; the in-memory session still works. */
        }
    }

    function removeStorage(key) {
        try {
            window.sessionStorage.removeItem(key);
        } catch {
            /* Ignore unavailable storage. */
        }
    }

    function loadMessages() {
        try {
            const parsed = JSON.parse(readStorage(MESSAGES_KEY) || "[]");
            if (!Array.isArray(parsed)) {
                return [];
            }
            return parsed
                .filter(
                    (message) =>
                        message &&
                        (message.role === "user" || message.role === "assistant") &&
                        typeof message.text === "string" &&
                        message.text.trim().length > 0
                )
                .slice(-MAX_STORED_MESSAGES)
                .map((message) => ({
                    role: message.role,
                    text: message.text,
                    at: Number.isFinite(message.at) ? message.at : Date.now(),
                }));
        } catch {
            return [];
        }
    }

    function saveMessages() {
        writeStorage(
            MESSAGES_KEY,
            JSON.stringify(messages.slice(-MAX_STORED_MESSAGES))
        );
    }

    /* ---------------------------------------------------------------- */
    /* API client                                                        */
    /* ---------------------------------------------------------------- */

    async function api(path, options = {}) {
        const {
            method = "GET",
            body,
            headers: extraHeaders,
            auth = true,
        } = options;
        const headers = new Headers(extraHeaders || {});

        if (auth && token) {
            headers.set("Authorization", `Bearer ${token}`);
        }

        let payload;
        if (body !== undefined) {
            if (body instanceof URLSearchParams || body instanceof FormData) {
                payload = body;
            } else {
                headers.set("Content-Type", "application/json");
                payload = JSON.stringify(body);
            }
        }

        let response;
        try {
            response = await fetch(path, {
                method,
                headers,
                body: payload,
                credentials: "same-origin",
            });
        } catch {
            throw new ApiError(
                0,
                "Cannot reach the TaskFlow API. Check your connection and try again."
            );
        }

        const text = await response.text();
        let data = null;
        if (text) {
            try {
                data = JSON.parse(text);
            } catch {
                data = null;
            }
        }

        if (!response.ok) {
            let detail = "";
            if (data && typeof data.detail === "string") {
                detail = data.detail;
            } else if (
                data &&
                data.error === "validation_error" &&
                Array.isArray(data.fields)
            ) {
                detail = formatValidationFields(data.fields);
            }
            if (!detail) {
                detail = defaultStatusMessage(response.status);
            }
            throw new ApiError(response.status, detail, data);
        }

        return data;
    }

    function formatValidationFields(fields) {
        const first = fields.find(
            (field) => field && typeof field.message === "string"
        );
        if (!first) {
            return "Please check the form and try again.";
        }
        const message = first.message.replace(/^Value error,\s*/i, "");
        return first.field ? `${first.field}: ${message}` : message;
    }

    function defaultStatusMessage(status) {
        switch (status) {
            case 401:
                return "Your session has expired. Please sign in again.";
            case 409:
                return "That email is already registered.";
            case 422:
                return "Please check the form and try again.";
            case 429:
                return "Too many requests. Wait a moment and try again.";
            case 502:
                return "TaskFlow AI is temporarily unavailable. Please try again.";
            case 503:
                return "TaskFlow AI is not configured right now.";
            case 504:
                return "TaskFlow AI took too long to respond. Please try again.";
            default:
                return "Something went wrong. Please try again.";
        }
    }

    /* ---------------------------------------------------------------- */
    /* Alerts and toasts                                                */
    /* ---------------------------------------------------------------- */

    function showAlert(element, message, tone = "error") {
        element.textContent = message;
        element.className = `alert ${element.classList.contains("alert--chat") ? "alert--chat" : "alert--auth"} is-${tone}`;
        element.hidden = false;
    }

    function hideAlert(element) {
        element.textContent = "";
        element.hidden = true;
    }

    function showAuthAlert(message, tone = "error") {
        showAlert(elements.authAlert, message, tone);
    }

    function showChatAlert(message, tone = "error") {
        showAlert(elements.chatAlert, message, tone);
    }

    function toast(message) {
        elements.toast.textContent = message;
        elements.toast.hidden = false;
        if (toastTimer) {
            window.clearTimeout(toastTimer);
        }
        toastTimer = window.setTimeout(() => {
            elements.toast.hidden = true;
        }, 2400);
    }

    /* ---------------------------------------------------------------- */
    /* Authentication                                                    */
    /* ---------------------------------------------------------------- */

    function clearStoredAuth() {
        token = null;
        userEmail = "";
        removeStorage(TOKEN_KEY);
        removeStorage(EMAIL_KEY);
    }

    function clearStoredMessages() {
        messages = [];
        removeStorage(MESSAGES_KEY);
    }

    function setAuthMode(mode, { focus = false } = {}) {
        activeAuthMode = mode;
        const isLogin = mode === "login";

        elements.loginForm.hidden = !isLogin;
        elements.registerForm.hidden = isLogin;
        elements.loginTab.classList.toggle("is-active", isLogin);
        elements.registerTab.classList.toggle("is-active", !isLogin);
        elements.loginTab.setAttribute("aria-selected", String(isLogin));
        elements.registerTab.setAttribute("aria-selected", String(!isLogin));
        elements.loginTab.tabIndex = isLogin ? 0 : -1;
        elements.registerTab.tabIndex = isLogin ? -1 : 0;

        elements.authHeading.textContent = isLogin
            ? "Welcome back"
            : "Create your account";
        elements.authSubtitle.textContent = isLogin
            ? "Sign in to continue to your workspace."
            : "Start planning with TaskFlow AI in a few seconds.";
        hideAlert(elements.authAlert);

        if (focus) {
            window.requestAnimationFrame(() => {
                (isLogin ? elements.loginEmail : elements.registerEmail).focus();
            });
        }
    }

    function showAuth(message = "", tone = "error", { focus = true } = {}) {
        elements.boot.hidden = true;
        elements.appView.hidden = true;
        elements.appView.classList.remove("sidebar-open");
        elements.sidebarBackdrop.hidden = true;
        elements.authView.hidden = false;
        closeSidebar();
        setAuthMode("login", { focus: false });
        if (message) {
            showAuthAlert(message, tone);
        }
        if (focus) {
            window.requestAnimationFrame(() => elements.loginEmail.focus());
        }
    }

    function showWorkspace() {
        elements.boot.hidden = true;
        elements.authView.hidden = true;
        elements.appView.hidden = false;
        elements.userEmail.textContent = userEmail || "Signed in";
        elements.userAvatar.textContent = (userEmail || "T")
            .charAt(0)
            .toUpperCase();
        renderMessages();
        updateConversationMeta();
        updateComposer();
    }

    function setAuthBusy(busy) {
        authBusy = busy;
        const button = activeAuthMode === "login"
            ? elements.loginSubmit
            : elements.registerSubmit;
        button.disabled = busy;
        button.classList.toggle("is-busy", busy);
    }

    async function loginWithCredentials(email, password) {
        const form = new URLSearchParams();
        form.set("username", email);
        form.set("password", password);

        const data = await api("/auth/login", {
            method: "POST",
            body: form,
            auth: false,
        });

        if (!data || typeof data.access_token !== "string" || !data.access_token) {
            throw new ApiError(502, "The sign-in response was invalid. Please try again.");
        }
        return data.access_token;
    }

    function beginSession(accessToken, email) {
        sessionVersion += 1;
        setSending(false);
        token = accessToken;
        userEmail = email;
        writeStorage(TOKEN_KEY, accessToken);
        writeStorage(EMAIL_KEY, email);
        hideAlert(elements.authAlert);
        elements.loginPassword.value = "";
        elements.registerPassword.value = "";
        elements.registerConfirm.value = "";
        showWorkspace();
        toast("Signed in");
    }

    async function handleLogin(event) {
        event.preventDefault();
        if (authBusy) {
            return;
        }

        const email = elements.loginEmail.value.trim();
        const password = elements.loginPassword.value;

        hideAlert(elements.authAlert);
        if (!email) {
            showAuthAlert("Enter your email address.");
            elements.loginEmail.focus();
            return;
        }
        if (!password) {
            showAuthAlert("Enter your password.");
            elements.loginPassword.focus();
            return;
        }

        setAuthBusy(true);
        try {
            const accessToken = await loginWithCredentials(email, password);
            beginSession(accessToken, email);
        } catch (error) {
            if (error.status === 401) {
                showAuthAlert("Incorrect email or password. Please try again.");
            } else if (error.status === 429) {
                showAuthAlert("Too many sign-in attempts. Wait a minute, then try again.");
            } else {
                showAuthAlert(error.message || defaultStatusMessage(error.status));
            }
        } finally {
            setAuthBusy(false);
        }
    }

    async function handleRegister(event) {
        event.preventDefault();
        if (authBusy) {
            return;
        }

        const email = elements.registerEmail.value.trim();
        const password = elements.registerPassword.value;
        const confirm = elements.registerConfirm.value;

        hideAlert(elements.authAlert);
        if (!email) {
            showAuthAlert("Enter your email address.");
            elements.registerEmail.focus();
            return;
        }
        if (password.length < 8 || password.length > 128) {
            showAuthAlert("Use a password between 8 and 128 characters.");
            elements.registerPassword.focus();
            return;
        }
        if (!password.trim()) {
            showAuthAlert("Password must not be blank.");
            elements.registerPassword.focus();
            return;
        }
        if (password !== confirm) {
            showAuthAlert("The passwords do not match.");
            elements.registerConfirm.focus();
            return;
        }

        setAuthBusy(true);
        try {
            await api("/auth/register", {
                method: "POST",
                body: { email, password },
                auth: false,
            });
            // Registration succeeded; sign the new account in immediately.
            const accessToken = await loginWithCredentials(email, password);
            beginSession(accessToken, email);
        } catch (error) {
            if (error.status === 409) {
                showAuthAlert(
                    "An account with that email already exists. Try signing in instead."
                );
            } else if (error.status === 422) {
                showAuthAlert(error.message);
            } else if (error.status === 429) {
                showAuthAlert("Too many attempts. Wait a minute, then try again.");
            } else {
                showAuthAlert(error.message || defaultStatusMessage(error.status));
            }
        } finally {
            setAuthBusy(false);
        }
    }

    function handleLogout() {
        sessionVersion += 1;
        setSending(false);
        clearStoredAuth();
        clearStoredMessages();
        elements.messages.replaceChildren();
        elements.emptyState.hidden = false;
        elements.typing.hidden = true;
        hideAlert(elements.chatAlert);
        elements.prompt.value = "";
        updateConversationMeta();
        updateComposer();
        showAuth("You have been signed out.", "info", { focus: false });
    }

    function expireSession() {
        sessionVersion += 1;
        setSending(false);
        clearStoredAuth();
        clearStoredMessages();
        elements.messages.replaceChildren();
        elements.emptyState.hidden = false;
        elements.typing.hidden = true;
        hideAlert(elements.chatAlert);
        elements.prompt.value = "";
        updateConversationMeta();
        updateComposer();
        showAuth("Your session expired. Please sign in again.", "info");
    }

    /* ---------------------------------------------------------------- */
    /* Conversations                                                     */
    /* ---------------------------------------------------------------- */

    function formatTime(timestamp) {
        try {
            return new Intl.DateTimeFormat(undefined, {
                hour: "numeric",
                minute: "2-digit",
            }).format(new Date(timestamp));
        } catch {
            return "";
        }
    }

    function createMessageElement(message) {
        const article = document.createElement("article");
        article.className = `message message--${message.role}`;

        const avatar = document.createElement("span");
        avatar.className = `message-avatar message-avatar--${message.role}`;
        avatar.setAttribute("aria-hidden", "true");
        avatar.textContent = message.role === "user" ? "You" : "AI";

        const body = document.createElement("div");
        body.className = "message-body";

        const bubble = document.createElement("div");
        bubble.className = "message-bubble";
        bubble.textContent = message.text;

        const meta = document.createElement("span");
        meta.className = "message-meta";
        const speaker = message.role === "user" ? "You" : "TaskFlow AI";
        const time = formatTime(message.at);
        meta.textContent = time ? `${speaker} · ${time}` : speaker;

        body.append(bubble, meta);
        article.append(avatar, body);
        return article;
    }

    function updateConversationMeta() {
        if (messages.length === 0) {
            elements.conversationMeta.textContent = "No messages yet";
            return;
        }
        elements.conversationMeta.textContent = `${messages.length} ${
            messages.length === 1 ? "message" : "messages"
        }`;
    }

    function renderMessages() {
        elements.messages.replaceChildren();
        const fragment = document.createDocumentFragment();
        for (const message of messages) {
            fragment.append(createMessageElement(message));
        }
        elements.messages.append(fragment);
        elements.emptyState.hidden = messages.length > 0;
        updateConversationMeta();
    }

    function appendMessage(message) {
        messages.push(message);
        if (messages.length > MAX_STORED_MESSAGES) {
            messages = messages.slice(-MAX_STORED_MESSAGES);
        }
        saveMessages();
        elements.emptyState.hidden = true;
        elements.messages.append(createMessageElement(message));
        updateConversationMeta();
    }

    function clearConversation({ announce = true } = {}) {
        if (isSending) {
            toast("Wait for the current response first.");
            return;
        }
        messages = [];
        removeStorage(MESSAGES_KEY);
        elements.messages.replaceChildren();
        elements.emptyState.hidden = false;
        elements.typing.hidden = true;
        hideAlert(elements.chatAlert);
        updateConversationMeta();
        elements.prompt.focus();
        if (announce) {
            toast("Conversation cleared");
        }
    }

    function scrollToBottom() {
        window.requestAnimationFrame(() => {
            elements.chatScroll.scrollTop = elements.chatScroll.scrollHeight;
        });
    }

    /* ---------------------------------------------------------------- */
    /* Composer                                                          */
    /* ---------------------------------------------------------------- */

    function autoGrowPrompt() {
        elements.prompt.style.height = "auto";
        elements.prompt.style.height = `${Math.min(elements.prompt.scrollHeight, 180)}px`;
    }

    function updateComposer() {
        const length = elements.prompt.value.length;
        elements.charCount.textContent = `${length} / ${MAX_PROMPT}`;
        elements.charCount.classList.toggle("is-near-limit", length >= MAX_PROMPT - 200);
        elements.sendButton.disabled =
            isSending || elements.prompt.value.trim().length === 0;
        autoGrowPrompt();
    }

    function setSending(sending) {
        isSending = sending;
        elements.composer.setAttribute("aria-busy", String(sending));
        elements.typing.hidden = !sending;
        elements.clearChat.disabled = sending;
        elements.newChat.disabled = sending;
        updateComposer();
    }

    async function sendPrompt(text) {
        if (isSending) {
            return;
        }
        const prompt = text.trim();
        if (!prompt) {
            elements.prompt.focus();
            return;
        }
        if (!token) {
            expireSession();
            return;
        }

        hideAlert(elements.chatAlert);
        appendMessage({ role: "user", text: prompt, at: Date.now() });
        elements.prompt.value = "";
        updateComposer();
        setSending(true);
        scrollToBottom();
        const requestVersion = sessionVersion;

        try {
            const data = await api("/ai/ask", {
                method: "POST",
                body: { prompt },
            });
            if (requestVersion !== sessionVersion) {
                return;
            }
            if (!data || typeof data.answer !== "string" || !data.answer.trim()) {
                throw new ApiError(
                    502,
                    "TaskFlow AI returned an empty response. Please try again."
                );
            }
            appendMessage({
                role: "assistant",
                text: data.answer.trim(),
                at: Date.now(),
            });
            scrollToBottom();
        } catch (error) {
            if (requestVersion !== sessionVersion) {
                return;
            }
            handleChatError(error);
        } finally {
            if (requestVersion === sessionVersion) {
                setSending(false);
                if (token) {
                    elements.prompt.focus();
                }
            }
        }
    }

    function handleChatError(error) {
        if (error.status === 401) {
            expireSession();
            return;
        }

        let message;
        switch (error.status) {
            case 0:
                message = error.message;
                break;
            case 422:
                message = `That message could not be sent. ${error.message}`;
                break;
            case 429:
                message = "You are sending messages too quickly. Wait a moment and try again.";
                break;
            case 502:
                message = "TaskFlow AI is temporarily unavailable. Your message was not answered — please try again.";
                break;
            case 503:
                message = "TaskFlow AI is not configured right now. Contact the administrator.";
                break;
            case 504:
                message = "TaskFlow AI took too long to respond. Please try again.";
                break;
            default:
                message = error.message || defaultStatusMessage(error.status);
        }
        showChatAlert(message, "error");
        scrollToBottom();
    }

    function handleComposerSubmit(event) {
        event.preventDefault();
        sendPrompt(elements.prompt.value);
    }

    function handlePromptKeydown(event) {
        if (
            event.key === "Enter" &&
            !event.shiftKey &&
            !event.isComposing
        ) {
            event.preventDefault();
            if (!elements.sendButton.disabled) {
                sendPrompt(elements.prompt.value);
            }
        }
    }

    /* ---------------------------------------------------------------- */
    /* Sidebar                                                           */
    /* ---------------------------------------------------------------- */

    function openSidebar() {
        elements.appView.classList.add("sidebar-open");
        elements.sidebarBackdrop.hidden = false;
        elements.menuButton.setAttribute("aria-expanded", "true");
        elements.menuButton.setAttribute("aria-label", "Close navigation");
        const firstAction = elements.newChat;
        window.requestAnimationFrame(() => firstAction.focus());
    }

    function closeSidebar({ restoreFocus = false } = {}) {
        const wasOpen = elements.appView.classList.contains("sidebar-open");
        elements.appView.classList.remove("sidebar-open");
        elements.sidebarBackdrop.hidden = true;
        elements.menuButton.setAttribute("aria-expanded", "false");
        elements.menuButton.setAttribute("aria-label", "Open navigation");
        if (wasOpen && restoreFocus) {
            elements.menuButton.focus();
        }
    }

    function toggleSidebar() {
        if (elements.appView.classList.contains("sidebar-open")) {
            closeSidebar({ restoreFocus: true });
        } else {
            openSidebar();
        }
    }

    /* ---------------------------------------------------------------- */
    /* Boot                                                              */
    /* ---------------------------------------------------------------- */

    function bindEvents() {
        elements.loginForm.addEventListener("submit", handleLogin);
        elements.registerForm.addEventListener("submit", handleRegister);

        elements.loginTab.addEventListener("click", () => setAuthMode("login", { focus: true }));
        elements.registerTab.addEventListener("click", () => setAuthMode("register", { focus: true }));
        elements.loginTab.parentElement.addEventListener("keydown", (event) => {
            if (event.key === "ArrowRight" || event.key === "ArrowLeft") {
                event.preventDefault();
                setAuthMode(activeAuthMode === "login" ? "register" : "login", {
                    focus: true,
                });
            }
        });

        elements.composer.addEventListener("submit", handleComposerSubmit);
        elements.prompt.addEventListener("input", updateComposer);
        elements.prompt.addEventListener("keydown", handlePromptKeydown);

        elements.logoutButton.addEventListener("click", handleLogout);
        elements.clearChat.addEventListener("click", () => clearConversation());
        elements.newChat.addEventListener("click", () => {
            closeSidebar();
            clearConversation({ announce: false });
            toast("Started a new conversation");
        });

        elements.menuButton.addEventListener("click", toggleSidebar);
        elements.sidebarBackdrop.addEventListener("click", () => closeSidebar({ restoreFocus: true }));
        elements.currentConversation.addEventListener("click", () => closeSidebar());

        for (const button of document.querySelectorAll("[data-prompt]")) {
            button.addEventListener("click", () => {
                closeSidebar();
                sendPrompt(button.dataset.prompt || "");
            });
        }

        document.addEventListener("keydown", (event) => {
            if (event.key === "Escape") {
                closeSidebar({ restoreFocus: true });
            }
        });

        window.addEventListener("resize", () => {
            if (window.innerWidth > 980) {
                closeSidebar();
            }
        });
    }

    async function boot() {
        bindEvents();
        setAuthMode("login", { focus: false });
        updateComposer();

        if (!token) {
            showAuth("", "error", { focus: false });
            return;
        }

        try {
            const profile = await api("/auth/me");
            if (!profile || typeof profile.email !== "string") {
                throw new ApiError(401, "Your session has expired. Please sign in again.");
            }
            userEmail = profile.email;
            writeStorage(EMAIL_KEY, userEmail);
            showWorkspace();
        } catch (error) {
            if (error.status === 401) {
                clearStoredAuth();
                clearStoredMessages();
                elements.messages.replaceChildren();
                elements.emptyState.hidden = false;
                updateConversationMeta();
                showAuth("Your session expired. Please sign in again.", "info", {
                    focus: false,
                });
            } else {
                // Keep the token: the API may simply be unreachable right now.
                showWorkspace();
                showChatAlert(
                    "We could not verify your session. Check your connection, then try sending a message.",
                    "error"
                );
            }
        }
    }

    boot();
})();
