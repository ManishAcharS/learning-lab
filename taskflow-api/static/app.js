/* TaskFlow AI — browser client
 *
 * The access token lives in sessionStorage for this tab only and is attached
 * automatically to protected API calls. Assistant answers are parsed from a
 * small, safe Markdown subset into DOM text nodes; model and user text are
 * never assigned to innerHTML. Conversations are stored in localStorage and
 * are never sent to the server.
 */
(() => {
    "use strict";

    const TOKEN_KEY = "taskflow.ai.token";
    const EMAIL_KEY = "taskflow.ai.email";
    const THEME_KEY = "taskflow.ai.theme";
    const HISTORY_KEY_PREFIX = "taskflow.ai.history.v1";
    const MAX_PROMPT = 2000;
    const MAX_STORED_MESSAGES = 60;
    const MAX_CONVERSATIONS = 50;
    const SVG_NS = "http://www.w3.org/2000/svg";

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
        navTasks: $("nav-tasks"),
        navAssistant: $("nav-assistant"),
        sidebarTaskInfo: $("sidebar-task-info"),
        sidebarAssistantTools: $("sidebar-assistant-tools"),
        sidebarTaskCount: $("sidebar-task-count"),
        workspaceHeading: $("workspace-heading"),
        workspaceSubtitle: $("workspace-subtitle"),
        newChat: $("new-chat"),
        conversationList: $("conversation-list"),
        logoutButton: $("logout-button"),
        userEmail: $("user-email"),
        userAvatar: $("user-avatar"),
        clearChat: $("clear-chat"),
        tasksView: $("tasks-view"),
        assistantView: $("assistant-view"),
        taskForm: $("task-form"),
        taskFormTitle: $("task-form-title"),
        taskTitle: $("task-title"),
        taskDescription: $("task-description"),
        taskSubmit: $("task-submit"),
        taskCancel: $("task-cancel"),
        taskModeBadge: $("task-mode-badge"),
        taskAlert: $("task-alert"),
        tasksAlert: $("tasks-alert"),
        tasksLoading: $("tasks-loading"),
        tasksEmpty: $("tasks-empty"),
        taskList: $("task-list"),
        taskCount: $("task-count"),
        tasksRefresh: $("tasks-refresh"),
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
    let conversations = [];
    let activeConversationId = null;
    let tasks = [];
    let tasksLoaded = false;
    let tasksLoading = false;
    let taskBusy = false;
    let taskActionIds = new Set();
    let editingTaskId = null;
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

    function readLocal(key) {
        try {
            return window.localStorage.getItem(key);
        } catch {
            return null;
        }
    }

    function writeLocal(key, value) {
        try {
            window.localStorage.setItem(key, value);
        } catch {
            /* Private browsing or a full quota leaves the session usable. */
        }
    }

    /* ---------------------------------------------------------------- */
    /* Theme                                                             */
    /* ---------------------------------------------------------------- */

    function applyTheme(theme, { persist = false } = {}) {
        const isDark = theme === "dark";
        document.documentElement.dataset.theme = isDark ? "dark" : "light";

        const meta = document.querySelector('meta[name="theme-color"]');
        if (meta) {
            meta.content = isDark ? "#121319" : "#f6f7fb";
        }

        const label = isDark ? "Switch to light mode" : "Switch to dark mode";
        for (const button of document.querySelectorAll("[data-theme-toggle]")) {
            button.setAttribute("aria-label", label);
            button.setAttribute("aria-pressed", String(isDark));
            button.title = label;
        }

        if (persist) {
            writeLocal(THEME_KEY, isDark ? "dark" : "light");
        }
    }

    function initTheme() {
        const stored = readLocal(THEME_KEY);
        const prefersDark =
            typeof window.matchMedia === "function" &&
            window.matchMedia("(prefers-color-scheme: dark)").matches;
        const theme =
            stored === "dark" ||
            (stored !== "light" && stored !== "dark" && prefersDark)
                ? "dark"
                : "light";
        applyTheme(theme);
    }

    function toggleTheme() {
        const next =
            document.documentElement.dataset.theme === "dark" ? "light" : "dark";
        applyTheme(next, { persist: true });
    }

    /* ---------------------------------------------------------------- */
    /* Conversation history (localStorage, this browser only)            */
    /* ---------------------------------------------------------------- */

    function historyKey() {
        return `${HISTORY_KEY_PREFIX}:${(userEmail || "guest").toLowerCase()}`;
    }

    function activeHistoryKey() {
        return `${HISTORY_KEY_PREFIX}.active:${(
            userEmail || "guest"
        ).toLowerCase()}`;
    }

    function newConversationId() {
        if (
            window.crypto &&
            typeof window.crypto.randomUUID === "function"
        ) {
            return window.crypto.randomUUID();
        }
        return `c-${Date.now().toString(36)}-${Math.random()
            .toString(36)
            .slice(2, 10)}`;
    }

    function createConversation() {
        return {
            id: newConversationId(),
            title: "New conversation",
            createdAt: Date.now(),
            updatedAt: Date.now(),
            messages: [],
        };
    }

    function currentConversation() {
        return (
            conversations.find(
                (conversation) => conversation.id === activeConversationId
            ) || null
        );
    }

    function currentMessages() {
        const conversation = currentConversation();
        return conversation ? conversation.messages : [];
    }

    function normalizeMessage(message) {
        if (
            !message ||
            (message.role !== "user" && message.role !== "assistant") ||
            typeof message.text !== "string" ||
            !message.text.trim()
        ) {
            return null;
        }
        const normalized = {
            role: message.role,
            text: message.text,
            at: Number.isFinite(message.at) ? message.at : Date.now(),
        };
        if (message.role === "assistant") {
            normalized.sourceRefs = Array.isArray(message.sourceRefs)
                ? message.sourceRefs
                      .filter(
                          (reference) =>
                              typeof reference === "string" &&
                              reference.trim().length > 0
                      )
                      .map((reference) => reference.trim())
                : [];
            normalized.uncertainty =
                typeof message.uncertainty === "string"
                    ? message.uncertainty.trim()
                    : "";
        }
        return normalized;
    }

    function normalizeConversation(value) {
        if (!value || typeof value !== "object") {
            return null;
        }
        const messages = Array.isArray(value.messages)
            ? value.messages
                  .map(normalizeMessage)
                  .filter(Boolean)
                  .slice(-MAX_STORED_MESSAGES)
            : [];
        return {
            id:
                typeof value.id === "string" && value.id
                    ? value.id
                    : newConversationId(),
            title:
                typeof value.title === "string" && value.title.trim()
                    ? value.title.trim()
                    : deriveTitle(messages),
            createdAt: Number.isFinite(value.createdAt)
                ? value.createdAt
                : Date.now(),
            updatedAt: Number.isFinite(value.updatedAt)
                ? value.updatedAt
                : Date.now(),
            messages,
        };
    }

    function readConversations() {
        try {
            const parsed = JSON.parse(readLocal(historyKey()) || "[]");
            if (!Array.isArray(parsed)) {
                return [];
            }
            return parsed
                .map(normalizeConversation)
                .filter(Boolean)
                .slice(-MAX_CONVERSATIONS);
        } catch {
            return [];
        }
    }

    function persistHistory() {
        let keep = conversations.filter(
            (conversation) =>
                conversation.messages.length > 0 ||
                conversation.id === activeConversationId
        );
        if (keep.length > MAX_CONVERSATIONS) {
            const active = keep.find(
                (conversation) => conversation.id === activeConversationId
            );
            keep = keep.slice(-MAX_CONVERSATIONS);
            if (active && !keep.includes(active)) {
                keep[0] = active;
            }
        }
        conversations = keep;
        writeLocal(historyKey(), JSON.stringify(keep));
        if (activeConversationId) {
            writeLocal(activeHistoryKey(), activeConversationId);
        }
    }

    function loadHistoryForUser() {
        conversations = readConversations();
        const storedActive = readLocal(activeHistoryKey());
        if (
            storedActive &&
            conversations.some(
                (conversation) => conversation.id === storedActive
            )
        ) {
            activeConversationId = storedActive;
        } else {
            const newest = [...conversations].sort(
                (a, b) => b.updatedAt - a.updatedAt
            )[0];
            activeConversationId = newest ? newest.id : null;
        }

        if (!conversations.length) {
            const conversation = createConversation();
            conversations.push(conversation);
            activeConversationId = conversation.id;
        }
        persistHistory();
    }

    function resetHistoryState() {
        /* Keep the browser's saved copy; only the visible session is cleared. */
        conversations = [];
        activeConversationId = null;
    }

    function deriveTitle(messages) {
        const firstUser = messages.find((message) => message.role === "user");
        if (!firstUser) {
            return "New conversation";
        }
        const text = firstUser.text.replace(/\s+/g, " ").trim();
        return text.length > 46 ? `${text.slice(0, 46).trimEnd()}…` : text;
    }

    function formatCount(count) {
        if (count === 0) {
            return "No messages yet";
        }
        return `${count} ${count === 1 ? "message" : "messages"}`;
    }

    function conversationIcon() {
        const span = document.createElement("span");
        span.className = "conversation-icon";
        span.setAttribute("aria-hidden", "true");
        const svg = document.createElementNS(SVG_NS, "svg");
        svg.setAttribute("viewBox", "0 0 24 24");
        svg.setAttribute("fill", "none");
        svg.setAttribute("stroke", "currentColor");
        svg.setAttribute("stroke-width", "1.9");
        svg.setAttribute("stroke-linecap", "round");
        svg.setAttribute("stroke-linejoin", "round");
        const path = document.createElementNS(SVG_NS, "path");
        path.setAttribute(
            "d",
            "M21 11.5a8.4 8.4 0 01-9 8.4 9 9 0 01-3.8-.8L3 21l1.9-5A8.4 8.4 0 0112 3a8.4 8.4 0 019 8.5z"
        );
        svg.append(path);
        span.append(svg);
        return span;
    }

    function renderConversationList() {
        if (!elements.conversationList) {
            return;
        }
        elements.conversationList.replaceChildren();
        const sorted = [...conversations].sort(
            (a, b) => b.updatedAt - a.updatedAt
        );

        for (const conversation of sorted) {
            const item = document.createElement("div");
            item.className = "conversation-item";

            const button = document.createElement("button");
            button.type = "button";
            button.className = "conversation";
            if (conversation.id === activeConversationId) {
                button.classList.add("is-active");
                button.setAttribute("aria-current", "true");
            }

            const copy = document.createElement("span");
            copy.className = "conversation-copy";
            const title = document.createElement("span");
            title.className = "conversation-title";
            title.textContent = conversation.title || "New conversation";
            const meta = document.createElement("span");
            meta.className = "conversation-meta";
            meta.textContent = formatCount(conversation.messages.length);
            copy.append(title, meta);
            button.append(conversationIcon(), copy);
            button.addEventListener("click", () => {
                selectConversation(conversation.id);
            });

            const remove = document.createElement("button");
            remove.type = "button";
            remove.className = "conversation-delete";
            remove.setAttribute(
                "aria-label",
                `Delete conversation: ${conversation.title || "New conversation"}`
            );
            remove.title = "Delete conversation";
            remove.textContent = "×";
            remove.addEventListener("click", (event) => {
                event.stopPropagation();
                deleteConversation(conversation.id);
            });

            item.append(button, remove);
            elements.conversationList.append(item);
        }
    }

    function selectConversation(id) {
        if (id === activeConversationId) {
            closeSidebar();
            return;
        }
        if (isSending) {
            toast("Wait for the current response first.");
            return;
        }
        const conversation = conversations.find(
            (candidate) => candidate.id === id
        );
        if (!conversation) {
            return;
        }
        activeConversationId = id;
        persistHistory();
        hideAlert(elements.chatAlert);
        renderMessages();
        renderConversationList();
        closeSidebar();
        elements.prompt.focus();
    }

    function deleteConversation(id) {
        if (isSending) {
            toast("Wait for the current response first.");
            return;
        }
        const index = conversations.findIndex(
            (conversation) => conversation.id === id
        );
        if (index === -1) {
            return;
        }
        conversations.splice(index, 1);

        if (activeConversationId === id) {
            const next = [...conversations].sort(
                (a, b) => b.updatedAt - a.updatedAt
            )[0];
            if (next) {
                activeConversationId = next.id;
            } else {
                const conversation = createConversation();
                conversations.push(conversation);
                activeConversationId = conversation.id;
            }
            hideAlert(elements.chatAlert);
            renderMessages();
        }

        persistHistory();
        renderConversationList();
        toast("Conversation deleted");
    }

    function startNewConversation() {
        if (isSending) {
            toast("Wait for the current response first.");
            return;
        }
        const current = currentConversation();
        if (current && current.messages.length === 0) {
            closeSidebar();
            elements.prompt.focus();
            return;
        }

        const conversation = createConversation();
        conversations.push(conversation);
        activeConversationId = conversation.id;
        persistHistory();
        hideAlert(elements.chatAlert);
        renderMessages();
        renderConversationList();
        closeSidebar();
        elements.prompt.focus();
        toast("Started a new conversation");
    }

    /* ---------------------------------------------------------------- */
    /* Safe Markdown rendering                                           */
    /* ---------------------------------------------------------------- */

    const NAMED_ENTITIES = {
        amp: "&",
        lt: "<",
        gt: ">",
        quot: '"',
        apos: "'",
        nbsp: " ",
    };

    function decodeEntities(text) {
        return text.replace(
            /&(#x[0-9a-f]+|#[0-9]+|[a-z][a-z0-9]+);/gi,
            (match, entity) => {
                const lower = entity.toLowerCase();
                let code = null;
                if (lower.startsWith("#x")) {
                    code = Number.parseInt(lower.slice(2), 16);
                } else if (lower.startsWith("#")) {
                    code = Number.parseInt(lower.slice(1), 10);
                }
                if (code !== null) {
                    return Number.isFinite(code) && code >= 1 && code <= 0x10ffff
                        ? String.fromCodePoint(code)
                        : match;
                }
                return Object.prototype.hasOwnProperty.call(
                    NAMED_ENTITIES,
                    lower
                )
                    ? NAMED_ENTITIES[lower]
                    : match;
            }
        );
    }

    function normalizeMarkdownText(source) {
        let text = String(source ?? "");
        text = text.replace(/\r\n?/g, "\n");
        text = decodeEntities(text);
        /* Undo escapes that models add before Markdown punctuation. */
        text = text.replace(/\\([\\`*_{}\[\]()#+\-.!>|~])/g, "$1");
        text = text.replace(/ /g, " ");
        text = text.replace(/\n{3,}/g, "\n\n");
        return text;
    }

    function appendTextWithBreaks(parent, text) {
        const parts = text.split("\n");
        parts.forEach((part, index) => {
            if (index > 0) {
                parent.append(document.createElement("br"));
            }
            if (part) {
                parent.append(document.createTextNode(part));
            }
        });
    }

    const INLINE_TOKEN =
        /(\*\*[^*\n]+\*\*|__[^_\n]+__|~~[^~\n]+~~|\*[^*\n]+\*|_[^_\n]+_)/;

    function appendEmphasis(parent, text) {
        let rest = text;
        while (rest) {
            const match = rest.match(INLINE_TOKEN);
            if (!match || match.index === undefined) {
                appendTextWithBreaks(parent, rest);
                break;
            }
            if (match.index > 0) {
                appendTextWithBreaks(parent, rest.slice(0, match.index));
            }
            const token = match[0];
            let element;
            if (token.startsWith("**") || token.startsWith("__")) {
                element = document.createElement("strong");
                appendEmphasis(element, token.slice(2, -2));
            } else if (token.startsWith("~~")) {
                element = document.createElement("del");
                appendEmphasis(element, token.slice(2, -2));
            } else {
                element = document.createElement("em");
                appendEmphasis(element, token.slice(1, -1));
            }
            parent.append(element);
            rest = rest.slice(match.index + token.length);
        }
    }

    function appendInline(parent, text) {
        const parts = text.split(/(`[^`\n]+`)/g);
        for (const part of parts) {
            if (!part) {
                continue;
            }
            if (
                part.length >= 2 &&
                part.startsWith("`") &&
                part.endsWith("`")
            ) {
                const code = document.createElement("code");
                code.textContent = part.slice(1, -1);
                parent.append(code);
            } else {
                appendEmphasis(parent, part);
            }
        }
    }

    function renderListItemContent(item, text) {
        const task = text.match(/^\[( |x|X)\]\s+(.*)$/);
        if (!task) {
            appendInline(item, text);
            return;
        }
        item.classList.add("task-item");
        const box = document.createElement("span");
        box.className = "task-box";
        box.setAttribute("aria-hidden", "true");
        if (task[1].toLowerCase() === "x") {
            box.classList.add("is-checked");
            box.textContent = "✓";
        }
        const label = document.createElement("span");
        label.className = "task-label";
        appendInline(label, task[2]);
        item.append(box, label);
    }

    function listItemMatch(line) {
        const ordered = line.match(/^(\s*)(\d{1,9})[.)]\s+(.*)$/);
        if (ordered) {
            return {
                ordered: true,
                indent: ordered[1].replace(/\t/g, "    ").length,
                text: ordered[3],
            };
        }
        const unordered = line.match(/^(\s*)[-*+]\s+(.*)$/);
        if (unordered) {
            return {
                ordered: false,
                indent: unordered[1].replace(/\t/g, "    ").length,
                text: unordered[2],
            };
        }
        return null;
    }

    function buildList(items, index, indent) {
        const first = items[index];
        const list = document.createElement(first.ordered ? "ol" : "ul");
        while (index < items.length) {
            const entry = items[index];
            if (entry.indent !== indent || entry.ordered !== first.ordered) {
                break;
            }
            const item = document.createElement("li");
            renderListItemContent(item, entry.text);
            index += 1;
            if (index < items.length && items[index].indent > indent) {
                const child = buildList(items, index, items[index].indent);
                item.append(child.element);
                index = child.nextIndex;
            }
            list.append(item);
        }
        return { element: list, nextIndex: index };
    }

    function parseList(lines, startIndex) {
        const items = [];
        let index = startIndex;
        while (index < lines.length) {
            const match = listItemMatch(lines[index]);
            if (match) {
                items.push(match);
                index += 1;
                continue;
            }
            if (
                !lines[index].trim() &&
                index + 1 < lines.length &&
                listItemMatch(lines[index + 1])
            ) {
                index += 1;
                continue;
            }
            break;
        }
        const baseIndent = Math.min(...items.map((item) => item.indent));
        const built = buildList(items, 0, baseIndent);
        return { element: built.element, nextIndex: index };
    }

    function renderMarkdown(source) {
        const root = document.createElement("div");
        root.className = "markdown";
        const lines = normalizeMarkdownText(source).split("\n");
        let index = 0;
        let paragraph = [];

        const flushParagraph = () => {
            if (!paragraph.length) {
                return;
            }
            const element = document.createElement("p");
            appendInline(element, paragraph.join("\n"));
            root.append(element);
            paragraph = [];
        };

        while (index < lines.length) {
            const line = lines[index];

            const fence = line.match(/^\s{0,3}(`{3,}|~{3,})\s*([\w+-]*)\s*$/);
            if (fence) {
                flushParagraph();
                const marker = fence[1][0];
                const minimum = fence[1].length;
                const language = fence[2] || "";
                const codeLines = [];
                index += 1;
                while (index < lines.length) {
                    const close = lines[index].match(
                        /^\s{0,3}(`{3,}|~{3,})\s*$/
                    );
                    if (
                        close &&
                        close[1][0] === marker &&
                        close[1].length >= minimum
                    ) {
                        index += 1;
                        break;
                    }
                    codeLines.push(lines[index]);
                    index += 1;
                }
                const pre = document.createElement("pre");
                const code = document.createElement("code");
                if (language) {
                    code.className = `language-${language}`;
                }
                code.textContent = codeLines.join("\n");
                pre.append(code);
                root.append(pre);
                continue;
            }

            if (!line.trim()) {
                flushParagraph();
                index += 1;
                continue;
            }

            if (/^\s{0,3}([-*_])(?:\s*\1){2,}\s*$/.test(line)) {
                flushParagraph();
                root.append(document.createElement("hr"));
                index += 1;
                continue;
            }

            const heading = line.match(/^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$/);
            if (heading) {
                flushParagraph();
                const level = Math.min(heading[1].length + 1, 6);
                const element = document.createElement(`h${level}`);
                appendInline(element, heading[2]);
                root.append(element);
                index += 1;
                continue;
            }

            if (listItemMatch(line)) {
                flushParagraph();
                const list = parseList(lines, index);
                root.append(list.element);
                index = list.nextIndex;
                continue;
            }

            if (/^\s{0,3}>\s?/.test(line)) {
                flushParagraph();
                const quoteLines = [];
                while (
                    index < lines.length &&
                    /^\s{0,3}>\s?/.test(lines[index])
                ) {
                    quoteLines.push(
                        lines[index].replace(/^\s{0,3}>\s?/, "")
                    );
                    index += 1;
                }
                const quote = document.createElement("blockquote");
                appendInline(quote, quoteLines.join("\n"));
                root.append(quote);
                continue;
            }

            paragraph.push(line);
            index += 1;
        }

        flushParagraph();
        return root;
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
        const variant = ["alert--chat", "alert--auth", "alert--tasks"].find(
            (className) => element.classList.contains(className)
        );
        element.textContent = message;
        element.className = `alert ${variant || "alert--auth"} is-${tone}`;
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
    /* Tasks                                                             */
    /* ---------------------------------------------------------------- */

    function showTaskAlert(message, tone = "error") {
        showAlert(elements.taskAlert, message, tone);
    }

    function showTasksAlert(message, tone = "error") {
        showAlert(elements.tasksAlert, message, tone);
    }

    function formatTaskDate(value) {
        if (!value) {
            return "";
        }
        try {
            return new Intl.DateTimeFormat(undefined, {
                month: "short",
                day: "numeric",
                year: "numeric",
            }).format(new Date(value));
        } catch {
            return "";
        }
    }

    function updateTaskCounts() {
        const total = tasks.length;
        const completed = tasks.filter((task) => task.completed).length;
        elements.taskCount.textContent = String(total);
        elements.sidebarTaskCount.textContent = total
            ? `${total - completed} open · ${completed} done`
            : "No tasks yet";
    }

    function setTaskBusy(busy) {
        taskBusy = busy;
        elements.taskSubmit.disabled = busy;
        elements.taskSubmit.classList.toggle("is-busy", busy);
        elements.taskTitle.disabled = busy;
        elements.taskDescription.disabled = busy;
        elements.taskCancel.disabled = busy;
    }

    function setTasksLoading(loading) {
        elements.tasksLoading.hidden = !loading;
        elements.tasksRefresh.disabled = loading;
        if (loading) {
            elements.tasksEmpty.hidden = true;
            elements.taskList.hidden = true;
        } else {
            elements.taskList.hidden = tasks.length === 0;
        }
    }

    function taskErrorMessage(error, action) {
        if (error.status === 0) {
            return error.message;
        }
        if (error.status === 403) {
            return "You can only change tasks owned by your account.";
        }
        if (error.status === 404) {
            return "That task no longer exists. Refresh the list and try again.";
        }
        if (error.status === 429) {
            return "Too many requests. Wait a moment and try again.";
        }
        if (error.status === 422) {
            const labels = {
                load: "load your tasks",
                save: "save the task",
                update: "update the task",
                delete: "delete the task",
            };
            return `Could not ${labels[action] || "complete the request"}. ${error.message}`;
        }
        return error.message || defaultStatusMessage(error.status);
    }

    function buildTaskCard(task) {
        const busy = taskActionIds.has(task.id);
        const article = document.createElement("article");
        article.className = "task-card";
        if (task.completed) {
            article.classList.add("is-completed");
        }
        if (editingTaskId === task.id) {
            article.classList.add("is-editing");
        }
        if (busy) {
            article.classList.add("is-busy");
        }

        const checkbox = document.createElement("input");
        checkbox.type = "checkbox";
        checkbox.className = "task-checkbox";
        checkbox.checked = Boolean(task.completed);
        checkbox.disabled = busy;
        checkbox.setAttribute(
            "aria-label",
            `${task.completed ? "Mark incomplete" : "Mark complete"}: ${task.title}`
        );
        checkbox.addEventListener("change", () => {
            toggleTask(task, checkbox.checked);
        });

        const content = document.createElement("div");
        content.className = "task-content";

        const title = document.createElement("h3");
        title.className = "task-title";
        title.textContent = task.title;
        content.append(title);

        if (task.description) {
            const description = document.createElement("p");
            description.className = "task-description";
            description.textContent = task.description;
            content.append(description);
        }

        const metaParts = [];
        const created = formatTaskDate(task.created_at);
        if (created) {
            metaParts.push(`Created ${created}`);
        }
        if (task.due_date) {
            metaParts.push(`Due ${task.due_date}`);
        }
        if (task.completed) {
            metaParts.push("Completed");
        }
        if (metaParts.length) {
            const meta = document.createElement("p");
            meta.className = "task-meta";
            meta.textContent = metaParts.join(" · ");
            content.append(meta);
        }

        const actions = document.createElement("div");
        actions.className = "task-actions";

        const edit = document.createElement("button");
        edit.type = "button";
        edit.className = "task-action";
        edit.textContent = "Edit";
        edit.disabled = busy;
        edit.addEventListener("click", () => startEditTask(task));

        const remove = document.createElement("button");
        remove.type = "button";
        remove.className = "task-action task-action--danger";
        remove.textContent = "Delete";
        remove.disabled = busy;
        remove.addEventListener("click", () => deleteTask(task));

        actions.append(edit, remove);
        article.append(checkbox, content, actions);
        return article;
    }

    function renderTasks() {
        elements.taskList.replaceChildren();
        updateTaskCounts();
        const hasTasks = tasks.length > 0;
        elements.tasksEmpty.hidden = hasTasks;
        elements.taskList.hidden = !hasTasks;
        if (!hasTasks) {
            return;
        }
        const fragment = document.createDocumentFragment();
        for (const task of tasks) {
            fragment.append(buildTaskCard(task));
        }
        elements.taskList.append(fragment);
    }

    async function loadTasks({ announce = false } = {}) {
        if (!token || tasksLoading) {
            return;
        }
        tasksLoading = true;
        const version = sessionVersion;
        hideAlert(elements.tasksAlert);
        setTasksLoading(true);

        try {
            const pageSize = 100;
            const loaded = [];
            let offset = 0;
            while (true) {
                const page = await api(
                    `/tasks?limit=${pageSize}&sort_by=id&sort_order=desc` +
                        (offset ? `&offset=${offset}` : "")
                );
                if (version !== sessionVersion) {
                    return;
                }
                if (!Array.isArray(page)) {
                    throw new ApiError(
                        502,
                        "The task list response was invalid. Please try again."
                    );
                }
                loaded.push(...page);
                if (page.length < pageSize) {
                    break;
                }
                offset += pageSize;
            }
            tasks = loaded.filter(
                (task) => task && typeof task.id === "number"
            );
            tasksLoaded = true;
            renderTasks();
            if (announce) {
                toast("Tasks refreshed");
            }
        } catch (error) {
            if (version !== sessionVersion) {
                return;
            }
            if (error.status === 401) {
                expireSession();
                return;
            }
            tasksLoaded = false;
            showTasksAlert(taskErrorMessage(error, "load"));
        } finally {
            if (version === sessionVersion) {
                tasksLoading = false;
                setTasksLoading(false);
            }
        }
    }

    function resetTaskForm({ focus = false } = {}) {
        editingTaskId = null;
        elements.taskForm.reset();
        elements.taskFormTitle.textContent = "Add a task";
        elements.taskSubmit.querySelector(".button-label").textContent =
            "Add task";
        elements.taskCancel.hidden = true;
        elements.taskModeBadge.hidden = true;
        elements.taskTitle.removeAttribute("aria-invalid");
        hideAlert(elements.taskAlert);
        if (focus) {
            elements.taskTitle.focus();
        }
    }

    function startEditTask(task) {
        if (taskBusy) {
            return;
        }
        editingTaskId = task.id;
        hideAlert(elements.tasksAlert);
        hideAlert(elements.taskAlert);
        elements.taskTitle.value = task.title;
        elements.taskDescription.value = task.description || "";
        elements.taskTitle.removeAttribute("aria-invalid");
        elements.taskFormTitle.textContent = "Edit task";
        elements.taskSubmit.querySelector(".button-label").textContent =
            "Save changes";
        elements.taskCancel.hidden = false;
        elements.taskModeBadge.hidden = false;
        renderTasks();
        elements.taskForm.scrollIntoView({
            behavior: "smooth",
            block: "start",
        });
        elements.taskTitle.focus();
    }

    function cancelTaskEdit() {
        resetTaskForm({ focus: true });
        renderTasks();
    }

    async function handleTaskSubmit(event) {
        event.preventDefault();
        if (taskBusy) {
            return;
        }

        const title = elements.taskTitle.value.trim();
        const description = elements.taskDescription.value.trim();
        elements.taskTitle.removeAttribute("aria-invalid");
        hideAlert(elements.taskAlert);

        if (!title) {
            elements.taskTitle.setAttribute("aria-invalid", "true");
            showTaskAlert("Enter a task title.");
            elements.taskTitle.focus();
            return;
        }
        if (title.length > 120) {
            elements.taskTitle.setAttribute("aria-invalid", "true");
            showTaskAlert("Keep the title to 120 characters or fewer.");
            elements.taskTitle.focus();
            return;
        }
        if (description.length > 2000) {
            showTaskAlert(
                "Keep the description to 2,000 characters or fewer."
            );
            elements.taskDescription.focus();
            return;
        }

        const editingId = editingTaskId;
        setTaskBusy(true);
        try {
            const saved = editingId
                ? await api(`/tasks/${editingId}`, {
                      method: "PATCH",
                      body: { title, description: description || null },
                  })
                : await api("/tasks", {
                      method: "POST",
                      body: { title, description: description || null },
                  });

            if (!saved || typeof saved.id !== "number") {
                throw new ApiError(
                    502,
                    "The task response was invalid. Please try again."
                );
            }

            const index = tasks.findIndex(
                (task) => task.id === saved.id
            );
            if (index === -1) {
                tasks.unshift(saved);
            } else {
                tasks[index] = saved;
            }
            tasksLoaded = true;
            resetTaskForm();
            renderTasks();
            toast(editingId ? "Task updated" : "Task added");
        } catch (error) {
            if (error.status === 401) {
                expireSession();
                return;
            }
            showTaskAlert(
                taskErrorMessage(error, editingId ? "update" : "save")
            );
        } finally {
            setTaskBusy(false);
        }
    }

    async function toggleTask(task, completed) {
        if (taskActionIds.has(task.id)) {
            return;
        }
        taskActionIds.add(task.id);
        hideAlert(elements.tasksAlert);
        renderTasks();

        try {
            const saved = await api(`/tasks/${task.id}`, {
                method: "PATCH",
                body: { completed },
            });
            if (!saved || typeof saved.id !== "number") {
                throw new ApiError(
                    502,
                    "The task response was invalid. Please try again."
                );
            }
            const index = tasks.findIndex(
                (candidate) => candidate.id === saved.id
            );
            if (index !== -1) {
                tasks[index] = saved;
            }
            toast(completed ? "Task completed" : "Task reopened");
        } catch (error) {
            if (error.status === 401) {
                expireSession();
                return;
            }
            showTasksAlert(taskErrorMessage(error, "update"));
        } finally {
            taskActionIds.delete(task.id);
            renderTasks();
        }
    }

    async function deleteTask(task) {
        if (taskActionIds.has(task.id)) {
            return;
        }
        if (
            !window.confirm(
                `Delete "${task.title}"? This removes it from your task list.`
            )
        ) {
            return;
        }

        taskActionIds.add(task.id);
        hideAlert(elements.tasksAlert);
        renderTasks();

        try {
            await api(`/tasks/${task.id}`, { method: "DELETE" });
            tasks = tasks.filter((candidate) => candidate.id !== task.id);
            if (editingTaskId === task.id) {
                resetTaskForm();
            }
            toast("Task deleted");
        } catch (error) {
            if (error.status === 401) {
                expireSession();
                return;
            }
            showTasksAlert(taskErrorMessage(error, "delete"));
        } finally {
            taskActionIds.delete(task.id);
            renderTasks();
        }
    }

    function resetTaskState() {
        tasks = [];
        tasksLoaded = false;
        tasksLoading = false;
        taskBusy = false;
        taskActionIds = new Set();
        resetTaskForm();
        setTaskBusy(false);
        hideAlert(elements.taskAlert);
        hideAlert(elements.tasksAlert);
        elements.tasksLoading.hidden = true;
        elements.tasksEmpty.hidden = true;
        elements.taskList.replaceChildren();
        elements.taskList.hidden = true;
        updateTaskCounts();
    }

    function setView(view, { focus = false } = {}) {
        const isTasks = view !== "assistant";
        elements.tasksView.hidden = !isTasks;
        elements.assistantView.hidden = isTasks;
        elements.clearChat.hidden = isTasks;
        elements.sidebarTaskInfo.hidden = !isTasks;
        elements.sidebarAssistantTools.hidden = isTasks;
        elements.navTasks.classList.toggle("is-active", isTasks);
        elements.navAssistant.classList.toggle("is-active", !isTasks);
        if (isTasks) {
            elements.navTasks.setAttribute("aria-current", "page");
            elements.navAssistant.removeAttribute("aria-current");
            elements.workspaceHeading.textContent = "Your tasks";
            elements.workspaceSubtitle.textContent =
                "Plan and track your work";
        } else {
            elements.navAssistant.setAttribute("aria-current", "page");
            elements.navTasks.removeAttribute("aria-current");
            elements.workspaceHeading.textContent = "Project assistant";
            elements.workspaceSubtitle.textContent = "Ready to help";
        }
        closeSidebar();

        if (isTasks) {
            if (!tasksLoaded) {
                loadTasks();
            } else {
                renderTasks();
            }
            if (focus) {
                elements.taskTitle.focus();
            }
        } else {
            renderMessages();
            renderConversationList();
            updateComposer();
            if (focus) {
                elements.prompt.focus();
            }
        }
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

        if (!activeConversationId) {
            loadHistoryForUser();
        }
        renderMessages();
        renderConversationList();
        updateComposer();
        setView("tasks");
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
        conversations = [];
        activeConversationId = null;
        resetTaskState();
        loadHistoryForUser();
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
        resetHistoryState();
        resetTaskState();
        elements.messages.replaceChildren();
        elements.emptyState.hidden = false;
        elements.typing.hidden = true;
        hideAlert(elements.chatAlert);
        elements.prompt.value = "";
        renderConversationList();
        updateComposer();
        showAuth("You have been signed out.", "info", { focus: false });
    }

    function expireSession() {
        sessionVersion += 1;
        setSending(false);
        clearStoredAuth();
        resetHistoryState();
        resetTaskState();
        elements.messages.replaceChildren();
        elements.emptyState.hidden = false;
        elements.typing.hidden = true;
        hideAlert(elements.chatAlert);
        elements.prompt.value = "";
        renderConversationList();
        updateComposer();
        showAuth("Your session expired. Please sign in again.", "info");
    }

    /* ---------------------------------------------------------------- */
    /* Messages                                                          */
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

    function appendAnswerNotes(container, message) {
        const references = Array.isArray(message.sourceRefs)
            ? message.sourceRefs
            : [];
        const uncertainty =
            typeof message.uncertainty === "string"
                ? message.uncertainty.trim()
                : "";
        if (!references.length && !uncertainty) {
            return;
        }

        const notes = document.createElement("div");
        notes.className = "answer-notes";

        if (references.length) {
            const label = document.createElement("p");
            label.className = "answer-note-label";
            label.textContent = "Sources";
            const list = document.createElement("ul");
            list.className = "answer-source-list";
            for (const reference of references) {
                const item = document.createElement("li");
                item.textContent = reference;
                list.append(item);
            }
            notes.append(label, list);
        }

        if (uncertainty) {
            const note = document.createElement("p");
            note.className = "answer-note";
            const label = document.createElement("span");
            label.className = "answer-note-label";
            label.textContent = "Uncertainty";
            note.append(label, document.createTextNode(uncertainty));
            notes.append(note);
        }

        container.append(notes);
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
        if (message.role === "assistant") {
            bubble.append(renderMarkdown(message.text));
            appendAnswerNotes(bubble, message);
        } else {
            bubble.textContent = message.text;
        }

        const meta = document.createElement("span");
        meta.className = "message-meta";
        const speaker = message.role === "user" ? "You" : "TaskFlow AI";
        const time = formatTime(message.at);
        meta.textContent = time ? `${speaker} · ${time}` : speaker;

        body.append(bubble, meta);
        article.append(avatar, body);
        return article;
    }

    function renderMessages() {
        elements.messages.replaceChildren();
        const fragment = document.createDocumentFragment();
        const messages = currentMessages();
        for (const message of messages) {
            fragment.append(createMessageElement(message));
        }
        elements.messages.append(fragment);
        elements.emptyState.hidden = messages.length > 0;
    }

    function appendMessage(message) {
        let conversation = currentConversation();
        if (!conversation) {
            conversation = createConversation();
            conversations.push(conversation);
            activeConversationId = conversation.id;
        }

        conversation.messages.push(message);
        if (conversation.messages.length > MAX_STORED_MESSAGES) {
            conversation.messages = conversation.messages.slice(
                -MAX_STORED_MESSAGES
            );
        }
        conversation.updatedAt = message.at;
        if (
            conversation.title === "New conversation" &&
            message.role === "user"
        ) {
            conversation.title = deriveTitle([message]);
        }

        persistHistory();
        elements.emptyState.hidden = true;
        elements.messages.append(createMessageElement(message));
        renderConversationList();
    }

    function clearConversation({ announce = true } = {}) {
        if (isSending) {
            toast("Wait for the current response first.");
            return;
        }
        const conversation = currentConversation();
        if (!conversation) {
            return;
        }
        conversation.messages = [];
        conversation.title = "New conversation";
        conversation.updatedAt = Date.now();
        persistHistory();
        elements.messages.replaceChildren();
        elements.emptyState.hidden = false;
        elements.typing.hidden = true;
        hideAlert(elements.chatAlert);
        renderConversationList();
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
                sourceRefs: Array.isArray(data.source_refs)
                    ? data.source_refs.filter(
                          (reference) =>
                              typeof reference === "string" &&
                              reference.trim().length > 0
                      )
                    : [],
                uncertainty:
                    typeof data.uncertainty === "string"
                        ? data.uncertainty.trim()
                        : "",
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

        elements.taskForm.addEventListener("submit", handleTaskSubmit);
        elements.taskCancel.addEventListener("click", cancelTaskEdit);
        elements.tasksRefresh.addEventListener("click", () =>
            loadTasks({ announce: true })
        );
        elements.navTasks.addEventListener("click", () =>
            setView("tasks", { focus: false })
        );
        elements.navAssistant.addEventListener("click", () =>
            setView("assistant", { focus: false })
        );

        elements.composer.addEventListener("submit", handleComposerSubmit);
        elements.prompt.addEventListener("input", updateComposer);
        elements.prompt.addEventListener("keydown", handlePromptKeydown);

        elements.logoutButton.addEventListener("click", handleLogout);
        elements.clearChat.addEventListener("click", () => clearConversation());
        elements.newChat.addEventListener("click", startNewConversation);

        for (const button of document.querySelectorAll("[data-theme-toggle]")) {
            button.addEventListener("click", toggleTheme);
        }

        elements.menuButton.addEventListener("click", toggleSidebar);
        elements.sidebarBackdrop.addEventListener("click", () => closeSidebar({ restoreFocus: true }));

        for (const button of document.querySelectorAll("[data-prompt]")) {
            button.addEventListener("click", () => {
                setView("assistant");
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
        initTheme();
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
            loadHistoryForUser();
            showWorkspace();
        } catch (error) {
            if (error.status === 401) {
                clearStoredAuth();
                resetHistoryState();
                resetTaskState();
                elements.messages.replaceChildren();
                elements.emptyState.hidden = false;
                showAuth("Your session expired. Please sign in again.", "info", {
                    focus: false,
                });
            } else {
                // Keep the token: the API may simply be unreachable right now.
                loadHistoryForUser();
                showWorkspace();
            }
        }
    }

    boot();
})();
