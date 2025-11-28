const state = {
    user: null,
    authToken: null,
    guest: false,
    chats: [],
    folders: [],
    currentChatId: null,
    attachments: [],
    socket: null,
    streamingMessage: null,
    sidebarCollapsed: false,
    activeFolderId: null,
    foldersCollapsed: false,
    socketRetries: 0,
    socketFailed: false,
    settings: { temperature: 0.7, topK: 40, topP: 0.9, maxLength: 200 }
};

const SOCKET_RETRY_LIMIT = 8;
const SOCKET_OPTIONS = {
    transports: ["websocket", "polling"],
    reconnection: true,
    reconnectionAttempts: SOCKET_RETRY_LIMIT,
    reconnectionDelay: 1500,
    timeout: 6000,
    withCredentials: false
};

const keys = {
    user: "ltg_user",
    guest: "ltg_guest",
    chats: id => `ltg_${id}_chats`,
    folders: id => `ltg_${id}_folders`,
    settings: id => `ltg_${id}_settings`
};

const el = {};

const uid = () => `${Date.now()}-${Math.random().toString(16).slice(2)}`;

const byId = id => document.getElementById(id);

const storage = {
    get(key, fallback = null) {
        try {
            const raw = localStorage.getItem(key);
            return raw ? JSON.parse(raw) : fallback;
        } catch (error) {
            return fallback;
        }
    },
    set(key, value) {
        localStorage.setItem(key, JSON.stringify(value));
    },
    remove(key) {
        localStorage.removeItem(key);
    }
};

function resolveSocketUrl() {
    if (typeof window === "undefined") {
        return "";
    }
    const origin = window.location.origin;
    if (origin && origin.startsWith("http")) {
        return origin;
    }
    const host = window.location.hostname || "127.0.0.1";
    return `http://${host || "127.0.0.1"}:5000`;
}

function getStoredAccount() {
    const raw = storage.get(keys.user, null);
    if (!raw) return null;
    if (raw.profile && raw.token) return raw;
    if (raw.id) {
        return { profile: raw, token: null };
    }
    return null;
}

function getVisibleChats() {
    if (!state.activeFolderId) return state.chats;
    return state.chats.filter(chat => chat.folderId === state.activeFolderId);
}

function setActiveFolder(folderId = null) {
    state.activeFolderId = folderId;
    const visible = getVisibleChats();
    if (visible.length) {
        if (!visible.find(chat => chat.id === state.currentChatId)) {
            state.currentChatId = visible[0].id;
        }
    } else if (!folderId) {
        state.currentChatId = state.chats[0]?.id || null;
    } else {
        state.currentChatId = null;
    }
    renderSidebar();
    renderMessages();
}

async function postJson(url, payload) {
    let response;
    try {
        response = await fetch(url, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload)
        });
    } catch (error) {
        throw new Error("Нет соединения с сервером");
    }
    let data = {};
    try {
        data = await response.json();
    } catch (error) {
        data = {};
    }
    if (!response.ok) {
        throw new Error(data?.message || "Ошибка запроса");
    }
    return data;
}

function setAuthFeedback(message = "", tone = "info") {
    if (!el.authFeedback) return;
    if (!message) {
        el.authFeedback.textContent = "";
        el.authFeedback.removeAttribute("data-tone");
        el.authFeedback.hidden = true;
        return;
    }
    el.authFeedback.hidden = false;
    el.authFeedback.textContent = message;
    el.authFeedback.setAttribute("data-tone", tone);
}

function cacheElements() {
    el.authModal = byId("auth-modal");
    el.loginForm = byId("login-form");
    el.registerForm = byId("register-form");
    el.loginBtn = byId("login-btn");
    el.registerBtn = byId("register-btn");
    el.guestBtn = byId("guest-btn");
    el.authFeedback = byId("auth-feedback");
    el.sidebar = byId("sidebar");
    el.sidebarBackdrop = byId("sidebar-backdrop");
    el.folderList = byId("folder-list");
    el.chatList = byId("chat-list");
    el.newChat = byId("btn-new-chat");
    el.newFolder = byId("btn-new-folder");
    el.clearAll = byId("btn-clear-all");
    el.folderToggle = byId("btn-folders-collapse");
    el.userChip = byId("user-toggle");
    el.userMenu = byId("user-menu");
    el.userAvatar = byId("user-avatar");
    el.userName = byId("user-name");
    el.userEmail = byId("user-email");
    el.stageTitle = byId("chat-title");
    el.chatStatus = byId("chat-status");
    el.messageFeed = byId("message-feed");
    el.mobileToggle = byId("mobile-toggle");
    el.renameBtn = byId("rename-btn");
    el.deleteBtn = byId("delete-btn");
    el.attachmentZone = byId("attachment-zone");
    el.attachBtn = byId("attach-btn");
    el.fileInput = byId("file-input");
    el.prompt = byId("prompt-input");
    el.send = byId("send-btn");
    el.modalShell = byId("modal-shell");
    el.dynamicModal = byId("dynamic-modal");
}

function setUserProfile(user, options = {}) {
    const { guest = false, token = null, silent = false } = options;
    const safeUser = user ? { ...user } : null;
    const normalizedToken = guest ? null : (token ?? null);
    state.user = safeUser;
    state.authToken = normalizedToken;
    state.guest = guest;

    if (guest) {
        storage.set(keys.guest, true);
        storage.remove(keys.user);
    } else if (safeUser) {
        storage.set(keys.user, { profile: safeUser, token: normalizedToken });
        storage.remove(keys.guest);
    } else {
        storage.remove(keys.user);
        storage.remove(keys.guest);
    }

    refreshProfile();
    loadCollections();

    if (!silent) {
        if (guest || safeUser) {
            hideAuth();
        } else {
            showAuth();
        }
    }
}

function refreshProfile() {
    if (!el.userAvatar) return;
    if (state.user) {
        el.userAvatar.textContent = state.user.name.slice(0, 2).toUpperCase();
        el.userName.textContent = state.user.name;
        el.userEmail.textContent = state.user.email || "в сети";
    } else if (state.guest) {
        el.userAvatar.textContent = "?";
        el.userName.textContent = "Гость";
        el.userEmail.textContent = "без аккаунта";
    } else {
        el.userAvatar.textContent = "?";
        el.userName.textContent = "Не авторизовано";
        el.userEmail.textContent = "войдите, чтобы сохранить";
    }
}

function hideAuth() {
    el.authModal.classList.remove("visible");
}

function showAuth() {
    el.authModal.classList.add("visible");
    setAuthFeedback("");
}

function loadCollections() {
    if (!state.user) {
        state.chats = [];
        state.folders = [];
        state.currentChatId = null;
        state.activeFolderId = null;
        state.foldersCollapsed = false;
        renderSidebar();
        renderMessages();
        return;
    }
    state.chats = storage.get(keys.chats(state.user.id), []);
    state.folders = storage.get(keys.folders(state.user.id), []);
    const savedSettings = storage.get(keys.settings(state.user.id), null);
    state.settings = savedSettings ? { ...state.settings, ...savedSettings } : { ...state.settings };
    if (state.chats.length > 0) {
        state.currentChatId = state.chats[0].id;
    }
    state.activeFolderId = null;
    state.foldersCollapsed = false;
    renderSidebar();
    renderMessages();
}

function persist() {
    if (!state.user) return;
    storage.set(keys.chats(state.user.id), state.chats);
    storage.set(keys.folders(state.user.id), state.folders);
    storage.set(keys.settings(state.user.id), state.settings);
}

function ensureChat() {
    if (!state.currentChatId || !state.chats.find(c => c.id === state.currentChatId)) {
        const fresh = {
            id: uid(),
            title: "Новый чат",
            folderId: null,
            messages: [],
            createdAt: new Date().toISOString()
        };
        if (state.user) {
            state.chats.unshift(fresh);
            state.currentChatId = fresh.id;
            persist();
        } else {
            state.currentChatId = fresh.id;
            state.chats = [fresh];
        }
    }
    return state.chats.find(c => c.id === state.currentChatId);
}

function selectChat(id) {
    state.currentChatId = id;
    renderSidebar();
    renderMessages();
    if (isMobileViewport()) {
        setMobileSidebar(false);
    }
}

function renderSidebar() {
    if (!el.chatList) return;
    el.chatList.innerHTML = "";
    el.folderList.innerHTML = "";
    el.folderList.classList.toggle("is-collapsed", state.foldersCollapsed);
    if (el.folderToggle) {
        el.folderToggle.dataset.collapsed = state.foldersCollapsed ? "true" : "false";
        el.folderToggle.textContent = state.foldersCollapsed ? "Развернуть" : "Свернуть";
    }
    if (state.activeFolderId && !state.folders.find(folder => folder.id === state.activeFolderId)) {
        state.activeFolderId = null;
    }
    const visibleChats = getVisibleChats();
    if (state.activeFolderId && visibleChats.length && !visibleChats.find(chat => chat.id === state.currentChatId)) {
        state.currentChatId = visibleChats[0].id;
    }
    if (state.folders.length === 0) {
        const blank = document.createElement("div");
        blank.className = "chat-card";
        blank.textContent = "Папок пока нет";
        el.folderList.appendChild(blank);
    } else {
        state.folders.forEach(folder => {
            const card = document.createElement("button");
            card.type = "button";
            card.className = "folder-card";
            if (state.activeFolderId === folder.id) card.classList.add("active");
            card.dataset.id = folder.id;
            card.innerHTML = `
                <div>
                    <strong>${folder.name}</strong>
                    <small>${state.chats.filter(c => c.folderId === folder.id).length} чатов</small>
                </div>
                <span>${state.activeFolderId === folder.id ? "×" : "→"}</span>
            `;
            card.onclick = () => toggleFolderFilter(folder.id);
            el.folderList.appendChild(card);
        });
    }
    if (visibleChats.length === 0) {
        const blank = document.createElement("div");
        blank.className = "chat-card";
        if (state.activeFolderId) {
            blank.textContent = "В папке ещё нет диалогов";
        } else {
            blank.textContent = state.user ? "Диалогов пока нет" : "Чаты гостя не сохраняются";
        }
        el.chatList.appendChild(blank);
    } else {
        visibleChats.forEach(chat => {
            const card = document.createElement("div");
            card.className = "chat-card";
            if (chat.id === state.currentChatId) card.classList.add("active");
            const left = document.createElement("div");
            left.innerHTML = `<strong>${chat.title}</strong><small>${new Date(chat.createdAt).toLocaleDateString()}</small>`;
            const right = document.createElement("button");
            right.textContent = "···";
            right.onclick = e => {
                e.stopPropagation();
                openChatMenu(chat);
            };
            card.appendChild(left);
            card.appendChild(right);
            card.onclick = () => selectChat(chat.id);
            el.chatList.appendChild(card);
        });
    }
}

function toggleFolderFilter(folderId) {
    const nextId = state.activeFolderId === folderId ? null : folderId;
    setActiveFolder(nextId);
}

function renderMessages() {
    if (!el.messageFeed) return;
    const filteredChats = state.activeFolderId ? getVisibleChats() : null;
    if (state.activeFolderId && (!filteredChats || filteredChats.length === 0)) {
        el.messageFeed.innerHTML = "";
        const emptyFolder = document.createElement("div");
        emptyFolder.className = "empty-state";
        emptyFolder.innerHTML = "<span>📁</span><h3>Здесь пока пусто</h3><p>Создайте чат или переместите существующий в эту папку.</p>";
        el.messageFeed.appendChild(emptyFolder);
        const folderName = state.folders.find(f => f.id === state.activeFolderId)?.name || "Папка";
        el.stageTitle.textContent = folderName;
        return;
    }
    let chat = state.chats.find(c => c.id === state.currentChatId);
    if (filteredChats && filteredChats.length && !filteredChats.find(c => c.id === state.currentChatId)) {
        state.currentChatId = filteredChats[0].id;
        chat = filteredChats[0];
    }
    if (!chat && state.chats.length) {
        state.currentChatId = state.chats[0].id;
        chat = state.chats[0];
    }
    el.messageFeed.innerHTML = "";
    if (!chat || chat.messages.length === 0) {
        const empty = document.createElement("div");
        empty.className = "empty-state";
        empty.innerHTML = "<span>✨</span><h3>Создайте историю, стих или код</h3><p>Введите подсказку и получите потоковый ответ модели.</p>";
        el.messageFeed.appendChild(empty);
        el.stageTitle.textContent = chat ? chat.title : "Новый чат";
        return;
    }
    el.stageTitle.textContent = chat.title;
    chat.messages.forEach(msg => {
        const bubble = document.createElement("article");
        bubble.className = `message ${msg.role}`;
        const meta = document.createElement("div");
        meta.className = "meta";
        // UI label reflects backend architecture (GPT). Replace legacy 'LSTM' tag.
        meta.innerHTML = `<span>${msg.role === "user" ? "Вы" : "GPT"}</span><span>${new Date(msg.timestamp).toLocaleTimeString()}</span>`;
        const text = document.createElement("p");
        text.textContent = msg.text;
        bubble.appendChild(meta);
        bubble.appendChild(text);
        if (msg.attachments && msg.attachments.length) {
            const wrap = document.createElement("div");
            wrap.className = "attachments";
            msg.attachments.forEach(file => {
                const chip = document.createElement("span");
                chip.className = "chip";
                chip.textContent = `${file.name} (${file.human})`;
                wrap.appendChild(chip);
            });
            bubble.appendChild(wrap);
        }
        el.messageFeed.appendChild(bubble);
    });
    el.messageFeed.scrollTop = el.messageFeed.scrollHeight;
}

function openChatMenu(chat) {
    openDialog(`
        <h3>Действия с чатом</h3>
        <div class="dialog-row">
            <input type="text" id="rename-value" value="${chat.title}" />
        </div>
        <div class="dialog-row">
            <select id="folder-select">
                <option value="">Без папки</option>
                ${state.folders.map(f => `<option value="${f.id}" ${chat.folderId === f.id ? "selected" : ""}>${f.name}</option>`).join("")}
            </select>
        </div>
        <div class="dialog-actions">
            <button data-role="cancel">Отмена</button>
            <button class="accent" data-role="save">Сохранить</button>
            <button class="ghost" data-role="delete">Удалить</button>
        </div>
    `, node => {
        node.querySelector('[data-role="cancel"]').onclick = closeDialog;
        node.querySelector('[data-role="save"]').onclick = () => {
            chat.title = byId("rename-value").value.trim() || chat.title;
            chat.folderId = byId("folder-select").value || null;
            persist();
            renderSidebar();
            renderMessages();
            closeDialog();
        };
        node.querySelector('[data-role="delete"]').onclick = () => {
            confirmDialog({
                title: "Удалить чат?",
                message: `Чат "${chat.title}" будет удалён окончательно.`,
                confirmLabel: "Удалить",
                tone: "danger",
                onConfirm: () => {
                    state.chats = state.chats.filter(c => c.id !== chat.id);
                    state.currentChatId = state.chats[0]?.id || null;
                    persist();
                    renderSidebar();
                    renderMessages();
                }
            });
        };
    });
}

function openDialog(markup, onReady) {
    el.dynamicModal.innerHTML = markup;
    el.modalShell.hidden = false;
    el.modalShell.classList.add("visible");
    if (typeof onReady === "function") onReady(el.dynamicModal);
}

function closeDialog() {
    el.modalShell.classList.remove("visible");
    el.modalShell.hidden = true;
    el.dynamicModal.innerHTML = "";
}

function confirmDialog(options) {
    const {
        title = "Вы уверены?",
        message = "Это действие необратимо",
        confirmLabel = "Подтвердить",
        cancelLabel = "Отмена",
        tone = "danger",
        onConfirm = () => {}
    } = options;
    openDialog(`
        <h3>${title}</h3>
        <p>${message}</p>
        <div class="dialog-actions">
            <button data-role="cancel">${cancelLabel}</button>
            <button class="accent" data-role="confirm" data-tone="${tone}">${confirmLabel}</button>
        </div>
    `, node => {
        node.querySelector('[data-role="cancel"]').onclick = closeDialog;
        node.querySelector('[data-role="confirm"]').onclick = () => {
            onConfirm();
            closeDialog();
        };
    });
}

function isMobileViewport() {
    return window.matchMedia("(max-width: 1024px)").matches;
}

function setMobileSidebar(open) {
    if (!el.sidebar) return;
    el.sidebar.dataset.open = open ? "true" : "false";
    document.body.classList.toggle("sidebar-open", open);
    if (el.sidebarBackdrop) {
        el.sidebarBackdrop.hidden = !open;
    }
}

function toggleSidebar() {
    if (isMobileViewport()) {
        const next = el.sidebar?.dataset.open !== "true";
        setMobileSidebar(next);
        return;
    }
    state.sidebarCollapsed = !state.sidebarCollapsed;
    document.body.classList.toggle("sidebar-hidden", state.sidebarCollapsed);
}

function updateAttachmentsPreview() {
    if (!el.attachmentZone) return;
    if (state.attachments.length === 0) {
        el.attachmentZone.classList.add("hidden");
        el.attachmentZone.innerHTML = "";
        return;
    }
    el.attachmentZone.classList.remove("hidden");
    el.attachmentZone.innerHTML = "";
    state.attachments.forEach(file => {
        const chip = document.createElement("span");
        chip.className = "chip";
        chip.innerHTML = `${file.name} (${file.human}) <button data-id="${file.id}">×</button>`;
        chip.querySelector("button").onclick = () => {
            state.attachments = state.attachments.filter(a => a.id !== file.id);
            updateAttachmentsPreview();
        };
        el.attachmentZone.appendChild(chip);
    });
}

function formatBytes(bytes) {
    const units = ["Б", "КБ", "МБ", "ГБ"];
    if (!bytes) return "0 Б";
    const index = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1);
    const value = bytes / Math.pow(1024, index);
    return `${value.toFixed(value > 10 ? 0 : 1)} ${units[index]}`;
}

function handleFiles(files) {
    Array.from(files).forEach(file => {
        state.attachments.push({ id: uid(), name: file.name, size: file.size, human: formatBytes(file.size) });
    });
    updateAttachmentsPreview();
}

function appendMessage(role, text, attachments = []) {
    const record = { role, text, attachments, timestamp: new Date().toISOString() };
    const chat = ensureChat();
    chat.messages.push(record);
    if (state.user) persist();
    renderMessages();
    return record;
}

async function registerUser() {
    const nameInput = byId("reg-name").value.trim();
    const mailInput = byId("reg-mail").value.trim();
    const passInput = byId("reg-pass").value.trim();
    if (nameInput.length < 3) {
        setAuthFeedback("Имя должно содержать минимум 3 символа", "error");
        return;
    }
    if (!mailInput.includes("@")) {
        setAuthFeedback("Укажите корректный email", "error");
        return;
    }
    if (passInput.length < 4) {
        setAuthFeedback("Пароль должен быть длиной от 4 символов", "error");
        return;
    }
    setAuthFeedback("Создаём аккаунт...", "info");
    try {
        const response = await postJson("/api/auth/register", {
            username: nameInput,
            email: mailInput,
            password: passInput
        });
        setUserProfile(response.profile, { token: response.token });
        setAuthFeedback("Добро пожаловать!", "success");
        el.registerForm.reset();
        el.loginForm.reset();
    } catch (error) {
        setAuthFeedback(error.message, "error");
    }
}

async function loginUser(manual = null) {
    const identifier = manual?.identifier ?? byId("login-name").value.trim();
    const passInput = manual?.password ?? byId("login-pass").value.trim();
    const silent = manual?.silent ?? false;
    if (!identifier || !passInput) {
        if (!silent) {
            setAuthFeedback("Введите логин и пароль", "error");
        }
        return false;
    }
    if (!silent) {
        setAuthFeedback("Входим...", "info");
    }
    try {
        const response = await postJson("/api/auth/login", {
            identifier,
            password: passInput
        });
        if (!silent) {
            setAuthFeedback("С возвращением!", "success");
        }
        setUserProfile(response.profile, { token: response.token, silent });
        el.loginForm.reset();
        el.registerForm.reset();
        return true;
    } catch (error) {
        if (!silent) {
            setAuthFeedback(error.message, "error");
        }
        return false;
    }
}

function continueAsGuest() {
    setAuthFeedback("");
    setUserProfile(null, { guest: true });
}

async function logoutUser() {
    const token = state.authToken;
    if (token) {
        try {
            await postJson("/api/auth/logout", { token });
        } catch (error) {
            console.warn("Logout failed", error.message);
        }
    }
    setUserProfile(null, { silent: true });
    state.chats = [];
    state.folders = [];
    state.currentChatId = null;
    state.guest = false;
    renderSidebar();
    renderMessages();
    showAuth();
    if (el.userMenu) {
        el.userMenu.hidden = true;
    }
}

async function restoreSessionFromStorage() {
    const stored = getStoredAccount();
    if (!stored || !stored.token) {
        if (!stored) return false;
        console.warn("Stored account missing token; forcing relogin");
        storage.remove(keys.user);
        return false;
    }
    try {
        const response = await postJson("/api/auth/session", { token: stored.token });
        setUserProfile(response.profile, { token: stored.token, silent: true });
        return true;
    } catch (error) {
        console.warn("Session restore failed", error.message);
        storage.remove(keys.user);
        return false;
    }
}

function handleSend() {
    if (!el.prompt) return;
    const value = el.prompt.value.trim();
    if (!value && state.attachments.length === 0) return;
    const chat = ensureChat();
    appendMessage("user", value, state.attachments);
    state.attachments = [];
    updateAttachmentsPreview();
    el.prompt.value = "";
    el.prompt.style.height = "auto";
    if (state.socket && state.socket.connected) {
        state.streamingMessage = appendMessage("bot", "");
        state.socket.emit("generate_text", {
            prompt: value,
            temperature: state.settings.temperature,
            top_k: state.settings.topK,
            top_p: state.settings.topP,
            max_length: state.settings.maxLength
        });
        el.chatStatus.textContent = "Генерация";
    } else {
        el.chatStatus.textContent = "Оффлайн";
        appendMessage("bot", "Сервер недоступен. Попробуйте позже.");
    }
}

function connectSocket() {
    if (!window.io) return;
    try {
        const endpoint = resolveSocketUrl();
        state.socket = io(endpoint, SOCKET_OPTIONS);
        state.socket.on("connect", () => {
            state.socketRetries = 0;
            state.socketFailed = false;
            el.chatStatus.textContent = "Онлайн";
        });
        state.socket.on("reconnect", () => {
            state.socketRetries = 0;
            state.socketFailed = false;
            el.chatStatus.textContent = "Онлайн";
        });
        state.socket.on("disconnect", reason => {
            el.chatStatus.textContent = reason === "io server disconnect" ? "Отключено" : "Оффлайн";
        });
        state.socket.on("reconnect_attempt", attempt => {
            el.chatStatus.textContent = `Повтор (${attempt})`;
        });
        state.socket.on("connect_error", error => {
            state.socketRetries += 1;
            el.chatStatus.textContent = "Нет связи";
            if (state.socketRetries >= SOCKET_RETRY_LIMIT && !state.socketFailed) {
                state.socketFailed = true;
                appendMessage("bot", "Не удалось подключиться к серверу. Проверьте, запущен ли backend.");
            }
            console.warn("Socket.IO error", error);
        });
        state.socket.on("reconnect_failed", () => {
            el.chatStatus.textContent = "Ошибка";
        });
        state.socket.on("stream_data", payload => {
            if (!state.streamingMessage) return;
            state.streamingMessage.text += payload.token;
            renderMessages();
        });
        state.socket.on("stream_end", () => {
            state.streamingMessage = null;
            el.chatStatus.textContent = "Готов";
        });
        state.socket.on("error", () => {
            appendMessage("bot", "Ошибка генерации");
            state.streamingMessage = null;
            el.chatStatus.textContent = "Ошибка";
        });
    } catch (error) {
        el.chatStatus.textContent = "Оффлайн";
    }
}

function bindEvents() {
    el.loginBtn.onclick = loginUser;
    el.registerBtn.onclick = registerUser;
    el.guestBtn.onclick = continueAsGuest;
    el.newChat.onclick = () => {
        state.currentChatId = null;
        ensureChat();
        renderSidebar();
        renderMessages();
    };
    el.newFolder.onclick = () => {
        openDialog(`
            <h3>Новая папка</h3>
            <input type="text" id="folder-name" placeholder="Например, идеи" />
            <div class="dialog-actions">
                <button data-role="cancel">Отмена</button>
                <button class="accent" data-role="create">Создать</button>
            </div>
        `, node => {
            node.querySelector('[data-role="cancel"]').onclick = closeDialog;
            node.querySelector('[data-role="create"]').onclick = () => {
                const name = byId("folder-name").value.trim();
                if (!name) return;
                state.folders.push({ id: uid(), name });
                persist();
                renderSidebar();
                closeDialog();
            };
        });
    };
    if (el.folderToggle) {
        el.folderToggle.onclick = () => {
            state.foldersCollapsed = !state.foldersCollapsed;
            renderSidebar();
        };
    }
    el.clearAll.onclick = () => {
        if (state.chats.length === 0) return;
        confirmDialog({
            title: "Удалить все диалоги?",
            message: "История будет очищена без возможности восстановления.",
            confirmLabel: "Очистить",
            tone: "danger",
            onConfirm: () => {
                state.chats = [];
                state.currentChatId = null;
                persist();
                renderSidebar();
                renderMessages();
            }
        });
    };
    if (el.userChip && el.userMenu) {
        el.userChip.onclick = event => {
            event.stopPropagation();
            const hidden = el.userMenu.hasAttribute("hidden");
            el.userMenu.toggleAttribute("hidden", !hidden);
            el.userChip.setAttribute("aria-expanded", hidden ? "true" : "false");
        };
        el.userMenu.addEventListener("click", event => {
            const action = event.target.dataset.action;
            if (action === "settings") {
                openSettingsDialog();
            }
            if (action === "logout") {
                logoutUser();
            }
        });
        document.addEventListener("click", event => {
            if (!el.userMenu.contains(event.target) && !el.userChip.contains(event.target)) {
                el.userMenu.setAttribute("hidden", "true");
                el.userChip.setAttribute("aria-expanded", "false");
            }
        });
    }
    el.mobileToggle.onclick = toggleSidebar;
    el.renameBtn.onclick = () => {
        const chat = ensureChat();
        openChatMenu(chat);
    };
    el.deleteBtn.onclick = () => {
        if (!state.currentChatId) return;
        const chat = state.chats.find(c => c.id === state.currentChatId);
        confirmDialog({
            title: "Удалить чат?",
            message: `Чат "${chat?.title || "Без названия"}" будет удалён целиком.`,
            confirmLabel: "Удалить",
            tone: "danger",
            onConfirm: () => {
                state.chats = state.chats.filter(c => c.id !== state.currentChatId);
                state.currentChatId = state.chats[0]?.id || null;
                persist();
                renderSidebar();
                renderMessages();
            }
        });
    };
    el.attachBtn.onclick = () => el.fileInput.click();
    el.fileInput.onchange = e => {
        handleFiles(e.target.files || []);
        e.target.value = "";
    };
    el.prompt.addEventListener("input", () => {
        el.prompt.style.height = "auto";
        el.prompt.style.height = `${Math.min(el.prompt.scrollHeight, 240)}px`;
    });
    el.prompt.addEventListener("keydown", e => {
        if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            handleSend();
        }
    });
    el.send.onclick = handleSend;
    el.modalShell.addEventListener("click", e => {
        if (e.target === el.modalShell) closeDialog();
    });
    if (el.sidebarBackdrop) {
        el.sidebarBackdrop.onclick = () => setMobileSidebar(false);
    }
    window.addEventListener("resize", () => {
        if (!isMobileViewport()) {
            setMobileSidebar(false);
        }
    });
}

function openSettingsDialog() {
    openDialog(`
        <h3>Настройки генерации</h3>
        <div class="slider-field">
            <label>Temperature <span id="set-temp-value">${state.settings.temperature.toFixed(1)}</span></label>
            <input type="range" id="set-temp" min="0.1" max="2" step="0.1" value="${state.settings.temperature}">
        </div>
        <div class="slider-field">
            <label>Top-K <span id="set-topk-value">${state.settings.topK}</span></label>
            <input type="range" id="set-topk" min="1" max="100" step="1" value="${state.settings.topK}">
        </div>
        <div class="slider-field">
            <label>Top-P <span id="set-topp-value">${state.settings.topP.toFixed(2)}</span></label>
            <input type="range" id="set-topp" min="0.1" max="1" step="0.05" value="${state.settings.topP}">
        </div>
        <div class="slider-field">
            <label>Максимум символов <span id="set-max-value">${state.settings.maxLength}</span></label>
            <input type="range" id="set-max" min="50" max="1000" step="50" value="${state.settings.maxLength}">
        </div>
        <div class="dialog-actions">
            <button data-role="cancel">Отмена</button>
            <button class="accent" data-role="save">Сохранить</button>
        </div>
    `, node => {
        node.querySelector('[data-role="cancel"]').onclick = closeDialog;
        const tempInput = byId("set-temp");
        const tempValue = byId("set-temp-value");
        const topkInput = byId("set-topk");
        const topkValue = byId("set-topk-value");
        const toppInput = byId("set-topp");
        const toppValue = byId("set-topp-value");
        const maxInput = byId("set-max");
        const maxValue = byId("set-max-value");

        const bindSlider = (input, output, formatter = value => value) => {
            if (!input || !output) return;
            const render = () => {
                output.textContent = formatter(input.value);
            };
            input.addEventListener("input", render);
            render();
        };
        bindSlider(tempInput, tempValue, value => parseFloat(value).toFixed(1));
        bindSlider(topkInput, topkValue);
        bindSlider(toppInput, toppValue, value => parseFloat(value).toFixed(2));
        bindSlider(maxInput, maxValue);

        node.querySelector('[data-role="save"]').onclick = () => {
            state.settings.temperature = parseFloat(tempInput.value);
            state.settings.topK = parseInt(topkInput.value, 10);
            state.settings.topP = parseFloat(toppInput.value);
            state.settings.maxLength = parseInt(maxInput.value, 10);
            persist();
            closeDialog();
        };
    });
}

async function bootstrap() {
    cacheElements();
    setMobileSidebar(false);
    bindEvents();
    connectSocket();

    const restored = await restoreSessionFromStorage();
    if (restored) {
        hideAuth();
        return;
    }

    const guestMode = storage.get(keys.guest, false);
    if (guestMode) {
        setUserProfile(null, { guest: true });
    } else {
        showAuth();
    }
}

document.addEventListener("DOMContentLoaded", () => {
    bootstrap().catch(error => console.error("Bootstrap failed", error));
});
