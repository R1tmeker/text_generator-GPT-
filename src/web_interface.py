import os
import json
import base64
import hashlib
import hmac
import secrets
from datetime import datetime
from pathlib import Path

from flask import Flask, jsonify, render_template, request, Response
from flask_socketio import SocketIO, emit
import torch

from .generate import load_checkpoint_with_vocab
from .model_gpt import GPTConfig, GPTModel
from .config import Config, build_arg_parser


app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["SECRET_KEY"] = "secret"
socketio = SocketIO(app, async_mode="threading", cors_allowed_origins="*")

model = None
vocab = None
device = "cuda" if torch.cuda.is_available() else "cpu"
cfg = Config()
last_error: str | None = None

def parse_runtime_args_into_cfg():
    # Allow passing model hyperparams via CLI to match checkpoint architecture.
    p = build_arg_parser()
    args = p.parse_args([])  # don't override server args; we'll read env vars
    # Support simple env overrides for the web server
    cfg.seq_len = int(os.getenv('SEQ_LEN', cfg.seq_len))
    cfg.embed_dim = int(os.getenv('EMBED_DIM', cfg.embed_dim))
    cfg.num_layers = int(os.getenv('NUM_LAYERS', cfg.num_layers))
    # Handle locales where decimal separator is comma (e.g., '0,1')
    raw_dropout = os.getenv('DROPOUT', str(cfg.dropout))
    try:
        cfg.dropout = float(str(raw_dropout).replace(',', '.'))
    except Exception:
        cfg.dropout = cfg.dropout
    # optional explicit heads override
    os_heads = os.getenv('N_HEAD')
    if os_heads:
        try:
            heads = int(os_heads)
            # Используем явно указанное число голов
            cfg.n_head = heads
            # При необходимости поднимаем размер эмбеддинга до кратного 64*heads
            base = heads * 64
            if cfg.embed_dim % base != 0:
                cfg.embed_dim = base
        except Exception:
            pass

@socketio.on("connect")
def handle_connect():
    print(f"[SOCKET.IO] Client connected: {request.sid}")

@socketio.on("disconnect")
def handle_disconnect():
    print(f"[SOCKET.IO] Client disconnected: {request.sid}")
store_path = Path("outputs/users.json")


class AuthStoreError(Exception):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


class AuthStore:
    def __init__(self, path: Path):
        self.path = Path(path)

    @staticmethod
    def _default_payload() -> dict:
        return {"users": [], "sessions": {}}

    def _load(self) -> dict:
        if not self.path.exists():
            return self._default_payload()
        try:
            with self.path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
        except Exception:
            return self._default_payload()
        if isinstance(data, list):
            return {"users": data, "sessions": {}}
        if not isinstance(data, dict):
            return self._default_payload()
        users = data.get("users", [])
        sessions = data.get("sessions", {})
        if not isinstance(users, list):
            users = []
        if not isinstance(sessions, dict):
            sessions = {}
        return {"users": users, "sessions": sessions}

    def _save(self, payload: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)

    @staticmethod
    def _normalize_username(value: str) -> str:
        cleaned = "".join(ch for ch in (value or "").strip().lower() if ch.isalnum() or ch in "-_.")
        if cleaned:
            return cleaned
        return hashlib.sha1(value.encode("utf-8")).hexdigest()[:8]

    @staticmethod
    def _hash_password(password: str, salt_b64: str | None = None) -> tuple[str, str]:
        if not password:
            raise AuthStoreError("Пароль обязателен")
        if salt_b64:
            salt = base64.b64decode(salt_b64)
        else:
            salt = secrets.token_bytes(16)
        derived = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 390000)
        return base64.b64encode(salt).decode(), base64.b64encode(derived).decode()

    def _verify_password(self, password: str, user: dict) -> bool:
        secret = user.get("password", {})
        salt = secret.get("salt")
        stored_hash = secret.get("hash")
        if not salt or not stored_hash:
            return False
        _, computed = self._hash_password(password, salt)
        return hmac.compare_digest(stored_hash, computed)

    def _issue_session(self, sessions: dict, user_id: str) -> str:
        token = secrets.token_hex(32)
        sessions[token] = {
            "user_id": user_id,
            "issued_at": datetime.utcnow().isoformat()
        }
        return token

    def _find_user(self, users: list, identifier: str | None) -> dict | None:
        if not identifier:
            return None
        plain = identifier.strip().lower()
        normalized = None if "@" in plain else self._normalize_username(plain)
        for user in users:
            if normalized and user.get("id") == normalized:
                return user
            if plain and user.get("email", "").lower() == plain:
                return user
            if plain and user.get("name", "").strip().lower() == plain:
                return user
        return None

    def register_user(self, username: str, email: str, password: str) -> tuple[dict, str]:
        data = self._load()
        normalized = self._normalize_username(username)
        lowered_email = email.lower()
        for user in data["users"]:
            if user["id"] == normalized or user["name"].strip().lower() == username.strip().lower():
                raise AuthStoreError("Имя пользователя уже занято", 409)
            if user["email"].lower() == lowered_email:
                raise AuthStoreError("Email уже используется", 409)
        salt, hashed = self._hash_password(password)
        record = {
            "id": normalized,
            "name": username,
            "email": lowered_email,
            "password": {"salt": salt, "hash": hashed},
            "created_at": datetime.utcnow().isoformat()
        }
        data["users"].append(record)
        token = self._issue_session(data["sessions"], record["id"])
        self._save(data)
        return record, token

    def login_user(self, identifier: str, password: str) -> tuple[dict, str]:
        data = self._load()
        user = self._find_user(data["users"], identifier)
        if not user or not self._verify_password(password, user):
            raise AuthStoreError("Неверный логин или пароль", 401)
        token = self._issue_session(data["sessions"], user["id"])
        self._save(data)
        return user, token

    def logout(self, token: str) -> None:
        if not token:
            return
        data = self._load()
        if token in data["sessions"]:
            data["sessions"].pop(token, None)
            self._save(data)

    def resolve_session(self, token: str | None) -> dict | None:
        if not token:
            return None
        data = self._load()
        session = data["sessions"].get(token)
        if not session:
            return None
        user_id = session.get("user_id")
        for user in data["users"]:
            if user["id"] == user_id:
                return user
        return None


def serialize_profile(user: dict) -> dict:
    return {
        "id": user["id"],
        "name": user["name"],
        "email": user["email"],
        "createdAt": user["created_at"]
    }


auth_store = AuthStore(store_path)


def load_model(checkpoint_path: str | None) -> None:
    global model, vocab, last_error
    parse_runtime_args_into_cfg()
    if checkpoint_path and os.path.exists(checkpoint_path):
        try:
            checkpoint, loaded_vocab = load_checkpoint_with_vocab(checkpoint_path)
            arch = checkpoint.get('arch', 'gpt')
            if arch != 'gpt':
                raise ValueError('Требуется GPT чекпоинт. Переобучите модель (train.py).')
            vocab = loaded_vocab
            # Число голов: берём из cfg.n_head если задано, иначе вычисляем
            n_head = getattr(cfg, 'n_head', None)
            if not n_head:
                n_head = max(1, cfg.embed_dim // 64)
            conf = GPTConfig(
                vocab_size=len(vocab),
                block_size=cfg.seq_len,
                n_layer=cfg.num_layers,
                n_head=n_head,
                n_embd=cfg.embed_dim,
                dropout=cfg.dropout
            )
            model_instance = GPTModel(conf)
            model_instance.load_state_dict(checkpoint['model_state'])
            model_instance.to(device)
            model_instance.eval()
            model = model_instance
            print(f"[OK] Model loaded from {checkpoint_path} (GPT)")
            last_error = None
        except Exception as error:
            print(f"Model loading failed: {error}")
            model = None
            vocab = None
            last_error = str(error)
    else:
        print("Demo mode: checkpoint not found")
        model = None
        vocab = None
        last_error = "checkpoint_not_found"


@app.route("/")
def index():
    return render_template("index.html")


@app.get("/api/health")
def api_health():
    """Простой healthcheck для фронтенда: показывает, загружена ли модель и её ключевые параметры."""
    info = {
        "model_loaded": model is not None,
        "vocab_loaded": vocab is not None,
        "device": device,
        "arch": "gpt",
        "params": {
            "seq_len": getattr(cfg, "seq_len", None),
            "embed_dim": getattr(cfg, "embed_dim", None),
            "num_layers": getattr(cfg, "num_layers", None),
            "dropout": getattr(cfg, "dropout", None),
            "n_head": getattr(cfg, "n_head", None) or max(1, getattr(cfg, 'embed_dim', 64) // 64)
        },
        "last_error": last_error
    }
    return jsonify(info)


# Альтернативный путь для удобства: /health
@app.get("/health")
def api_health_alias():
    return api_health()


@app.route("/favicon.ico")
def favicon():
    svg = """<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'><defs><linearGradient id='g' x1='0%' x2='100%' y1='0%' y2='100%'><stop offset='0%' stop-color='#61f4c5'/><stop offset='100%' stop-color='#19b1ff'/></linearGradient></defs><rect width='32' height='32' rx='8' fill='#05030a'/><path d='M9 22c4.5-6 4.5-11 0-17h3c4 6 4 11 0 17zm11-6c2-3 2-6 0-9h3c2 3 2 6 0 9z' fill='url(#g)'/></svg>"""
    return Response(svg, mimetype="image/svg+xml")


@app.post("/api/auth/register")
def api_register():
    payload = request.get_json(silent=True) or {}
    username = (payload.get("username") or "").strip()
    email = (payload.get("email") or "").strip()
    password = payload.get("password") or ""
    if len(username) < 3:
        return jsonify({"message": "Имя должно содержать минимум 3 символа"}), 400
    if "@" not in email or "." not in email:
        return jsonify({"message": "Укажите корректный email"}), 400
    if len(password) < 4:
        return jsonify({"message": "Пароль должен быть длиной от 4 символов"}), 400
    try:
        user, token = auth_store.register_user(username, email, password)
    except AuthStoreError as error:
        return jsonify({"message": str(error)}), error.status
    profile = serialize_profile(user)
    return jsonify({"status": "ok", "profile": profile, "token": token}), 201


@app.post("/api/auth/login")
def api_login():
    payload = request.get_json(silent=True) or {}
    identifier = (payload.get("identifier") or "").strip()
    password = payload.get("password") or ""
    if not identifier or not password:
        return jsonify({"message": "Введите логин и пароль"}), 400
    try:
        user, token = auth_store.login_user(identifier, password)
    except AuthStoreError as error:
        return jsonify({"message": str(error)}), error.status
    profile = serialize_profile(user)
    return jsonify({"status": "ok", "profile": profile, "token": token})


@app.post("/api/auth/logout")
def api_logout():
    payload = request.get_json(silent=True) or {}
    token = (payload.get("token") or "").strip()
    if not token:
        return jsonify({"message": "token_required"}), 400
    auth_store.logout(token)
    return jsonify({"status": "ok"})


@app.post("/api/auth/session")
def api_session():
    payload = request.get_json(silent=True) or {}
    token = (payload.get("token") or "").strip()
    if not token:
        return jsonify({"message": "token_required"}), 400
    user = auth_store.resolve_session(token)
    if not user:
        return jsonify({"message": "Сессия недействительна"}), 401
    profile = serialize_profile(user)
    return jsonify({"status": "ok", "profile": profile})


@socketio.on("generate_text")
def handle_generate_text(payload):
    prompt = payload.get("prompt", "")
    temperature = float(payload.get("temperature", 0.7))
    top_k = int(payload.get("top_k", 40))
    top_p = float(payload.get("top_p", 0.9))
    max_tokens = int(payload.get("max_length", 200))
    print(f"[DEBUG] Received prompt: {prompt[:50]}...")
    print(f"[DEBUG] Model: {model is not None}, Vocab: {vocab is not None}, Device: {device}")
    try:
        emit("stream_start")
        if model and vocab:
            print(f"[DEBUG] Starting generation on {device}")
            prompt_token_ids = vocab.encode(prompt)
            if len(prompt_token_ids) < 5:
                temperature = min(temperature, 0.7)
                top_k = min(top_k, 30)
                top_p = min(top_p, 0.85)
                print("[DEBUG] Applied conservative sampling for short prompt")
            with torch.no_grad():
                start_ids = torch.tensor(
                    [prompt_token_ids],
                    dtype=torch.long,
                    device=device
                )
                generated = model.generate(
                    start_ids=start_ids,
                    max_new_tokens=max_tokens,
                    temperature=temperature,
                    top_k=top_k if top_k > 0 else 0,
                    top_p=top_p if 0 < top_p < 1 else 0.0,
                    stream=False
                )
            generated_ids = generated[0].tolist()
            new_token_ids = generated_ids[len(prompt_token_ids):] if prompt_token_ids else generated_ids
            generated_text = vocab.decode(new_token_ids)
            for char in generated_text:
                socketio.sleep(0.02)
                emit("stream_data", {"token": char})
            print(f"[DEBUG] Generation complete")
        else:
            # Demo fallback: не копируем промпт, а возвращаем объясняющее сообщение
            print("[DEBUG] Using demo mode (model not loaded)")
            demo_reply = "Сервер модели не загружен. Проверьте, что запущен backend с корректным checkpoint и параметрами (SEQ_LEN, EMBED_DIM, NUM_LAYERS, DROPOUT)."
            for char in demo_reply:
                socketio.sleep(0.02)
                emit("stream_data", {"token": char})
    except Exception as error:
        print(f"[ERROR] Generation failed: {error}")
        import traceback
        traceback.print_exc()
        emit("error", {"error": str(error)})
    finally:
        emit("stream_end")


def start_server(checkpoint_path: str | None = None, port: int = 5000) -> None:
    global model, vocab
    load_model(checkpoint_path)
    print(f"\nServer running at http://localhost:{port}\n")
    try:
        socketio.run(app, host="0.0.0.0", port=port, debug=False)
    except Exception as error:
        import traceback
        print("Server failed to start")
        traceback.print_exc()
        raise error


if __name__ == "__main__":
    checkpoint_candidates = [
        Path("outputs/checkpoints/best.pt"),
        Path("outputs/checkpoints/last.pt"),
        Path("outputs/checkpoints/step_0000500.pt")
    ]
    selected_path = None
    for candidate in checkpoint_candidates:
        if candidate.exists():
            selected_path = str(candidate)
            print(f"Using checkpoint: {candidate}")
            break
    if selected_path is None:
        print("Checkpoint not found, running demo mode")
    start_server(checkpoint_path=selected_path, port=5000)
