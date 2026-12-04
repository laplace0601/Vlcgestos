"""Control VLC (Play/Pause) using MediaPipe hand gestures and OpenCV.

No pointing or dragging required:
- Open palm (Open_Palm): resumes / continues playback.
- Closed fist (Closed_Fist): pauses / stops playback.

Includes a built-in Settings & VLC Web Setup window (press C or click the
Config button in the preview window) with persistent config.json beside
the script or executable.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np
import requests
from mediapipe.tasks.python import BaseOptions, vision

GESTURE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/"
    "gesture_recognizer/float16/latest/gesture_recognizer.task"
)

RESUME_GESTURE = "Open_Palm"
PAUSE_GESTURE = "Closed_Fist"
WINDOW_TITLE = "VLC Control por Gestos (MediaPipe + OpenCV)"

VLC_WEB_GUIDE = """¿Es necesario configurar VLC?
- Sin configurar nada: funciona con la tecla multimedia global de Windows
  (Play/Pause), pero si pausas o reanudas con el ratón/teclado en VLC
  el estado puede quedar invertido.
- Recomendado (Interfaz Web HTTP): permite leer el estado real de VLC
  (playing / paused) para que Mano abierta solo reanude y Mano cerrada
  solo pause, sin importar si también usas ratón/teclado ni qué ventana
  tenga el foco.

Pasos para activar VLC Web (una sola vez):
1. Abre VLC y entra en: Herramientas -> Preferencias (Ctrl + P).
2. Abajo a la izquierda, en "Mostrar ajustes", selecciona "Todo".
3. Ve a: Interfaz -> Interfaces principales y marca la casilla "Web".
4. Expande: Interfaz -> Interfaces principales -> Lua.
   En "Lua HTTP -> Contraseña" escribe: vlc1234
   (o la contraseña que configures arriba).
5. Haz clic en "Guardar", cierra VLC por completo y vuelve a abrirlo.
6. Pulsa "Probar conexión VLC Web" arriba para verificar."""


# ---------------------------------------------------------------------------
# Path & Persistent Config Helpers
# ---------------------------------------------------------------------------
def get_app_dir() -> Path:
    """Return directory containing the .exe (when frozen) or .py script."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def get_bundle_dir() -> Path:
    """Return directory containing bundled read-only resources."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parent


@dataclass
class AppConfig:
    vlc_mode: str = "auto"
    vlc_host: str = "127.0.0.1"
    vlc_port: int = 8080
    vlc_password: str = "vlc1234"
    hold_seconds: float = 0.35
    cooldown_seconds: float = 1.2
    confidence: float = 0.60
    camera: int = 0
    mirror: bool = True


def load_config(config_path: Path) -> AppConfig:
    """Load configuration from JSON file, falling back to defaults."""
    cfg = AppConfig()
    if not config_path.exists():
        return cfg
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            for key in asdict(cfg):
                if key in raw and raw[key] is not None:
                    expected_type = type(getattr(cfg, key))
                    try:
                        setattr(cfg, key, expected_type(raw[key]))
                    except (TypeError, ValueError):
                        pass
    except (OSError, json.JSONDecodeError):
        pass
    if cfg.vlc_mode not in ("auto", "http", "mediakey"):
        cfg.vlc_mode = "auto"
    return cfg


def save_config(config_path: Path, cfg: AppConfig) -> None:
    """Persist configuration to JSON file."""
    config_path.write_text(
        json.dumps(asdict(cfg), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# Windows SendInput helper for zero-config VK_MEDIA_PLAY_PAUSE fallback
# ---------------------------------------------------------------------------
VK_MEDIA_PLAY_PAUSE = 0xB3
INPUT_KEYBOARD = 1
KEYEVENTF_KEYUP = 0x0002


if sys.platform == "win32":
    ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32

    class _KEYBDINPUT(ctypes.Structure):
        _fields_ = [
            ("wVk", ctypes.c_ushort),
            ("wScan", ctypes.c_ushort),
            ("dwFlags", ctypes.c_ulong),
            ("time", ctypes.c_ulong),
            ("dwExtraInfo", ULONG_PTR),
        ]

    class _MOUSEINPUT(ctypes.Structure):
        _fields_ = [
            ("dx", ctypes.c_long),
            ("dy", ctypes.c_long),
            ("mouseData", ctypes.c_ulong),
            ("dwFlags", ctypes.c_ulong),
            ("time", ctypes.c_ulong),
            ("dwExtraInfo", ULONG_PTR),
        ]

    class _HARDWAREINPUT(ctypes.Structure):
        _fields_ = [
            ("uMsg", ctypes.c_ulong),
            ("wParamL", ctypes.c_ushort),
            ("wParamH", ctypes.c_ushort),
        ]

    class _INPUT_UNION(ctypes.Union):
        _fields_ = [
            ("ki", _KEYBDINPUT),
            ("mi", _MOUSEINPUT),
            ("hi", _HARDWAREINPUT),
        ]

    class _INPUT(ctypes.Structure):
        _fields_ = [
            ("type", ctypes.c_ulong),
            ("union", _INPUT_UNION),
        ]


def send_windows_media_play_pause() -> bool:
    """Send a global VK_MEDIA_PLAY_PAUSE keypress on Windows."""
    if sys.platform != "win32":
        return False

    down = _INPUT(
        type=INPUT_KEYBOARD,
        union=_INPUT_UNION(ki=_KEYBDINPUT(wVk=VK_MEDIA_PLAY_PAUSE, dwFlags=0)),
    )
    up = _INPUT(
        type=INPUT_KEYBOARD,
        union=_INPUT_UNION(
            ki=_KEYBDINPUT(wVk=VK_MEDIA_PLAY_PAUSE, dwFlags=KEYEVENTF_KEYUP)
        ),
    )
    inputs = (_INPUT * 2)(down, up)
    sent = ctypes.windll.user32.SendInput(2, inputs, ctypes.sizeof(_INPUT))
    return sent == 2


# ---------------------------------------------------------------------------
# Model download management
# ---------------------------------------------------------------------------
def ensure_gesture_model(app_dir: Path, bundle_dir: Optional[Path] = None) -> Path:
    """Locate bundled or local gesture_recognizer.task, downloading if missing."""
    local_dest = app_dir / "models" / "gesture_recognizer.task"
    if local_dest.exists() and local_dest.stat().st_size > 0:
        return local_dest

    if bundle_dir is not None:
        bundled = bundle_dir / "models" / "gesture_recognizer.task"
        if bundled.exists() and bundled.stat().st_size > 0:
            return bundled

    local_dest.parent.mkdir(parents=True, exist_ok=True)
    print("[Modelo] Descargando gesture_recognizer.task desde MediaPipe...")
    resp = requests.get(GESTURE_MODEL_URL, stream=True, timeout=60)
    resp.raise_for_status()
    tmp = local_dest.with_suffix(".tmp")
    with tmp.open("wb") as fh:
        for chunk in resp.iter_content(chunk_size=65536):
            if chunk:
                fh.write(chunk)
    tmp.replace(local_dest)
    print(f"[Modelo] Guardado en {local_dest}")
    return local_dest


# ---------------------------------------------------------------------------
# VLC Controller (HTTP Web Interface + Media Key fallback)
# ---------------------------------------------------------------------------
class VLCController:
    """Controls VLC playback via HTTP Web API with media-key fallback."""

    def __init__(
        self,
        mode: str = "auto",
        host: str = "127.0.0.1",
        port: int = 8080,
        password: str = "vlc1234",
        timeout: float = 0.4,
    ) -> None:
        self.mode = mode
        self.base_url = f"http://{host}:{port}/requests/status.json"
        self.password = password
        self.timeout = timeout
        self._session = requests.Session()
        self._http_available = False
        self._last_http_check = 0.0
        self.last_state: str = "unknown"
        self._assumed_state: Optional[str] = None

        if mode in ("auto", "http"):
            self._probe_http(force=True)

    @property
    def active_backend(self) -> str:
        """Return currently active VLC backend name."""
        if self.mode == "mediakey":
            return "mediakey"
        if self.mode == "http":
            return "http" if self._http_available else "http (sin conexion)"
        return "http" if self._http_available else "mediakey"

    def test_connection(self) -> tuple[bool, str]:
        """Test HTTP connectivity to VLC and return a user-friendly status."""
        try:
            resp = self._session.get(
                self.base_url,
                auth=("", self.password),
                timeout=max(self.timeout, 1.0),
            )
            if resp.status_code == 200:
                state = str(resp.json().get("state", "unknown")).lower()
                self._http_available = True
                self.last_state = state
                return True, f"Conectado a VLC Web (estado actual: {state})."
            if resp.status_code == 401:
                self._http_available = False
                return False, "Error 401: Contraseña incorrecta en VLC HTTP."
            self._http_available = False
            return False, f"VLC HTTP respondió con código {resp.status_code}."
        except requests.RequestException:
            self._http_available = False
            return False, (
                "No se pudo conectar con VLC Web.\n"
                "Verifica que VLC esté abierto y que activaste la interfaz Web."
            )

    def _http_request(self, params: Optional[dict[str, str]] = None) -> Optional[dict]:
        try:
            resp = self._session.get(
                self.base_url,
                params=params,
                auth=("", self.password),
                timeout=self.timeout,
            )
            if resp.status_code == 200:
                data = resp.json()
                self._http_available = True
                self.last_state = str(data.get("state", "unknown")).lower()
                return data
            self._http_available = False
        except requests.RequestException:
            self._http_available = False
        return None

    def _probe_http(self, force: bool = False) -> bool:
        now = time.monotonic()
        if not force and (now - self._last_http_check) < 3.0:
            return self._http_available
        self._last_http_check = now
        return self._http_request() is not None

    def get_state(self) -> str:
        """Query VLC state ('playing', 'paused', 'stopped', or 'unknown')."""
        if self.mode == "mediakey":
            return "unknown"
        if self._http_request() is not None:
            return self.last_state
        return "unknown"

    def pause(self) -> tuple[bool, str]:
        """Pause VLC (state-aware when using HTTP)."""
        if self.mode in ("auto", "http") and self._probe_http():
            state = self.get_state()
            if state in ("paused", "stopped"):
                return True, "Ya estaba en pausa"
            if state == "playing":
                if self._http_request({"command": "pl_pause"}) is not None:
                    return True, "Pausado (HTTP)"
            if self.mode == "http":
                return False, f"VLC en estado '{state}'"

        if self.mode == "http":
            return False, "Error HTTP VLC"

        if self._assumed_state == "paused":
            return True, "Ya estaba en pausa (local)"
        if send_windows_media_play_pause():
            self._assumed_state = "paused"
            return True, "Pausado (Tecla multimedia)"
        return False, "No se pudo pausar VLC"

    def resume(self) -> tuple[bool, str]:
        """Resume VLC (state-aware when using HTTP)."""
        if self.mode in ("auto", "http") and self._probe_http():
            state = self.get_state()
            if state == "playing":
                return True, "Ya estaba reproduciendo"
            if state == "paused":
                if self._http_request({"command": "pl_pause"}) is not None:
                    return True, "Reanudado (HTTP)"
            if state == "stopped":
                if self._http_request({"command": "pl_play"}) is not None:
                    return True, "Reproducido (HTTP)"
            if self.mode == "http":
                return False, f"VLC en estado '{state}'"

        if self.mode == "http":
            return False, "Error HTTP VLC"

        if self._assumed_state == "playing":
            return True, "Ya estaba reproduciendo (local)"
        if send_windows_media_play_pause():
            self._assumed_state = "playing"
            return True, "Reanudado (Tecla multimedia)"
        return False, "No se pudo reanudar VLC"


# ---------------------------------------------------------------------------
# Debounced Hold Timer
# ---------------------------------------------------------------------------
@dataclass
class HoldTimer:
    """Tracks continuous condition holds with flicker grace and cooldown."""

    hold_seconds: float
    cooldown_seconds: float = 0.0
    grace_seconds: float = 0.14

    _start_time: Optional[float] = field(default=None, init=False)
    _last_active_time: float = field(default=0.0, init=False)
    _inactive_since: Optional[float] = field(default=None, init=False)
    _fired_this_hold: bool = field(default=False, init=False)
    _cooldown_until: float = field(default=0.0, init=False)

    def reset(self) -> None:
        self._start_time = None
        self._inactive_since = None
        self._fired_this_hold = False

    def update(self, active: bool, now: float) -> tuple[bool, float]:
        """Update timer state; returns (triggered_now, progress_0_to_1)."""
        if now < self._cooldown_until:
            self.reset()
            return False, 0.0

        if active:
            if (
                self._inactive_since is not None
                and (now - self._inactive_since) > self.grace_seconds
            ):
                self.reset()
            self._inactive_since = None

            if self._start_time is None:
                self._start_time = now
            self._last_active_time = now
            elapsed = now - self._start_time

            if not self._fired_this_hold and elapsed >= self.hold_seconds:
                self._fired_this_hold = True
                if self.cooldown_seconds > 0:
                    self._cooldown_until = now + self.cooldown_seconds
                return True, 1.0

            if self._fired_this_hold:
                return False, 1.0

            progress = min(1.0, elapsed / self.hold_seconds) if self.hold_seconds > 0 else 1.0
            return False, progress

        if self._inactive_since is None:
            self._inactive_since = now

        if (
            self._start_time is not None
            and not self._fired_this_hold
            and (now - self._inactive_since) <= self.grace_seconds
        ):
            elapsed = self._last_active_time - self._start_time
            progress = min(1.0, elapsed / self.hold_seconds) if self.hold_seconds > 0 else 1.0
            return False, progress

        self.reset()
        return False, 0.0


# ---------------------------------------------------------------------------
# Hand Gesture Trigger (Open_Palm -> resume, Closed_Fist -> pause)
# ---------------------------------------------------------------------------
@dataclass
class HandStatus:
    detected_gesture: str = ""
    confidence: float = 0.0
    progress: float = 0.0
    action: Optional[str] = None  # "resume", "pause", or None
    hand_landmarks: list = field(default_factory=list)


class HandGestureTrigger:
    """Detects Open_Palm (resume) and Closed_Fist (pause) gestures."""

    def __init__(
        self,
        min_confidence: float = 0.60,
        hold_seconds: float = 0.35,
        cooldown_seconds: float = 1.2,
    ) -> None:
        self.min_confidence = min_confidence
        self.resume_timer = HoldTimer(
            hold_seconds=hold_seconds,
            cooldown_seconds=cooldown_seconds,
        )
        self.pause_timer = HoldTimer(
            hold_seconds=hold_seconds,
            cooldown_seconds=cooldown_seconds,
        )

    def evaluate(self, result, now: float) -> HandStatus:
        """Process a GestureRecognizerResult and return trigger status."""
        status = HandStatus()
        best_name = ""
        best_score = 0.0

        if result is not None and result.gestures:
            for hand_gestures in result.gestures:
                if not hand_gestures:
                    continue
                top = hand_gestures[0]
                if top.score > best_score:
                    best_name = top.category_name
                    best_score = float(top.score)
            status.hand_landmarks = result.hand_landmarks or []

        status.detected_gesture = best_name
        status.confidence = best_score

        confident = best_score >= self.min_confidence
        is_resume = confident and best_name == RESUME_GESTURE
        is_pause = confident and best_name == PAUSE_GESTURE

        resume_trig, resume_prog = self.resume_timer.update(is_resume, now)
        pause_trig, pause_prog = self.pause_timer.update(is_pause, now)

        status.progress = max(resume_prog, pause_prog)
        if resume_trig:
            status.action = "resume"
        elif pause_trig:
            status.action = "pause"

        return status


# ---------------------------------------------------------------------------
# Tkinter Settings & VLC Web Setup Window
# ---------------------------------------------------------------------------
def _ensure_tcl_tk_env() -> None:
    """Ensure TCL_LIBRARY/TK_LIBRARY resolve inside Windows virtualenvs."""
    if getattr(sys, "frozen", False):
        return
    tcl_root = Path(sys.base_prefix) / "tcl"
    if not tcl_root.is_dir():
        return
    for env_name, marker in (("TCL_LIBRARY", "init.tcl"), ("TK_LIBRARY", "tk.tcl")):
        if os.environ.get(env_name):
            continue
        match = next(
            (p for p in sorted(tcl_root.iterdir()) if p.is_dir() and (p / marker).is_file()),
            None,
        )
        if match is not None:
            os.environ[env_name] = str(match)


def show_error_popup(title: str, message: str) -> None:
    """Display a graphical error dialog (useful for --windowed executables)."""
    print(f"[{title}] {message}")
    try:
        _ensure_tcl_tk_env()
        import tkinter as tk
        from tkinter import messagebox

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        messagebox.showerror(title, message, parent=root)
        root.destroy()
    except Exception:
        pass


def open_config_dialog(cfg: AppConfig, config_path: Path) -> Optional[AppConfig]:
    """Open a modal Tkinter settings + VLC Web setup guide window."""
    _ensure_tcl_tk_env()
    import tkinter as tk
    from tkinter import ttk

    result_holder: dict[str, Optional[AppConfig]] = {"saved": None}

    root = tk.Tk()
    root.title("Configuración de VLC y Gestos")
    root.resizable(False, False)
    root.attributes("-topmost", True)

    main_frame = ttk.Frame(root, padding=14)
    main_frame.grid(row=0, column=0, sticky="nsew")

    # --- Section 1: VLC & Gesture Settings ---
    settings_box = ttk.LabelFrame(main_frame, text="Conexión VLC Web y Gestos", padding=10)
    settings_box.grid(row=0, column=0, sticky="ew")

    mode_var = tk.StringVar(value=cfg.vlc_mode)
    host_var = tk.StringVar(value=cfg.vlc_host)
    port_var = tk.StringVar(value=str(cfg.vlc_port))
    pass_var = tk.StringVar(value=cfg.vlc_password)
    hold_var = tk.StringVar(value=str(cfg.hold_seconds))
    cool_var = tk.StringVar(value=str(cfg.cooldown_seconds))
    conf_var = tk.StringVar(value=str(cfg.confidence))
    cam_var = tk.StringVar(value=str(cfg.camera))

    ttk.Label(settings_box, text="Modo VLC:").grid(row=0, column=0, sticky="w", pady=3)
    mode_combo = ttk.Combobox(
        settings_box,
        textvariable=mode_var,
        values=("auto", "http", "mediakey"),
        state="readonly",
        width=16,
    )
    mode_combo.grid(row=0, column=1, sticky="w", padx=(6, 16), pady=3)

    ttk.Label(settings_box, text="Host HTTP:").grid(row=0, column=2, sticky="w", pady=3)
    ttk.Entry(settings_box, textvariable=host_var, width=16).grid(
        row=0, column=3, sticky="w", padx=(6, 0), pady=3
    )

    ttk.Label(settings_box, text="Puerto HTTP:").grid(row=1, column=0, sticky="w", pady=3)
    ttk.Entry(settings_box, textvariable=port_var, width=18).grid(
        row=1, column=1, sticky="w", padx=(6, 16), pady=3
    )

    ttk.Label(settings_box, text="Contraseña VLC:").grid(row=1, column=2, sticky="w", pady=3)
    ttk.Entry(settings_box, textvariable=pass_var, width=16).grid(
        row=1, column=3, sticky="w", padx=(6, 0), pady=3
    )

    ttk.Label(settings_box, text="Tiempo gesto (s):").grid(row=2, column=0, sticky="w", pady=3)
    ttk.Entry(settings_box, textvariable=hold_var, width=18).grid(
        row=2, column=1, sticky="w", padx=(6, 16), pady=3
    )

    ttk.Label(settings_box, text="Enfriamiento (s):").grid(row=2, column=2, sticky="w", pady=3)
    ttk.Entry(settings_box, textvariable=cool_var, width=16).grid(
        row=2, column=3, sticky="w", padx=(6, 0), pady=3
    )

    ttk.Label(settings_box, text="Confianza (0-1):").grid(row=3, column=0, sticky="w", pady=3)
    ttk.Entry(settings_box, textvariable=conf_var, width=18).grid(
        row=3, column=1, sticky="w", padx=(6, 16), pady=3
    )

    ttk.Label(settings_box, text="Cámara (índice):").grid(row=3, column=2, sticky="w", pady=3)
    ttk.Entry(settings_box, textvariable=cam_var, width=16).grid(
        row=3, column=3, sticky="w", padx=(6, 0), pady=3
    )

    status_var = tk.StringVar(value="")
    status_label = ttk.Label(settings_box, textvariable=status_var, foreground="#1e6b34")
    status_label.grid(row=4, column=0, columnspan=4, sticky="w", pady=(8, 2))

    def _parse_fields() -> Optional[AppConfig]:
        try:
            port = int(port_var.get().strip())
            hold = max(0.05, float(hold_var.get().strip()))
            cool = max(0.1, float(cool_var.get().strip()))
            conf = min(0.99, max(0.1, float(conf_var.get().strip())))
            cam = max(0, int(cam_var.get().strip()))
        except ValueError:
            status_label.configure(foreground="#b02020")
            status_var.set("Revisa los campos numéricos (puerto, tiempos, confianza, cámara).")
            return None

        return AppConfig(
            vlc_mode=mode_var.get(),
            vlc_host=host_var.get().strip() or "127.0.0.1",
            vlc_port=port,
            vlc_password=pass_var.get(),
            hold_seconds=hold,
            cooldown_seconds=cool,
            confidence=conf,
            camera=cam,
            mirror=cfg.mirror,
        )

    def _test_vlc() -> None:
        parsed = _parse_fields()
        if parsed is None:
            return
        probe = VLCController(
            mode="http",
            host=parsed.vlc_host,
            port=parsed.vlc_port,
            password=parsed.vlc_password,
            timeout=1.0,
        )
        ok, msg = probe.test_connection()
        status_label.configure(foreground="#1e6b34" if ok else "#b02020")
        status_var.set(msg)

    def _save_and_close() -> None:
        parsed = _parse_fields()
        if parsed is None:
            return
        save_config(config_path, parsed)
        result_holder["saved"] = parsed
        root.destroy()

    btn_row = ttk.Frame(settings_box)
    btn_row.grid(row=5, column=0, columnspan=4, sticky="e", pady=(6, 0))
    ttk.Button(btn_row, text="Probar conexión VLC Web", command=_test_vlc).pack(
        side="left", padx=(0, 8)
    )
    ttk.Button(btn_row, text="Guardar y aplicar", command=_save_and_close).pack(
        side="left", padx=(0, 8)
    )
    ttk.Button(btn_row, text="Cancelar", command=root.destroy).pack(side="left")

    # --- Section 2: Step-by-step VLC Web Guide ---
    guide_box = ttk.LabelFrame(
        main_frame,
        text="Guía: Cómo activar la interfaz Web en VLC (Recomendado)",
        padding=10,
    )
    guide_box.grid(row=1, column=0, sticky="ew", pady=(12, 0))

    guide_text = tk.Text(
        guide_box,
        width=68,
        height=15,
        wrap="word",
        font=("Segoe UI", 9),
        relief="flat",
        background="#f5f5f5",
        padx=8,
        pady=8,
    )
    guide_text.insert("1.0", VLC_WEB_GUIDE)
    guide_text.configure(state="disabled")
    guide_text.pack(fill="both", expand=True)

    ttk.Label(
        main_frame,
        text=f"Archivo de configuración: {config_path}",
        font=("Segoe UI", 8),
        foreground="#555555",
    ).grid(row=2, column=0, sticky="w", pady=(8, 0))

    root.mainloop()
    return result_holder["saved"]


# ---------------------------------------------------------------------------
# Drawing / HUD Helpers
# ---------------------------------------------------------------------------
def _draw_progress_bar(
    frame: np.ndarray,
    x: int,
    y: int,
    width: int,
    height: int,
    progress: float,
    color: tuple[int, int, int],
    label: str,
) -> None:
    cv2.rectangle(frame, (x, y), (x + width, y + height), (50, 50, 50), -1)
    fill_w = int(width * max(0.0, min(1.0, progress)))
    if fill_w > 0:
        cv2.rectangle(frame, (x, y), (x + fill_w, y + height), color, -1)
    cv2.rectangle(frame, (x, y), (x + width, y + height), (180, 180, 180), 1)
    cv2.putText(
        frame,
        label,
        (x + 6, y + height - 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )


def draw_overlay(
    frame: np.ndarray,
    vlc_backend: str,
    hand_status: HandStatus,
    last_event: str,
    last_event_time: float,
    now: float,
) -> tuple[int, int, int, int]:
    """Draw hand landmarks, status HUD, and Config button; return button rect."""
    for landmarks in hand_status.hand_landmarks:
        vision.drawing_utils.draw_landmarks(
            frame,
            landmarks,
            vision.HandLandmarksConnections.HAND_CONNECTIONS,
        )

    h, w = frame.shape[:2]
    panel_w = min(490, w - 10)
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (panel_w, 122), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    cv2.putText(
        frame,
        f"VLC: {vlc_backend}  |  Abierta=Continuar  Cerrada=Pausar",
        (20, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (230, 230, 230),
        1,
        cv2.LINE_AA,
    )

    det = hand_status.detected_gesture or "-"
    if det == RESUME_GESTURE:
        bar_color = (60, 200, 90)
        label = f"Mano abierta -> Continuar ({int(hand_status.progress * 100)}%)"
    elif det == PAUSE_GESTURE:
        bar_color = (0, 150, 255)
        label = f"Mano cerrada -> Pausar ({int(hand_status.progress * 100)}%)"
    else:
        bar_color = (120, 120, 120)
        label = f"Gesto: {det} ({int(hand_status.progress * 100)}%)"

    _draw_progress_bar(frame, 20, 46, 330, 24, hand_status.progress, bar_color, label)

    # Clickable Config button inside the HUD
    btn_rect = (360, 46, panel_w - 10, 70)
    if btn_rect[2] > btn_rect[0] + 40:
        cv2.rectangle(frame, (btn_rect[0], btn_rect[1]), (btn_rect[2], btn_rect[3]), (45, 110, 190), -1)
        cv2.rectangle(frame, (btn_rect[0], btn_rect[1]), (btn_rect[2], btn_rect[3]), (200, 220, 255), 1)
        cv2.putText(
            frame,
            "[C] Config VLC",
            (btn_rect[0] + 8, btn_rect[1] + 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    cv2.putText(
        frame,
        "[C] Config VLC Web   [M] Espejo   [Q / ESC] Salir",
        (20, 104),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (180, 180, 180),
        1,
        cv2.LINE_AA,
    )

    if last_event and (now - last_event_time) < 2.5:
        cv2.putText(
            frame,
            last_event,
            (20, h - 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 255, 180),
            2,
            cv2.LINE_AA,
        )

    return btn_rect


# ---------------------------------------------------------------------------
# Main Application Loop
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Controla VLC con gestos de mano (MediaPipe + OpenCV): "
            "mano abierta continua, mano cerrada detiene."
        )
    )
    parser.add_argument("--hold", type=float, default=None, help="Segundos manteniendo gesto.")
    parser.add_argument("--cooldown", type=float, default=None, help="Enfriamiento (s).")
    parser.add_argument("--confidence", type=float, default=None, help="Confianza minima (0-1).")
    parser.add_argument(
        "--vlc-mode",
        choices=("auto", "http", "mediakey"),
        default=None,
        help="Backend para controlar VLC.",
    )
    parser.add_argument("--vlc-host", default=None, help="Host HTTP de VLC.")
    parser.add_argument("--vlc-port", type=int, default=None, help="Puerto HTTP de VLC.")
    parser.add_argument("--vlc-password", default=None, help="Contrasena HTTP de VLC.")
    parser.add_argument("--camera", type=int, default=None, help="Indice de webcam.")
    parser.add_argument(
        "--config",
        action="store_true",
        help="Abrir primero la ventana de configuracion y guia de VLC Web.",
    )
    parser.add_argument(
        "--no-window",
        action="store_true",
        help="Ejecutar en segundo plano sin ventana de vista previa.",
    )
    return parser


def merge_args_into_config(cfg: AppConfig, args: argparse.Namespace) -> AppConfig:
    """Apply explicit CLI overrides on top of saved AppConfig."""
    mapping = {
        "hold": "hold_seconds",
        "cooldown": "cooldown_seconds",
        "confidence": "confidence",
        "vlc_mode": "vlc_mode",
        "vlc_host": "vlc_host",
        "vlc_port": "vlc_port",
        "vlc_password": "vlc_password",
        "camera": "camera",
    }
    for arg_name, cfg_field in mapping.items():
        val = getattr(args, arg_name, None)
        if val is not None:
            setattr(cfg, cfg_field, val)
    return cfg


def _make_vlc_and_trigger(cfg: AppConfig) -> tuple[VLCController, HandGestureTrigger]:
    vlc = VLCController(
        mode=cfg.vlc_mode,
        host=cfg.vlc_host,
        port=cfg.vlc_port,
        password=cfg.vlc_password,
    )
    trigger = HandGestureTrigger(
        min_confidence=cfg.confidence,
        hold_seconds=cfg.hold_seconds,
        cooldown_seconds=cfg.cooldown_seconds,
    )
    return vlc, trigger


def run(args: argparse.Namespace) -> int:
    app_dir = get_app_dir()
    bundle_dir = get_bundle_dir()
    config_path = app_dir / "config.json"

    cfg = merge_args_into_config(load_config(config_path), args)
    if args.config:
        updated = open_config_dialog(cfg, config_path)
        if updated is not None:
            cfg = updated

    try:
        model_path = ensure_gesture_model(app_dir, bundle_dir)
    except Exception as exc:
        show_error_popup(
            "Error al cargar modelo",
            f"No se pudo obtener gesture_recognizer.task:\n{exc}",
        )
        return 1

    gesture_recognizer = vision.GestureRecognizer.create_from_options(
        vision.GestureRecognizerOptions(
            base_options=BaseOptions(model_asset_buffer=model_path.read_bytes()),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.55,
            min_hand_presence_confidence=0.55,
            min_tracking_confidence=0.55,
        )
    )

    vlc, hand_trigger = _make_vlc_and_trigger(cfg)

    cap = cv2.VideoCapture(cfg.camera)
    if not cap.isOpened():
        gesture_recognizer.close()
        show_error_popup(
            "Cámara no disponible",
            f"No se pudo abrir la cámara (índice {cfg.camera}).\n"
            "Verifica que no esté siendo usada por otra aplicación.",
        )
        return 1

    print(
        f"[Iniciado] VLC backend: {vlc.active_backend} | "
        "Mano abierta = continuar | Mano cerrada = detener"
    )

    last_event = ""
    last_event_time = 0.0
    last_ts_ms = -1
    start_monotonic = time.monotonic()
    config_btn_rect = (360, 46, 480, 70)
    open_config_requested = False

    def _on_mouse(event: int, x: int, y: int, _flags: int, _userdata) -> None:
        nonlocal open_config_requested
        if event == cv2.EVENT_LBUTTONDOWN:
            x1, y1, x2, y2 = config_btn_rect
            if x1 <= x <= x2 and y1 <= y <= y2:
                open_config_requested = True

    if not args.no_window:
        cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WINDOW_TITLE, _on_mouse)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.02)
                continue

            if cfg.mirror:
                frame = cv2.flip(frame, 1)

            now = time.monotonic()
            ts_ms = int((now - start_monotonic) * 1000)
            if ts_ms <= last_ts_ms:
                ts_ms = last_ts_ms + 1
            last_ts_ms = ts_ms

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            g_res = gesture_recognizer.recognize_for_video(mp_image, ts_ms)
            hand_status = hand_trigger.evaluate(g_res, now)

            if hand_status.action == "resume":
                _, label = vlc.resume()
                last_event = f"Mano abierta -> {label}"
                last_event_time = now
                print(f"[Accion] {last_event}")
            elif hand_status.action == "pause":
                _, label = vlc.pause()
                last_event = f"Mano cerrada -> {label}"
                last_event_time = now
                print(f"[Accion] {last_event}")

            if not args.no_window:
                config_btn_rect = draw_overlay(
                    frame=frame,
                    vlc_backend=vlc.active_backend,
                    hand_status=hand_status,
                    last_event=last_event,
                    last_event_time=last_event_time,
                    now=now,
                )
                cv2.imshow(WINDOW_TITLE, frame)
                key = cv2.waitKey(1) & 0xFF

                if cv2.getWindowProperty(WINDOW_TITLE, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key in (ord("q"), ord("Q"), 27):
                    break
                if key in (ord("m"), ord("M")):
                    cfg.mirror = not cfg.mirror
                    save_config(config_path, cfg)
                elif key in (ord("c"), ord("C")) or open_config_requested:
                    open_config_requested = False
                    updated = open_config_dialog(cfg, config_path)
                    if updated is not None:
                        cam_changed = updated.camera != cfg.camera
                        cfg = updated
                        vlc, hand_trigger = _make_vlc_and_trigger(cfg)
                        if cam_changed:
                            cap.release()
                            cap = cv2.VideoCapture(cfg.camera)
                        last_event = f"Configuracion aplicada ({vlc.active_backend})"
                        last_event_time = time.monotonic()
            else:
                time.sleep(0.01)
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if not args.no_window:
            cv2.destroyAllWindows()
        gesture_recognizer.close()

    return 0


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
