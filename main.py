"""
╔══════════════════════════════════════════════════════════════════════════╗
║         SISTEMA DE RECONHECIMENTO DE GESTOS — PETROBRAS                  ║
║         Detector de Mão Aberta / Fechada / Meio Termo                    ║
║  Stack : Python · OpenCV · MediaPipe ≥ 0.10 (Tasks API)                 ║
║  Visual: Verde=Aberta | Vermelho=Fechada | Amarelo=Meio Termo            ║
╚══════════════════════════════════════════════════════════════════════════╝

SETUP:
    pip install opencv-python mediapipe numpy
    O modelo hand_landmarker.task é baixado automaticamente.
"""

import cv2
import mediapipe as mp
import numpy as np
import urllib.request
import os
import sys
import time
import platform
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, List

from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

# ──────────────────────────────────────────────
# MODELO — download automático se ausente
# ──────────────────────────────────────────────
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)
MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task"
)


def ensure_model() -> str:
    if os.path.exists(MODEL_PATH) and os.path.getsize(MODEL_PATH) > 1024:
        return MODEL_PATH
    print(f"[INFO] Modelo não encontrado. Baixando de:\n       {MODEL_URL}")
    print("       Aguarde...")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        size_kb = os.path.getsize(MODEL_PATH) // 1024
        print(f"[INFO] Modelo salvo em: {MODEL_PATH} ({size_kb} KB)")
    except Exception as e:
        print(f"[ERRO] Falha no download: {e}")
        print("       Baixe manualmente e coloque em:", MODEL_PATH)
        sys.exit(1)
    return MODEL_PATH


# ──────────────────────────────────────────────
# CONSTANTES E CONFIGURAÇÃO
# ──────────────────────────────────────────────
FINGER_JOINTS = {
    "index":  [5, 6, 7, 8],
    "middle": [9, 10, 11, 12],
    "ring":   [13, 14, 15, 16],
    "pinky":  [17, 18, 19, 20],
}

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]

PREFERRED_WIDTH  = 1280
PREFERRED_HEIGHT = 720
PREFERRED_FPS    = 30

SMOOTH_WINDOW   = 5     # janela menor = mais responsivo
THRESHOLD_OPEN  = 0.52  # acima → ABERTA
THRESHOLD_CLOSE = 0.42  # abaixo → FECHADA
EMA_ALPHA       = 0.30  # mais alto = mais responsivo

# ─── CORES (BGR) ───
COLOR_OPEN   = (50,  210,  50)    # Verde  → ABERTA
COLOR_CLOSED = (40,   40, 220)    # Vermelho → FECHADA
COLOR_TRANS  = (30,  210, 240)    # Amarelo → MEIO TERMO
COLOR_WHITE  = (240, 240, 240)
COLOR_BLACK  = (10,   10,  10)
COLOR_GRAY   = (140, 140, 140)
COLOR_DARK   = (20,   20,  20)

# ─── Petrobras palette ───
COLOR_PETRO_DARK = (15,  35,  55)   # azul petróleo escuro
COLOR_PETRO_GOLD = (30, 160, 220)   # dourado (BGR)


# ──────────────────────────────────────────────
# DATACLASSES
# ──────────────────────────────────────────────
@dataclass
class GestureResult:
    label: str
    openness: float
    curl_per_finger: dict = field(default_factory=dict)
    confidence: float = 0.0
    hand_scale: float = 0.0
    n_extended: int = 0


# ──────────────────────────────────────────────
# FUNÇÕES MATEMÁTICAS CORE
# ──────────────────────────────────────────────
def angle_between_vectors(A: np.ndarray, B: np.ndarray, C: np.ndarray) -> float:
    v1 = A - B
    v2 = C - B
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return float(np.pi)
    cos_a = np.dot(v1, v2) / (n1 * n2)
    return float(np.arccos(np.clip(cos_a, -1.0, 1.0)))


def finger_curl(landmarks: list, joint_indices: list) -> float:
    pts = [
        np.array([landmarks[i].x, landmarks[i].y, landmarks[i].z])
        for i in joint_indices
    ]
    curls = []
    for i in range(len(pts) - 2):
        theta = angle_between_vectors(pts[i], pts[i + 1], pts[i + 2])
        curls.append(1.0 - theta / np.pi)
    return float(np.mean(curls)) if curls else 0.0


def thumb_openness(landmarks: list) -> float:
    wrist      = np.array([landmarks[0].x,  landmarks[0].y])
    middle_mcp = np.array([landmarks[9].x,  landmarks[9].y])
    palm_size  = np.linalg.norm(middle_mcp - wrist)
    if palm_size < 1e-6:
        return 0.5
    thumb_tip = np.array([landmarks[4].x,  landmarks[4].y])
    ring_mcp  = np.array([landmarks[13].x, landmarks[13].y])
    dist      = np.linalg.norm(thumb_tip - ring_mcp)
    return float(np.clip((dist / palm_size - 0.4) / 0.8, 0.0, 1.0))


def count_extended_fingers(landmarks: list) -> int:
    """
    Método robusto: conta dedos estendidos comparando TIP vs PIP vs MCP.
    Usa heurística de ângulo + posição Y para máxima confiabilidade.
    """
    # Pares: (TIP, DIP, PIP, MCP)
    finger_chain = [
        (8,  7,  6,  5),   # indicador
        (12, 11, 10, 9),   # médio
        (16, 15, 14, 13),  # anelar
        (20, 19, 18, 17),  # mínimo
    ]
    count = 0
    for tip, dip, pip, mcp in finger_chain:
        # Método 1: TIP acima do PIP (coordenada y menor = mais alto)
        tip_above_pip = landmarks[tip].y < landmarks[pip].y

        # Método 2: ângulo do dedo (esticado = ângulo amplo)
        mcp_pt  = np.array([landmarks[mcp].x,  landmarks[mcp].y,  landmarks[mcp].z])
        pip_pt  = np.array([landmarks[pip].x,  landmarks[pip].y,  landmarks[pip].z])
        tip_pt  = np.array([landmarks[tip].x,  landmarks[tip].y,  landmarks[tip].z])
        angle   = angle_between_vectors(mcp_pt, pip_pt, tip_pt)
        straight = angle > 2.0  # > ~115° = esticado

        if tip_above_pip and straight:
            count += 1
        elif tip_above_pip:  # confiança parcial
            count += 0.5

    # Polegar: compara X em vez de Y (polegar fica na lateral)
    thumb_tip = np.array([landmarks[4].x,  landmarks[4].y])
    thumb_ip  = np.array([landmarks[3].x,  landmarks[3].y])
    thumb_mcp = np.array([landmarks[2].x,  landmarks[2].y])
    thumb_dist = np.linalg.norm(thumb_tip - thumb_ip)
    palm_ref   = np.linalg.norm(
        np.array([landmarks[0].x, landmarks[0].y]) -
        np.array([landmarks[9].x, landmarks[9].y])
    )
    if palm_ref > 1e-6 and thumb_dist / palm_ref > 0.35:
        count += 1

    return int(round(count))


def hand_scale_value(landmarks: list) -> float:
    wrist      = np.array([landmarks[0].x, landmarks[0].y])
    middle_mcp = np.array([landmarks[9].x, landmarks[9].y])
    return float(np.linalg.norm(middle_mcp - wrist))


def compute_openness(landmarks: list) -> tuple:
    """
    Sistema híbrido:
    - Curl ratio via ângulos (escala-invariante)
    - Contagem de dedos estendidos (binário confiável)
    - Combinação ponderada para máxima robustez
    """
    curls: dict = {}
    for finger, joints in FINGER_JOINTS.items():
        curls[finger] = finger_curl(landmarks, joints)
    curls["thumb"] = 1.0 - thumb_openness(landmarks)

    weights = {"index": 1.3, "middle": 1.3, "ring": 1.0, "pinky": 0.8, "thumb": 0.6}
    total_w = sum(weights.values())
    curl_score = sum(curls[f] * weights[f] for f in curls) / total_w
    curl_openness = float(np.clip(1.0 - curl_score, 0.0, 1.0))

    # Contagem binária de dedos
    n_ext = count_extended_fingers(landmarks)
    finger_openness = n_ext / 5.0

    # Combinação: 60% curl + 40% contagem binária
    combined = 0.60 * curl_openness + 0.40 * finger_openness
    return float(np.clip(combined, 0.0, 1.0)), curls, n_ext


def classify_gesture(openness: float) -> str:
    if openness < THRESHOLD_CLOSE:
        return "FECHADA"
    elif openness > THRESHOLD_OPEN:
        return "ABERTA"
    return "MEIO TERMO"


def get_color(label: str) -> tuple:
    if label == "FECHADA":
        return COLOR_CLOSED   # Vermelho
    elif label == "ABERTA":
        return COLOR_OPEN     # Verde
    return COLOR_TRANS        # Amarelo


# ──────────────────────────────────────────────
# SUAVIZAÇÃO TEMPORAL
# ──────────────────────────────────────────────
class TemporalSmoother:
    def __init__(self, window: int = SMOOTH_WINDOW, alpha: float = EMA_ALPHA):
        self.window = window
        self.alpha  = alpha
        self.buffer: deque = deque(maxlen=window)
        self.ema: Optional[float] = None

    def update(self, value: float) -> float:
        self.buffer.append(value)
        sma = float(np.mean(self.buffer))
        if self.ema is None:
            self.ema = sma
        else:
            self.ema = self.alpha * sma + (1 - self.alpha) * self.ema
        return self.ema

    def reset(self):
        self.buffer.clear()
        self.ema = None


# ──────────────────────────────────────────────
# FPS
# ──────────────────────────────────────────────
class FPSCounter:
    def __init__(self, window: int = 30):
        self.times: deque = deque(maxlen=window)

    def tick(self) -> float:
        self.times.append(time.perf_counter())
        if len(self.times) < 2:
            return 0.0
        elapsed = self.times[-1] - self.times[0]
        return (len(self.times) - 1) / elapsed if elapsed > 0 else 0.0


# ──────────────────────────────────────────────
# CÂMERA — abertura robusta
# ──────────────────────────────────────────────
def open_camera() -> cv2.VideoCapture:
    system = platform.system()
    backends: List[int] = []
    if system == "Windows":
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
    elif system == "Linux":
        backends = [cv2.CAP_V4L2, cv2.CAP_ANY]
    elif system == "Darwin":
        backends = [cv2.CAP_AVFOUNDATION, cv2.CAP_ANY]
    else:
        backends = [cv2.CAP_ANY]

    for cam_idx in range(3):
        for backend in backends:
            try:
                cap = cv2.VideoCapture(cam_idx, backend)
                if not cap.isOpened():
                    cap.release()
                    continue
                ret, frame = cap.read()
                if not ret or frame is None or frame.size == 0:
                    cap.release()
                    continue
                print(f"[INFO] Câmera aberta: índice={cam_idx}, backend={backend}")
                cap.set(cv2.CAP_PROP_FRAME_WIDTH,  PREFERRED_WIDTH)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, PREFERRED_HEIGHT)
                cap.set(cv2.CAP_PROP_FPS,          PREFERRED_FPS)
                cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)
                actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                print(f"[INFO] Resolução: {actual_w}×{actual_h}")
                return cap
            except Exception:
                continue

    print("[ERRO] Nenhuma câmera encontrada nos índices 0-2.")
    sys.exit(1)


# ──────────────────────────────────────────────
# UTILITÁRIOS DE RENDERIZAÇÃO
# ──────────────────────────────────────────────
def draw_rounded_rect(img, x1, y1, x2, y2, radius, color, thickness=-1, alpha=1.0):
    """Retângulo com cantos arredondados, suporte a transparência."""
    if alpha < 1.0:
        overlay = img.copy()
        _rounded_rect_solid(overlay, x1, y1, x2, y2, radius, color)
        cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    else:
        _rounded_rect_solid(img, x1, y1, x2, y2, radius, color)


def _rounded_rect_solid(img, x1, y1, x2, y2, radius, color):
    cv2.rectangle(img, (x1 + radius, y1), (x2 - radius, y2), color, -1)
    cv2.rectangle(img, (x1, y1 + radius), (x2, y2 - radius), color, -1)
    for cx, cy in [(x1+radius, y1+radius), (x2-radius, y1+radius),
                   (x1+radius, y2-radius), (x2-radius, y2-radius)]:
        cv2.circle(img, (cx, cy), radius, color, -1)


def draw_gradient_bar(img, x, y, w, h, value, color_empty, color_fill):
    """Barra de progresso com gradiente."""
    cv2.rectangle(img, (x, y), (x+w, y+h), (30, 30, 30), -1)
    fill_w = int(value * w)
    if fill_w > 0:
        for i in range(fill_w):
            ratio = i / max(fill_w, 1)
            b = int(color_empty[0] + (color_fill[0] - color_empty[0]) * ratio)
            g = int(color_empty[1] + (color_fill[1] - color_empty[1]) * ratio)
            r = int(color_empty[2] + (color_fill[2] - color_empty[2]) * ratio)
            cv2.line(img, (x+i, y), (x+i, y+h), (b, g, r), 1)
    cv2.rectangle(img, (x, y), (x+w, y+h), (60, 60, 60), 1)


def put_text_shadow(img, text, pos, font, scale, color, thickness=2):
    """Texto com sombra para maior legibilidade."""
    x, y = pos
    cv2.putText(img, text, (x+2, y+2), font, scale, (0, 0, 0), thickness+2, cv2.LINE_AA)
    cv2.putText(img, text, pos, font, scale, color, thickness, cv2.LINE_AA)


def draw_finger_indicator(img, cx, cy, radius, label, value, color):
    """Indicador circular de dedo com preenchimento proporcional."""
    # Fundo
    cv2.circle(img, (cx, cy), radius, (40, 40, 40), -1)
    cv2.circle(img, (cx, cy), radius, (70, 70, 70), 1)
    # Arco de preenchimento proporcional à abertura
    angle = int(value * 360)
    if angle > 0:
        cv2.ellipse(img, (cx, cy), (radius-2, radius-2), -90, 0, angle, color, 3)
    # Label
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(label, font, 0.35, 1)
    cv2.putText(img, label, (cx - tw//2, cy + th//2), font, 0.35, COLOR_WHITE, 1, cv2.LINE_AA)


# ──────────────────────────────────────────────
# DETECTOR PRINCIPAL
# ──────────────────────────────────────────────
class HandGestureDetector:
    def __init__(self, model_path: str):
        base_options = mp_python.BaseOptions(model_asset_path=model_path)
        options = mp_vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=0.60,   # ↓ mais sensível
            min_hand_presence_confidence=0.55,
            min_tracking_confidence=0.55,
        )
        self.landmarker    = mp_vision.HandLandmarker.create_from_options(options)
        self.smoother      = TemporalSmoother()
        self.fps_counter   = FPSCounter()
        self.label_history: deque = deque(maxlen=7)
        self.last_label    = "—"
        self.last_openness = 0.5
        self.last_color    = COLOR_GRAY
        self.frame_count   = 0
        self.color_smooth  = np.array([140.0, 140.0, 140.0])  # BGR suavizado

    def _smooth_color(self, target: tuple, alpha=0.15) -> tuple:
        """Transição suave de cor para evitar flicker visual."""
        t = np.array(target, dtype=float)
        self.color_smooth = self.color_smooth * (1 - alpha) + t * alpha
        return tuple(int(c) for c in self.color_smooth)

    def process_frame(self, frame: np.ndarray) -> tuple:
        if frame is None or frame.size == 0:
            return frame, None

        frame = np.ascontiguousarray(frame)
        h, w  = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb.astype(np.uint8))

        try:
            mp_image  = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            detection = self.landmarker.detect(mp_image)
        except Exception as e:
            print(f"[AVISO] Erro na detecção: {e}")
            self._draw_background(frame, w, h, COLOR_GRAY)
            self._draw_hud(frame, w, h)
            self._draw_no_hand(frame, w, h)
            return frame, None

        result: Optional[GestureResult] = None

        if detection.hand_landmarks:
            landmarks = detection.hand_landmarks[0]
            raw_openness, curls, n_ext = compute_openness(landmarks)
            smooth_openness = self.smoother.update(raw_openness)
            label = classify_gesture(smooth_openness)

            self.label_history.append(label)
            final_label = max(set(self.label_history), key=self.label_history.count)
            confidence  = self.label_history.count(final_label) / len(self.label_history)

            result = GestureResult(
                label=final_label,
                openness=smooth_openness,
                curl_per_finger=curls,
                confidence=confidence,
                hand_scale=hand_scale_value(landmarks),
                n_extended=n_ext,
            )
            self.last_label    = final_label
            self.last_openness = smooth_openness

            target_color = get_color(final_label)
            current_color = self._smooth_color(target_color)

            self._draw_background(frame, w, h, current_color)
            self._draw_landmarks(frame, landmarks, w, h, current_color)
            self._draw_overlay(frame, result, w, h, current_color)
        else:
            self.smoother.update(0.5)
            self.label_history.clear()
            gray = self._smooth_color(COLOR_GRAY)
            self._draw_background(frame, w, h, gray)
            self._draw_no_hand(frame, w, h)

        self._draw_hud(frame, w, h)
        self.frame_count += 1
        return frame, result

    # ──────────────────────────────
    # FUNDO COM BORDA COLORIDA
    # ──────────────────────────────
    def _draw_background(self, frame, w: int, h: int, color: tuple):
        """Borda espessa colorida ao redor do frame para feedback imediato."""
        border = 12
        # Borda principal
        cv2.rectangle(frame, (0, 0), (w-1, h-1), color, border*2)
        # Segunda borda mais fina
        cv2.rectangle(frame, (border, border), (w-1-border, h-1-border),
                      tuple(int(c * 0.6) for c in color), 2)

        # Cantos decorativos (estilo industrial)
        corner_len = 60
        corner_thick = 5
        positions = [(0,0,1,1), (w-1,0,-1,1), (0,h-1,1,-1), (w-1,h-1,-1,-1)]
        for px, py, sx, sy in positions:
            cv2.line(frame, (px, py), (px + sx*corner_len, py), color, corner_thick)
            cv2.line(frame, (px, py), (px, py + sy*corner_len), color, corner_thick)

    # ──────────────────────────────
    # LANDMARKS COM VISUAL PREMIUM
    # ──────────────────────────────
    def _draw_landmarks(self, frame, landmarks, w: int, h: int, color: tuple):
        pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]

        # Conexões com brilho
        for a, b in HAND_CONNECTIONS:
            if a < len(pts) and b < len(pts):
                # Linha de brilho (mais clara)
                bright = tuple(min(255, int(c * 1.5)) for c in color)
                cv2.line(frame, pts[a], pts[b], (20, 20, 20), 5, cv2.LINE_AA)
                cv2.line(frame, pts[a], pts[b], bright, 2, cv2.LINE_AA)

        # Articulações — pontos por tamanho
        key_joints = {0: 10, 4: 8, 8: 8, 12: 8, 16: 8, 20: 8}  # grandes
        for i, pt in enumerate(pts):
            r = key_joints.get(i, 5)
            cv2.circle(frame, pt, r+3, COLOR_BLACK, -1, cv2.LINE_AA)
            cv2.circle(frame, pt, r,   color,       -1, cv2.LINE_AA)
            cv2.circle(frame, pt, r,   (220,220,220), 1, cv2.LINE_AA)

    # ──────────────────────────────
    # PAINEL LATERAL DIREITO
    # ──────────────────────────────
    def _draw_overlay(self, frame, r: GestureResult, w: int, h: int, color: tuple):
        font = cv2.FONT_HERSHEY_SIMPLEX

        # ════════════════════════════════
        # 1. LABEL CENTRAL GRANDE
        # ════════════════════════════════
        icons = {
            "ABERTA":     ("  MAO ABERTA  ",  "✦ 5 DEDOS LIVRES ✦"),
            "FECHADA":    ("  MAO FECHADA  ", "✦ PUNHO CERRADO  ✦"),
            "MEIO TERMO": ("  MEIO TERMO   ", "✦ TRANSICAO     ✦"),
        }
        main_text, sub_text = icons.get(r.label, (r.label, ""))

        scale_main = 1.6
        thick_main = 3
        (tw, th), _ = cv2.getTextSize(main_text, font, scale_main, thick_main)
        cx = w // 2 - tw // 2
        cy = 85

        # Placa de fundo
        pad = 18
        draw_rounded_rect(frame, cx - pad, cy - th - pad,
                          cx + tw + pad, cy + pad,
                          12, (15, 15, 15), alpha=0.85)
        draw_rounded_rect(frame, cx - pad, cy - th - pad,
                          cx + tw + pad, cy + pad,
                          12, color, thickness=3)

        # Texto principal
        put_text_shadow(frame, main_text, (cx, cy), font, scale_main, color, thick_main)

        # Sub-texto
        (sw, _), _ = cv2.getTextSize(sub_text, font, 0.5, 1)
        put_text_shadow(frame, sub_text, (w//2 - sw//2, cy + 32),
                        font, 0.5, tuple(min(255, int(c*0.8)) for c in color), 1)

        # ════════════════════════════════
        # 2. PAINEL DE DEDOS (lado direito)
        # ════════════════════════════════
        panel_w = 170
        panel_x = w - panel_w - 15
        panel_y = 20
        panel_h = 310

        draw_rounded_rect(frame, panel_x, panel_y,
                          panel_x + panel_w, panel_y + panel_h,
                          10, (18, 18, 18), alpha=0.88)
        draw_rounded_rect(frame, panel_x, panel_y,
                          panel_x + panel_w, panel_y + panel_h,
                          10, (60, 60, 60), thickness=1)

        put_text_shadow(frame, "  DEDOS", (panel_x + 10, panel_y + 26),
                        font, 0.55, COLOR_PETRO_GOLD, 1)
        cv2.line(frame, (panel_x+8, panel_y+33),
                 (panel_x+panel_w-8, panel_y+33), (60,60,60), 1)

        fingers_info = [
            ("Polegar", "POL", "thumb"),
            ("Indicador", "IND", "index"),
            ("Medio",    "MED", "middle"),
            ("Anelar",   "ANE", "ring"),
            ("Minimo",   "MIN", "pinky"),
        ]
        circ_r = 22
        circ_spacing = 52
        circ_start_y = panel_y + 65
        circ_x = panel_x + panel_w // 2

        for i, (full, short, key) in enumerate(fingers_info):
            curl_v  = r.curl_per_finger.get(key, 0.0)
            open_v  = 1.0 - curl_v
            cy_circ = circ_start_y + i * circ_spacing

            # Indica se o dedo está estendido ou dobrado
            dedo_color = color if open_v > 0.5 else (60, 60, 80)
            draw_finger_indicator(frame, circ_x, cy_circ, circ_r,
                                  short, open_v, dedo_color)

            # Mini-barra lateral
            bx = panel_x + 8
            bw = 28
            bh = 8
            by = cy_circ - bh // 2
            draw_gradient_bar(frame, bx, by, bw, bh, open_v,
                              (50, 50, 50), dedo_color)

        # ════════════════════════════════
        # 3. CONTADOR DE DEDOS
        # ════════════════════════════════
        count_text = f"{r.n_extended}/5"
        put_text_shadow(frame, count_text,
                        (panel_x + panel_w//2 - 18, panel_y + panel_h - 12),
                        font, 0.6, color, 2)

        # ════════════════════════════════
        # 4. BARRA DE ABERTURA (inferior)
        # ════════════════════════════════
        bar_x = 20
        bar_y = h - 80
        bar_w = min(400, w - panel_w - 50)
        bar_h = 28

        draw_rounded_rect(frame, bar_x - 5, bar_y - 30,
                          bar_x + bar_w + 5, bar_y + bar_h + 10,
                          8, (18, 18, 18), alpha=0.85)

        put_text_shadow(frame, f"ABERTURA  {r.openness * 100:.0f}%",
                        (bar_x, bar_y - 8), font, 0.55, COLOR_WHITE, 1)

        # Marcadores de threshold
        t1_x = bar_x + int(THRESHOLD_CLOSE * bar_w)
        t2_x = bar_x + int(THRESHOLD_OPEN  * bar_w)
        draw_gradient_bar(frame, bar_x, bar_y, bar_w, bar_h,
                          r.openness, (60, 60, 60), color)
        cv2.line(frame, (t1_x, bar_y - 4), (t1_x, bar_y + bar_h + 4), COLOR_CLOSED, 2)
        cv2.line(frame, (t2_x, bar_y - 4), (t2_x, bar_y + bar_h + 4), COLOR_OPEN,   2)

        # ════════════════════════════════
        # 5. CONFIANÇA
        # ════════════════════════════════
        conf_pct = int(r.confidence * 100)
        conf_color = (50, 200, 50) if conf_pct >= 80 else (30, 180, 220) if conf_pct >= 50 else (50, 50, 180)
        put_text_shadow(frame, f"CONF: {conf_pct}%",
                        (bar_x, bar_y + bar_h + 22), font, 0.5, conf_color, 1)

    # ──────────────────────────────
    # SEM MÃO DETECTADA
    # ──────────────────────────────
    def _draw_no_hand(self, frame, w: int, h: int):
        font = cv2.FONT_HERSHEY_SIMPLEX
        msg1 = "NENHUMA MAO DETECTADA"
        msg2 = "Posicione a mao em frente a camera"
        (mw1, _), _ = cv2.getTextSize(msg1, font, 0.9, 2)
        (mw2, _), _ = cv2.getTextSize(msg2, font, 0.5, 1)

        draw_rounded_rect(frame, w//2 - mw1//2 - 20, h//2 - 50,
                          w//2 + mw1//2 + 20, h//2 + 50,
                          12, (20, 20, 20), alpha=0.85)

        put_text_shadow(frame, msg1, (w//2 - mw1//2, h//2),
                        font, 0.9, COLOR_GRAY, 2)
        put_text_shadow(frame, msg2, (w//2 - mw2//2, h//2 + 32),
                        font, 0.5, (100, 100, 100), 1)

    # ──────────────────────────────
    # HUD
    # ──────────────────────────────
    def _draw_hud(self, frame, w: int, h: int):
        fps  = self.fps_counter.tick()
        font = cv2.FONT_HERSHEY_SIMPLEX

        # Barra superior com logo Petrobras
        draw_rounded_rect(frame, 15, 5, 260, 38, 6, (18, 18, 18), alpha=0.80)
        put_text_shadow(frame, "PETROBRAS  |  SHARKS SAFE AI",
                        (22, 28), font, 0.45, COLOR_PETRO_GOLD, 1)

        # FPS
        fps_color = (50, 220, 50) if fps >= 25 else (30, 180, 220) if fps >= 15 else (50, 50, 200)
        put_text_shadow(frame, f"FPS {fps:.0f}", (w - 90, 28),
                        font, 0.55, fps_color, 1)

        # Rodapé
        hint = "[VERDE=ABERTA]  [VERMELHO=FECHADA]  [AMARELO=MEIO TERMO]  [Q/ESC=SAIR]"
        (hw, _), _ = cv2.getTextSize(hint, font, 0.38, 1)
        put_text_shadow(frame, hint, (w//2 - hw//2, h - 8),
                        font, 0.38, (80, 80, 80), 1)

    def close(self):
        try:
            self.landmarker.close()
        except Exception:
            pass


# ──────────────────────────────────────────────
# MAIN LOOP
# ──────────────────────────────────────────────
def main():
    model_path = ensure_model()
    cap        = open_camera()
    detector   = HandGestureDetector(model_path)

    window_name = "Petrobras — Detector Gestual C/O"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cam_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    cam_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cv2.resizeWindow(window_name, cam_w, cam_h)

    print("═" * 60)
    print("  PETROBRAS — SharksSafeAI")
    print("  VERDE     = Mão ABERTA")
    print("  VERMELHO  = Mão FECHADA")
    print("  AMARELO   = MEIO TERMO")
    print("  Q / ESC para sair")
    print("═" * 60)

    consecutive_failures = 0
    MAX_FAILURES = 30

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None or frame.size == 0:
                consecutive_failures += 1
                if consecutive_failures >= MAX_FAILURES:
                    print("[ERRO] Câmera parou de responder. Encerrando.")
                    break
                time.sleep(0.033)
                continue

            consecutive_failures = 0
            frame = cv2.flip(frame, 1)
            frame, _ = detector.process_frame(frame)
            cv2.imshow(window_name, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break

    except KeyboardInterrupt:
        print("\n[INFO] Interrompido (Ctrl+C).")
    finally:
        detector.close()
        cap.release()
        cv2.destroyAllWindows()
        print("[INFO] Sistema encerrado.")


if __name__ == "__main__":
    main()