import os
import glob
import time
import socket
import random
import urllib.request
import threading
import multiprocessing as mp_proc
from multiprocessing import shared_memory
import numpy as np
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import pyvirtualcam
import sounddevice as sd
import soundfile as sf
from pedalboard import Pedalboard, PitchShift, Distortion, Bitcrush, HighpassFilter
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import HTMLResponse
from PIL import Image, ImageDraw, ImageFont
import uvicorn
import mss


class AppState:
    def __init__(self):
        self.lock = threading.Lock()
        self.video_mode = 'camera'
        self.bg_mode = 'none'
        self.lasers = False
        self.censor = False
        self.mlg_glasses = False
        self.long_nose = False
        self.nose_length = 1.0
        self.nose_wobble = 1.0
        self.nose_gravity = 1.0
        self.potato_mode = False
        self.scream_zoom = False
        self.scream_threshold = 0.035
        self.rgb_r = 1.0
        self.rgb_g = 1.0
        self.rgb_b = 1.0
        self.shake_frames = 0
        self.flash_alpha = 0.0
        self.explosion_frames = []
        self.explosion_idx = -1
        self.bg_image = None
        self.stub_image = None
        self.glasses_image = None
        self.frozen_frame = None
        self.pitch_semitones = 0.0
        self.distortion_db = 0.0
        self.radio_effect = False
        self.auto_ducking = True
        self.mic_rms = 0.0
        self.soundpad_vol = 0.8
        self.monitor_soundpad = True
        self.monitor_voice = False
        self.monitor_vol = 0.6
        self.active_sounds = []
        self.sound_bank = {}
        self.finger_poly_mode = 'none'
        self.screen_share = False
        self.screen_alpha = 0.5
        self.stamp_clone_req = False
        self.clear_clones_req = False
        self.meme_top = ""
        self.meme_bottom = ""
        self.ticker_enabled = False
        self.ticker_text = "СРОЧНЫЕ НОВОСТИ: СТРИМЕР ПОДКЛЮЧИЛ ВЕБ-КАМЕРУ // ПОДКЛЮЧАЕМСЯ К ЭФИРУ"
        self.ticker_speed = 4.0
        self.skin_recolor = False
        self.skin_hue = 60
        self.skin_sat = 1.4



state = AppState()
screen_active_flag = mp_proc.Event()

WIDTH, HEIGHT = 1280, 720
FPS = 60
SAMPLE_RATE = 44100
BLOCK_SIZE = 1024
FRAME_BYTES = WIDTH * HEIGHT * 3
os.makedirs("assets", exist_ok=True)

SEG_MODEL_PATH = os.path.join("assets", "selfie_segmenter.tflite")
FACE_MODEL_PATH = os.path.join("assets", "face_landmarker.task")
HAND_MODEL_PATH = os.path.join("assets", "hand_landmarker.task")
HAND_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
SEG_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite"
FACE_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"


class NosePhysics:
    def __init__(self):
        self.initialized = False
        self.tip_x = 0.0
        self.tip_y = 0.0
        self.vx = 0.0
        self.vy = 0.0

    def reset(self):
        self.initialized = False
        self.vx = 0.0
        self.vy = 0.0

    def step(self, target_x, target_y, wobble=1.0, gravity_scale=1.0):
        if not self.initialized:
            self.tip_x = float(target_x)
            self.tip_y = float(target_y)
            self.vx = 0.0
            self.vy = 0.0
            self.initialized = True
            return self.tip_x, self.tip_y

        w = float(np.clip(wobble, 0.05, 2.5))
        g = float(np.clip(gravity_scale, 0.0, 2.5))

        stiffness = float(np.clip(0.24 / (w ** 0.8), 0.035, 0.65))
        damping = float(np.clip(0.74 + w * 0.095, 0.65, 0.94))
        gravity = 2.6 * g

        ax = (target_x - self.tip_x) * stiffness
        ay = (target_y - self.tip_y) * stiffness + gravity

        self.vx = (self.vx + ax) * damping
        self.vy = (self.vy + ay) * damping

        self.tip_x += self.vx
        self.tip_y += self.vy
        return self.tip_x, self.tip_y


nose_physics = NosePhysics()


def ensure_models():
    for path, url, name in [
        (SEG_MODEL_PATH, SEG_MODEL_URL, "Selfie Segmenter"),
        (FACE_MODEL_PATH, FACE_MODEL_URL, "Face Landmarker"),
        (HAND_MODEL_PATH, HAND_MODEL_URL, "Hand Landmarker")
    ]:
        if not os.path.exists(path):
            try:
                print(f"[INIT] Downloading {name} model...")
                urllib.request.urlretrieve(url, path)
                print(f"[INIT] {name} saved.")
            except Exception as e:
                print(f"[WARNING] Could not download {name}: {e}")


def resize_center_crop(img, target_w, target_h):
    h, w = img.shape[:2]
    target_ratio = target_w / target_h
    img_ratio = w / h
    if img_ratio > target_ratio:
        new_w = int(h * target_ratio)
        offset = (w - new_w) // 2
        cropped = img[:, offset:offset + new_w]
    else:
        new_h = int(w / target_ratio)
        offset = (h - new_h) // 2
        cropped = img[offset:offset + new_h, :]
    return cv2.resize(cropped, (target_w, target_h), interpolation=cv2.INTER_AREA)

def fast_blend(fg, bg, alpha_f32):
    a = (alpha_f32 * 256).astype(np.uint16)
    inv_a = 256 - a
    return ((fg.astype(np.uint16) * a + bg.astype(np.uint16) * inv_a) >> 8).astype(np.uint8)


def create_default_mlg_glasses():
    grid = [
        "111111111111111111111111111111",
        "111111111111111111111111111111",
        "001122211111000000112221111100",
        "001112221111000000111222111100",
        "000111222110000000011122211000",
        "000011111100000000001111110000",
    ]
    scale = 10
    h, w = len(grid) * scale, len(grid[0]) * scale
    img = np.zeros((h, w, 4), dtype=np.uint8)
    for r, row in enumerate(grid):
        for c, val in enumerate(row):
            if val == '1':
                img[r * scale:(r + 1) * scale, c * scale:(c + 1) * scale] = (15, 15, 15, 255)
            elif val == '2':
                img[r * scale:(r + 1) * scale, c * scale:(c + 1) * scale] = (255, 255, 255, 255)
    return img


def load_assets():
    if os.path.exists("assets/stub.jpg"):
        state.stub_image = resize_center_crop(cv2.imread("assets/stub.jpg"), WIDTH, HEIGHT)
    else:
        stub = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        cv2.putText(stub, "CAMERA OFFLINE // BRB", (360, 370), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
        state.stub_image = stub

    if os.path.exists("assets/bg.jpg"):
        state.bg_image = resize_center_crop(cv2.imread("assets/bg.jpg"), WIDTH, HEIGHT)
    else:
        bg = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        bg[:] = (30, 30, 30)
        cv2.putText(bg, "CUSTOM BACKGROUND", (420, 370), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (200, 200, 200), 2)
        state.bg_image = bg

    if os.path.exists("assets/glasses.png"):
        g_img = cv2.imread("assets/glasses.png", cv2.IMREAD_UNCHANGED)
        if g_img is not None:
            if g_img.shape[2] == 3:
                g_img = cv2.cvtColor(g_img, cv2.COLOR_BGR2BGRA)
            state.glasses_image = g_img
    if state.glasses_image is None:
        state.glasses_image = create_default_mlg_glasses()

    if os.path.exists("assets/explosion.mp4"):
        cap = cv2.VideoCapture("assets/explosion.mp4")
        frames = []
        while True:
            ret, f = cap.read()
            if not ret:
                break
            frames.append(resize_center_crop(f, WIDTH, HEIGHT))
        cap.release()
        state.explosion_frames = frames

    for path in glob.glob("assets/*.*"):
        if path.lower().endswith((".wav", ".mp3", ".ogg", ".flac")):
            base = os.path.basename(path)
            name = os.path.splitext(base)[0].upper()[:18]
            data, sr = sf.read(path, dtype='float32', always_2d=True)
            mono = data.mean(axis=1)
            if sr != SAMPLE_RATE:
                x_old = np.linspace(0, 1, len(mono))
                x_new = np.linspace(0, 1, int(len(mono) * SAMPLE_RATE / sr))
                mono = np.interp(x_new, x_old, mono).astype(np.float32)
            state.sound_bank[name] = mono

    if not state.sound_bank:
        t = np.linspace(0, 1.2, int(SAMPLE_RATE * 1.2), dtype=np.float32)
        boom = np.sin(2 * np.pi * np.linspace(150, 30, len(t)) * t) * np.exp(-3 * t)
        beep = np.sin(2 * np.pi * 880 * t[:SAMPLE_RATE // 3]) * 0.5
        state.sound_bank["VINE_BOOM_SYNTH"] = boom.astype(np.float32)
        state.sound_bank["BEEP_CENSOR"] = beep.astype(np.float32)

def camera_capture_process(shm_name, stop_flag):
    shm = shared_memory.SharedMemory(name=shm_name)
    buf = np.ndarray((HEIGHT, WIDTH, 3), dtype=np.uint8, buffer=shm.buf)
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    try:
        while not stop_flag.is_set():
            ret, raw = cap.read()
            if ret and raw is not None:
                processed = cv2.flip(resize_center_crop(raw, WIDTH, HEIGHT), 1)
                np.copyto(buf, processed)
            else:
                time.sleep(0.01)
    finally:
        cap.release()
        shm.close()


def screen_capture_process(shm_name, stop_flag, active_flag):
    shm = shared_memory.SharedMemory(name=shm_name)
    buf = np.ndarray((HEIGHT, WIDTH, 3), dtype=np.uint8, buffer=shm.buf)
    with mss.mss() as sct:
        monitor = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
        try:
            while not stop_flag.is_set():
                if active_flag.is_set():
                    try:
                        raw = np.array(sct.grab(monitor))[:, :, :3]
                        resized = resize_center_crop(raw, WIDTH, HEIGHT)
                        np.copyto(buf, resized)
                    except Exception as e:
                        print(f"[SCREEN ERROR] {e}")
                        time.sleep(0.2)
                else:
                    time.sleep(0.05)
        finally:
            shm.close()


def find_vb_cable_device():
    for idx, dev in enumerate(sd.query_devices()):
        if "CABLE Input" in dev['name'] and dev['max_output_channels'] > 0:
            return idx
    return None


voice_monitor_buffer = np.zeros(BLOCK_SIZE, dtype=np.float32)


def audio_worker():
    global voice_monitor_buffer
    vb_idx = find_vb_cable_device()
    default_in, default_out = sd.default.device
    board = Pedalboard([
        PitchShift(semitones=0.0),
        Distortion(drive_db=0.0),
        Bitcrush(bit_depth=16),
        HighpassFilter(cutoff_frequency_hz=80)
    ])

    def virtual_mic_callback(indata, outdata, frames, time_info, status):
        global voice_monitor_buffer
        mic = indata[:, 0].copy()
        rms = float(np.sqrt(np.mean(mic ** 2)))
        state.mic_rms = rms

        board[0].semitones = state.pitch_semitones
        board[1].drive_db = state.distortion_db
        board[2].bit_depth = 5 if state.radio_effect else 16
        board[3].cutoff_frequency_hz = 500 if state.radio_effect else 80

        processed_mic = board(mic, SAMPLE_RATE)
        voice_monitor_buffer = processed_mic.copy()

        pad_mix = np.zeros(frames, dtype=np.float32)
        with state.lock:
            for item in state.active_sounds:
                snd, pos_virt, _ = item
                if pos_virt < len(snd):
                    chunk = snd[pos_virt:pos_virt + frames]
                    pad_mix[:len(chunk)] += chunk
                    item[1] = pos_virt + frames

        duck_factor = 0.25 if (state.auto_ducking and rms > 0.04) else 1.0
        pad_mix *= (state.soundpad_vol * duck_factor)
        out_mix = np.clip(processed_mic + pad_mix, -1.0, 1.0)
        outdata[:, 0] = out_mix
        if outdata.shape[1] > 1:
            outdata[:, 1] = out_mix

    def headphones_callback(outdata, frames, time_info, status):
        mon_mix = np.zeros(frames, dtype=np.float32)
        if state.monitor_soundpad:
            with state.lock:
                remaining = []
                for item in state.active_sounds:
                    snd, pos_virt, pos_mon = item
                    if pos_mon < len(snd):
                        chunk = snd[pos_mon:pos_mon + frames]
                        mon_mix[:len(chunk)] += chunk
                        item[2] = pos_mon + frames
                    if item[1] < len(snd) or item[2] < len(snd):
                        remaining.append(item)
                state.active_sounds = remaining

        if state.monitor_voice and len(voice_monitor_buffer) == frames:
            mon_mix += voice_monitor_buffer

        mon_mix = np.clip(mon_mix * state.monitor_vol, -1.0, 1.0)
        outdata[:, 0] = mon_mix
        if outdata.shape[1] > 1:
            outdata[:, 1] = mon_mix

    try:
        s_virt = sd.Stream(
            device=(default_in, vb_idx),
            samplerate=SAMPLE_RATE,
            blocksize=BLOCK_SIZE,
            channels=1,
            dtype='float32',
            callback=virtual_mic_callback
        )
        s_hp = sd.OutputStream(
            device=default_out,
            samplerate=SAMPLE_RATE,
            blocksize=BLOCK_SIZE,
            channels=2,
            dtype='float32',
            callback=headphones_callback
        )
        with s_virt, s_hp:
            print("[AUDIO] Virtual mic & headphones monitor started.")
            while True:
                time.sleep(0.1)
    except Exception as e:
        print(f"[AUDIO WARNING] {e}")
        with sd.OutputStream(
            device=default_out,
            samplerate=SAMPLE_RATE,
            blocksize=BLOCK_SIZE,
            channels=2,
            dtype='float32',
            callback=headphones_callback
        ):
            while True:
                time.sleep(0.1)


def get_face_normal(landmarks):
    left_cheek = landmarks[234]
    right_cheek = landmarks[454]
    forehead = landmarks[10]
    chin = landmarks[152]

    v_right = np.array([
        right_cheek.x - left_cheek.x,
        right_cheek.y - left_cheek.y,
        right_cheek.z - left_cheek.z
    ], dtype=np.float32)

    v_down = np.array([
        chin.x - forehead.x,
        chin.y - forehead.y,
        chin.z - forehead.z
    ], dtype=np.float32)

    normal = np.cross(v_down, v_right)
    norm_len = np.linalg.norm(normal)
    if norm_len > 1e-6:
        normal /= norm_len
    return normal


def draw_lasers(frame, landmarks):
    h, w, _ = frame.shape
    glow_layer = np.zeros_like(frame)
    left_eye = landmarks[468]
    right_eye = landmarks[473]

    normal = get_face_normal(landmarks)
    nx = float(normal[0])
    ny = float(normal[1])
    beam_length = 20000.0

    for eye in (left_eye, right_eye):
        ex, ey = int(eye.x * w), int(eye.y * h)
        perspective_x = (ex - w * 0.5) * 1.8
        perspective_y = (ey - h * 0.5) * 1.8
        end_x = int(ex + nx * beam_length + perspective_x)
        end_y = int(ey + ny * beam_length + perspective_y)

        cv2.line(glow_layer, (ex, ey), (end_x, end_y), (0, 0, 255), 22)
        cv2.line(glow_layer, (ex, ey), (end_x, end_y), (80, 120, 255), 11)
        cv2.line(glow_layer, (ex, ey), (end_x, end_y), (255, 255, 255), 5)

        cv2.circle(glow_layer, (ex, ey), 24, (0, 30, 255), -1)
        cv2.circle(glow_layer, (ex, ey), 13, (80, 120, 255), -1)
        cv2.circle(glow_layer, (ex, ey), 7, (255, 255, 255), -1)

    glow_layer = cv2.GaussianBlur(glow_layer, (21, 21), 0)
    return cv2.add(frame, glow_layer)

def draw_censor_bar(frame, landmarks):
    h, w, _ = frame.shape
    p1 = landmarks[33]
    p2 = landmarks[263]
    x1, y1 = int(p1.x * w) - 35, int(p1.y * h) - 25
    x2, y2 = int(p2.x * w) + 35, int(p2.y * h) + 25
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), -1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 2)
    return frame


def draw_mlg_glasses(frame, landmarks, glasses_bgra):
    if glasses_bgra is None:
        return frame

    h, w, _ = frame.shape
    left_outer = landmarks[33]
    right_outer = landmarks[263]

    x1, y1 = left_outer.x * w, left_outer.y * h
    x2, y2 = right_outer.x * w, right_outer.y * h

    cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
    eye_dist = np.hypot(x2 - x1, y2 - y1)
    angle = -np.degrees(np.arctan2(y2 - y1, x2 - x1))

    target_w = max(10, int(eye_dist * 2.1))
    gh, gw = glasses_bgra.shape[:2]
    target_h = max(10, int(target_w * (gh / gw)))

    resized = cv2.resize(glasses_bgra, (target_w, target_h), interpolation=cv2.INTER_AREA)

    diag = int(np.hypot(target_w, target_h))
    canvas = np.zeros((diag, diag, 4), dtype=np.uint8)
    ox, oy = (diag - target_w) // 2, (diag - target_h) // 2
    canvas[oy:oy + target_h, ox:ox + target_w] = resized

    M = cv2.getRotationMatrix2D((diag / 2.0, diag / 2.0), angle, 1.0)
    rotated = cv2.warpAffine(
        canvas, M, (diag, diag),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0)
    )

    x_start = int(cx - diag // 2)
    y_start = int(cy - diag // 2)
    x_end = x_start + diag
    y_end = y_start + diag

    fx1, fy1 = max(0, x_start), max(0, y_start)
    fx2, fy2 = min(w, x_end), min(h, y_end)
    if fx1 >= fx2 or fy1 >= fy2:
        return frame

    gx1, gy1 = fx1 - x_start, fy1 - y_start
    gx2, gy2 = gx1 + (fx2 - fx1), gy1 + (fy2 - fy1)

    overlay = rotated[gy1:gy2, gx1:gx2]
    alpha = overlay[:, :, 3:4].astype(np.float32) * (1.0 / 255.0)
    frame[fy1:fy2, fx1:fx2] = fast_blend(overlay[:, :, :3], frame[fy1:fy2, fx1:fx2], alpha)

    return frame


smooth_skin_bgr = None

def draw_long_nose(frame, landmarks, length_scale=1.0, wobble=1.0, gravity_scale=1.0):
    global smooth_skin_bgr
    h, w, _ = frame.shape

    lm_mid = landmarks[195]
    lm_lower = landmarks[5]
    lm_tip = landmarks[4]
    lm_base = landmarks[2]
    lm_wing_l = landmarks[98]
    lm_wing_r = landmarks[327]
    left_cheek = landmarks[234]
    right_cheek = landmarks[454]

    ax, ay = lm_lower.x * w, lm_lower.y * h
    mx, my = lm_mid.x * w, lm_mid.y * h
    tx, ty = lm_tip.x * w, lm_tip.y * h

    face_3d_width = np.linalg.norm([
        (right_cheek.x - left_cheek.x) * w,
        (right_cheek.y - left_cheek.y) * h,
        (right_cheek.z - left_cheek.z) * w
    ])
    nose_3d_width = np.linalg.norm([
        (lm_wing_r.x - lm_wing_l.x) * w,
        (lm_wing_r.y - lm_wing_l.y) * h,
        (lm_wing_r.z - lm_wing_l.z) * w
    ])
    nose_3d_height = np.linalg.norm([
        (lm_tip.x - lm_base.x) * w,
        (lm_tip.y - lm_base.y) * h,
        (lm_tip.z - lm_base.z) * w
    ])

    real_nose_radius = max(nose_3d_width * 0.62, nose_3d_height * 0.68, face_3d_width * 0.145)
    base_radius = max(15.0, real_nose_radius * 1.15)
    tip_radius = max(8.0, base_radius * 0.52)

    normal = get_face_normal(landmarks)
    nx = float(normal[0])
    ny = float(normal[1])
    nz = float(normal[2])

    bridge_vec = np.array([
        lm_tip.x - lm_mid.x,
        lm_tip.y - lm_mid.y,
        (lm_tip.z - lm_mid.z) * 1.65
    ], dtype=np.float32)
    b_len = np.linalg.norm(bridge_vec)
    if b_len > 1e-6:
        bridge_vec /= b_len

    bx_v = float(bridge_vec[0])
    by_v = float(bridge_vec[1])
    bz_v = float(bridge_vec[2])

    dir_x = nx * 0.45 + bx_v * 0.55
    dir_y = ny * 0.45 + by_v * 0.55
    dir_z = nz * 0.45 + bz_v * 0.55
    d_len = max(1e-6, float(np.sqrt(dir_x ** 2 + dir_y ** 2 + dir_z ** 2)))
    dir_x /= d_len
    dir_y /= d_len
    dir_z /= d_len

    sample_lms = (lm_mid, lm_lower, lm_tip, lm_wing_l, lm_wing_r)
    patches = []
    for slm in sample_lms:
        sx = int(np.clip(slm.x * w, 4, w - 5))
        sy = int(np.clip(slm.y * h, 4, h - 5))
        patches.append(frame[sy - 3:sy + 4, sx - 3:sx + 4].reshape(-1, 3))

    all_pixels = np.vstack(patches).astype(np.float32)
    p25 = np.percentile(all_pixels, 25, axis=0)
    p75 = np.percentile(all_pixels, 75, axis=0)
    mid_mask = np.all((all_pixels >= p25) & (all_pixels <= p75), axis=1)
    if np.any(mid_mask):
        current_skin = np.median(all_pixels[mid_mask], axis=0)
    else:
        current_skin = np.median(all_pixels, axis=0)

    if smooth_skin_bgr is None:
        smooth_skin_bgr = current_skin
    else:
        smooth_skin_bgr = smooth_skin_bgr * 0.85 + current_skin * 0.15

    skin_bgr = smooth_skin_bgr

    reach = face_3d_width * 0.90 * length_scale
    target_x = ax + dir_x * reach
    target_y = ay + dir_y * reach + reach * 0.05

    tip_x, tip_y = nose_physics.step(target_x, target_y, wobble=wobble, gravity_scale=gravity_scale)

    ctrl_x = tx + (tx - mx) * 0.85 + (tip_x - tx) * 0.25
    ctrl_y = ty + (ty - my) * 0.85 + (tip_y - ty) * 0.25

    steps = 56
    t_vals = np.linspace(0.0, 1.0, steps)
    segments = []
    for t in t_vals:
        px = (1 - t) ** 2 * ax + 2 * (1 - t) * t * ctrl_x + t ** 2 * tip_x
        py = (1 - t) ** 2 * ay + 2 * (1 - t) * t * ctrl_y + t ** 2 * tip_y
        pz = -dir_z * t
        r = base_radius * ((1.0 - t) ** 0.85) + tip_radius * t
        segments.append((pz, t, px, py, r))

    segments.sort(key=lambda s: s[0])

    all_x = [px for _, _, px, _, _ in segments]
    all_y = [py for _, _, _, py, _ in segments]
    pad = int(base_radius * 2.5) + 20
    x1 = max(0, int(min(all_x)) - pad)
    y1 = max(0, int(min(all_y)) - pad)
    x2 = min(w, int(max(all_x)) + pad)
    y2 = min(h, int(max(all_y)) + pad)
    if x2 <= x1 or y2 <= y1:
        return frame

    roi_w, roi_h = x2 - x1, y2 - y1

    shadow_col = tuple(int(c) for c in np.clip(skin_bgr * 0.62, 0, 255))
    mid_col = tuple(int(c) for c in np.clip(skin_bgr * 0.85, 0, 255))
    base_col = tuple(int(c) for c in np.clip(skin_bgr, 0, 255))
    highlight_col = tuple(int(c) for c in np.clip(skin_bgr * 1.12 + 10, 0, 255))

    nose_layer = np.full((roi_h, roi_w, 3), base_col, dtype=np.uint8)
    alpha_u8 = np.zeros((roi_h, roi_w), dtype=np.uint8)

    axis_dx = tip_x - ax
    axis_dy = tip_y - ay
    axis_len = max(1e-5, np.hypot(axis_dx, axis_dy))
    perp_x, perp_y = -axis_dy / axis_len, axis_dx / axis_len
    if perp_y > 0:
        perp_x, perp_y = -perp_x, -perp_y

    for _, t, px, py, r in segments:
        lx, ly = px - x1, py - y1
        ix_pt, iy_pt = int(lx), int(ly)
        ir = max(4, int(r))

        cv2.circle(alpha_u8, (ix_pt, iy_pt), ir, 255, -1, lineType=cv2.LINE_AA)

        sh_x = int(lx - perp_x * (r * 0.24))
        sh_y = int(ly - perp_y * (r * 0.24))
        cv2.circle(nose_layer, (sh_x, sh_y), ir, shadow_col, -1, lineType=cv2.LINE_AA)

        ms_x = int(lx - perp_x * (r * 0.08))
        ms_y = int(ly - perp_y * (r * 0.08))
        cv2.circle(nose_layer, (ms_x, ms_y), max(3, int(ir * 0.90)), mid_col, -1, lineType=cv2.LINE_AA)

        cv2.circle(nose_layer, (ix_pt, iy_pt), max(3, int(ir * 0.80)), base_col, -1, lineType=cv2.LINE_AA)

        hl_x = int(lx + perp_x * (r * 0.28))
        hl_y = int(ly + perp_y * (r * 0.28))
        cv2.circle(nose_layer, (hl_x, hl_y), max(2, int(ir * 0.36)), highlight_col, -1, lineType=cv2.LINE_AA)

    nose_f = cv2.GaussianBlur(nose_layer.astype(np.float32), (7, 7), 0)
    noise = np.random.normal(0.0, 2.2, nose_f.shape).astype(np.float32)
    nose_f = np.clip(nose_f + noise, 0, 255)

    alpha_mask = cv2.GaussianBlur(alpha_u8.astype(np.float32) / 255.0, (3, 3), 0)

    frame[y1:y2, x1:x2] = fast_blend(nose_f.astype(np.uint8), frame[y1:y2, x1:x2], alpha_mask[:, :, np.newaxis])

    return frame

def _is_straight(a, b, c, min_deg=135.0):
    v1 = a - b
    v2 = c - b
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 < 1e-5 or n2 < 1e-5:
        return False
    cos_ang = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
    return np.degrees(np.arccos(cos_ang)) >= min_deg


def get_extended_fingertips(hand_landmarks_list, w, h):
    tips = []
    fingers = [(5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)]

    for lms in hand_landmarks_list:
        pts = [np.array([lm.x * w, lm.y * h], dtype=np.float32) for lm in lms]

        if _is_straight(pts[2], pts[3], pts[4], min_deg=140.0):
            tips.append(pts[4])

        for mcp, pip, tip in fingers:
            if _is_straight(pts[mcp], pts[pip], pts[tip], min_deg=135.0):
                tips.append(pts[tip])

    return tips


last_poly_pts = None
poly_miss_frames = 0


def draw_finger_polygon(frame, hand_landmarks_list, mode):
    global last_poly_pts, poly_miss_frames
    if mode == 'none':
        last_poly_pts = None
        return frame

    h, w, _ = frame.shape
    pts = get_extended_fingertips(hand_landmarks_list, w, h) if hand_landmarks_list else []

    if len(pts) >= 3:
        last_poly_pts = pts
        poly_miss_frames = 0
    elif last_poly_pts is not None and poly_miss_frames < 4:
        pts = last_poly_pts
        poly_miss_frames += 1
    else:
        last_poly_pts = None
        return frame

    pts_arr = np.array(pts, dtype=np.float32)
    center = pts_arr.mean(axis=0)
    angles = np.arctan2(pts_arr[:, 1] - center[1], pts_arr[:, 0] - center[0])
    poly = pts_arr[np.argsort(angles)].astype(np.int32)

    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [poly], 255)
    mask_bool = mask > 0

    if mode == 'blur':
        fx_frame = cv2.GaussianBlur(frame, (65, 65), 0)
    elif mode == 'pixel':
        small = cv2.resize(frame, (48, 27), interpolation=cv2.INTER_NEAREST)
        fx_frame = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    elif mode == 'invert':
        fx_frame = cv2.bitwise_not(frame)
    elif mode == 'thermal':
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        fx_frame = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)
    elif mode == 'black':
        fx_frame = np.zeros_like(frame)
    else:
        return frame

    frame[mask_bool] = fx_frame[mask_bool]

    cv2.polylines(frame, [poly], isClosed=True, color=(0, 255, 180), thickness=3, lineType=cv2.LINE_AA)
    for p in poly:
        cv2.circle(frame, tuple(p), 6, (255, 255, 255), -1, lineType=cv2.LINE_AA)

    return frame


def _load_impact_font(size):
    for font_name in ["impact.ttf", "Impact.ttf", "C:\\Windows\\Fonts\\impact.ttf", "/usr/share/fonts/TTF/impact.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"]:
        try:
            return ImageFont.truetype(font_name, size)
        except Exception:
            continue
    return ImageFont.load_default()


_meme_cache_key = None
_meme_overlay_bgra = None


def draw_meme_text(frame, top_text, bottom_text):
    global _meme_cache_key, _meme_overlay_bgra
    top = (top_text or "").strip().upper()
    bot = (bottom_text or "").strip().upper()
    if not top and not bot:
        return frame

    key = (top, bot)
    if key != _meme_cache_key or _meme_overlay_bgra is None:
        _meme_cache_key = key
        pil_img = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
        draw = ImageDraw.Draw(pil_img)
        font = _load_impact_font(68)
        stroke_w = 5

        def draw_centered(text, y_pos):
            if not text:
                return
            bbox = draw.textbbox((0, 0), text, font=font, stroke_width=stroke_w)
            tw = bbox[2] - bbox[0]
            x_pos = max(10, (WIDTH - tw) // 2)
            draw.text(
                (x_pos, y_pos), text, font=font,
                fill=(255, 255, 255, 255),
                stroke_width=stroke_w, stroke_fill=(0, 0, 0, 255)
            )

        if top:
            draw_centered(top, 24)
        if bot:
            bbox = draw.textbbox((0, 0), bot, font=font, stroke_width=stroke_w)
            th = bbox[3] - bbox[1]
            draw_centered(bot, HEIGHT - th - 45)

        rgba = np.array(pil_img)
        _meme_overlay_bgra = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)

    alpha = _meme_overlay_bgra[:, :, 3:4].astype(np.float32) * (1.0 / 255.0)
    if np.any(alpha > 0):
        frame = fast_blend(_meme_overlay_bgra[:, :, :3], frame, alpha)

    return frame


_ticker_cache_text = None
_ticker_strip_bgr = None
_ticker_scroll_x = 0.0


def draw_news_ticker(frame, text, speed=4.0):
    global _ticker_cache_text, _ticker_strip_bgr, _ticker_scroll_x
    clean_text = (text or "BREAKING NEWS").strip().upper()
    if not clean_text:
        return frame

    bar_h = 54
    badge_w = 240
    y_top = HEIGHT - bar_h

    if clean_text != _ticker_cache_text or _ticker_strip_bgr is None:
        _ticker_cache_text = clean_text
        font = _load_impact_font(32)
        dummy = ImageDraw.Draw(Image.new("RGB", (10, 10)))
        padded_text = clean_text + "   ///   "
        bbox = dummy.textbbox((0, 0), padded_text, font=font)
        text_w = max(WIDTH, bbox[2] - bbox[0])

        strip_img = Image.new("RGB", (text_w * 2, bar_h), (180, 0, 0))
        draw = ImageDraw.Draw(strip_img)
        draw.text((0, 8), padded_text, font=font, fill=(255, 255, 255))
        draw.text((text_w, 8), padded_text, font=font, fill=(255, 255, 255))
        _ticker_strip_bgr = cv2.cvtColor(np.array(strip_img), cv2.COLOR_RGB2BGR)
        _ticker_scroll_x = 0.0

    half_w = _ticker_strip_bgr.shape[1] // 2
    _ticker_scroll_x = (_ticker_scroll_x + float(speed)) % half_w
    offset = int(_ticker_scroll_x)

    avail_w = WIDTH - badge_w
    frame[y_top:HEIGHT, badge_w:WIDTH] = _ticker_strip_bgr[:, offset:offset + avail_w]
    cv2.rectangle(frame, (0, y_top), (badge_w, HEIGHT), (255, 255, 255), -1)
    cv2.line(frame, (0, y_top), (WIDTH, y_top), (255, 255, 255), 2)
    cv2.putText(frame, "BREAKING NEWS", (14, y_top + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (0, 0, 0), 2, cv2.LINE_AA)
    return frame

_skin_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_sat_lut_key = None
_sat_lut = None

def recolor_skin(frame, person_mask_3ch, target_hue=60, sat_mult=1.4):
    global _sat_lut_key, _sat_lut
    h, w = frame.shape[:2]
    sw, sh = w >> 1, h >> 1

    small = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_NEAREST)
    ycrcb = cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb)
    hsv_small = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)

    mask_ycrcb = cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127))
    h_ch, s_ch, v_ch = cv2.split(hsv_small)
    mask_hsv = ((h_ch <= 25) | (h_ch >= 165)) & (s_ch >= 25) & (s_ch <= 230) & (v_ch >= 40)

    skin_mask = cv2.bitwise_and(mask_ycrcb, mask_hsv.astype(np.uint8) * 255)

    if person_mask_3ch is not None:
        p_small = cv2.resize(person_mask_3ch[:, :, 0], (sw, sh), interpolation=cv2.INTER_NEAREST)
        skin_mask = cv2.bitwise_and(skin_mask, (p_small > 0.45).astype(np.uint8) * 255)

    skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, _skin_kernel)

    bx, by, bw, bh = cv2.boundingRect(skin_mask)
    if bw == 0 or bh == 0:
        return frame

    pad = 8
    sx0 = max(0, bx - pad)
    sy0 = max(0, by - pad)
    sx1 = min(sw, bx + bw + pad)
    sy1 = min(sh, by + bh + pad)

    sub_alpha_small = cv2.GaussianBlur(skin_mask[sy0:sy1, sx0:sx1].astype(np.float32) * (1.0 / 255.0), (5, 5), 0)
    if not np.any(sub_alpha_small > 0.02):
        return frame

    x0, y0, x1, y1 = sx0 << 1, sy0 << 1, sx1 << 1, sy1 << 1
    alpha = cv2.resize(sub_alpha_small, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)

    roi = frame[y0:y1, x0:x1]
    hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hsv_roi[:, :, 0] = int(target_hue) % 180

    sat_val = float(sat_mult)
    if sat_val != _sat_lut_key:
        _sat_lut_key = sat_val
        _sat_lut = np.clip(np.arange(256, dtype=np.float32) * sat_val + 25.0, 0, 255).astype(np.uint8)
    hsv_roi[:, :, 1] = cv2.LUT(hsv_roi[:, :, 1], _sat_lut)

    recolored_roi = cv2.cvtColor(hsv_roi, cv2.COLOR_HSV2BGR)
    frame[y0:y1, x0:x1] = fast_blend(recolored_roi, roi, alpha[:, :, np.newaxis])
    return frame


def video_worker(shared_buf, screen_shared_buf):
    segmenter = None
    landmarker = None
    hand_landmarker = None

    if os.path.exists(SEG_MODEL_PATH):
        try:
            seg_opts = vision.ImageSegmenterOptions(
                base_options=mp_python.BaseOptions(model_asset_path=SEG_MODEL_PATH),
                output_category_mask=False,
                output_confidence_masks=True
            )
            segmenter = vision.ImageSegmenter.create_from_options(seg_opts)
        except Exception as e:
            print(f"[WARNING] Segmenter init failed: {e}")

    if os.path.exists(FACE_MODEL_PATH):
        try:
            face_opts = vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=FACE_MODEL_PATH),
                num_faces=1,
                min_face_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
            landmarker = vision.FaceLandmarker.create_from_options(face_opts)
        except Exception as e:
            print(f"[WARNING] FaceLandmarker init failed: {e}")

    if os.path.exists(HAND_MODEL_PATH):
        try:
            hand_opts = vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=HAND_MODEL_PATH),
                num_hands=2,
                min_hand_detection_confidence=0.25,
                min_hand_presence_confidence=0.25,
                min_tracking_confidence=0.25
            )
            hand_landmarker = vision.HandLandmarker.create_from_options(hand_opts)
        except Exception as e:
            print(f"[WARNING] HandLandmarker init failed: {e}")

    frame_counter = 0
    cached_mask = None
    clones_canvas = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    clones_alpha = np.zeros((HEIGHT, WIDTH, 1), dtype=np.float32)

    with pyvirtualcam.Camera(
        width=WIDTH,
        height=HEIGHT,
        fps=FPS,
        backend='unitycapture',
        fmt=pyvirtualcam.PixelFormat.RGB,
    ) as cam:
        print(f"[VIDEO] Virtual camera started: {cam.device}")

        try:
            while True:
                if state.video_mode == 'stub':
                    frame = state.stub_image.copy()
                elif state.video_mode == 'frozen' and state.frozen_frame is not None:
                    frame = state.frozen_frame.copy()
                else:
                    raw_frame = shared_buf.copy()
                    small_rgb = cv2.cvtColor(cv2.resize(raw_frame, (640, 360)), cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=small_rgb)
                    frame_counter += 1

                    need_seg = (state.bg_mode != 'none' or state.stamp_clone_req or np.any(clones_alpha > 0) or state.skin_recolor)
                    if need_seg and segmenter is not None:
                        if frame_counter % 2 == 1 or cached_mask is None:
                            seg_res = segmenter.segment(mp_image)
                            conf_mask = seg_res.confidence_masks[0].numpy_view()
                            mask = cv2.GaussianBlur(cv2.resize(conf_mask, (WIDTH, HEIGHT)), (15, 15), 0)
                            cached_mask = mask[:, :, np.newaxis]

                        if state.skin_recolor:
                            raw_frame = recolor_skin(raw_frame, cached_mask, state.skin_hue, state.skin_sat)

                        if state.clear_clones_req:
                            clones_canvas[:] = 0
                            clones_alpha[:] = 0.0
                            state.clear_clones_req = False

                        if state.stamp_clone_req and cached_mask is not None:
                            m1 = cached_mask[:, :, 0:1]
                            clones_canvas = (raw_frame * m1 + clones_canvas * (1.0 - m1)).astype(np.uint8)
                            clones_alpha = np.maximum(clones_alpha, m1)
                            state.stamp_clone_req = False

                        if state.bg_mode == 'blur':
                            tiny = cv2.resize(raw_frame, (320, 180), interpolation=cv2.INTER_AREA)
                            tiny_blur = cv2.GaussianBlur(tiny, (15, 15), 0)
                            bg = cv2.resize(tiny_blur, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
                        elif state.bg_mode == 'screen':
                            if not screen_active_flag.is_set():
                                screen_active_flag.set()
                            scr = screen_shared_buf.copy()
                            bg = scr if np.any(scr) else state.bg_image
                        elif state.bg_mode == 'image':
                            bg = state.bg_image
                        else:
                            bg = raw_frame.copy()

                        if np.any(clones_alpha > 0):
                            bg = fast_blend(clones_canvas, bg, clones_alpha)

                        if state.bg_mode != 'none' or np.any(clones_alpha > 0):
                            frame = fast_blend(raw_frame, bg, cached_mask)
                        else:
                            frame = raw_frame
                    else:
                        if state.clear_clones_req:
                            clones_canvas[:] = 0
                            clones_alpha[:] = 0.0
                            state.clear_clones_req = False
                        frame = raw_frame

                    if (state.lasers or state.censor or state.mlg_glasses or state.long_nose) and landmarker is not None:
                        face_res = landmarker.detect(mp_image)
                        if face_res.face_landmarks:
                            lms = face_res.face_landmarks[0]
                            if state.long_nose:
                                frame = draw_long_nose(
                                    frame,
                                    lms,
                                    state.nose_length,
                                    state.nose_wobble,
                                    state.nose_gravity
                                )
                            if state.mlg_glasses:
                                frame = draw_mlg_glasses(frame, lms, state.glasses_image)
                            if state.lasers:
                                frame = draw_lasers(frame, lms)
                            if state.censor:
                                frame = draw_censor_bar(frame, lms)
                        else:
                            nose_physics.reset()
                    else:
                        nose_physics.reset()

                    if state.finger_poly_mode != 'none' and hand_landmarker is not None:
                        hand_res = hand_landmarker.detect(mp_image)
                        frame = draw_finger_polygon(frame, hand_res.hand_landmarks, state.finger_poly_mode)

                    if state.explosion_idx >= 0 and state.explosion_frames:
                        frame = cv2.add(frame, state.explosion_frames[state.explosion_idx])
                        state.explosion_idx += 1
                        if state.explosion_idx >= len(state.explosion_frames):
                            state.explosion_idx = -1

                    thresh = state.scream_threshold
                    if state.scream_zoom and state.mic_rms > thresh:
                        zoom = min(1.45, 1.0 + (state.mic_rms - thresh) * 4.0)
                        nh, nw = int(HEIGHT / zoom), int(WIDTH / zoom)
                        y1, x1 = (HEIGHT - nh) // 2, (WIDTH - nw) // 2
                        frame = cv2.resize(frame[y1:y1 + nh, x1:x1 + nw], (WIDTH, HEIGHT))

                    if state.potato_mode:
                        frame = cv2.resize(
                            cv2.resize(frame, (80, 45), interpolation=cv2.INTER_NEAREST),
                            (WIDTH, HEIGHT),
                            interpolation=cv2.INTER_NEAREST
                        )

                    if state.shake_frames > 0:
                        M = np.float32([[1, 0, random.randint(-22, 22)], [0, 1, random.randint(-22, 22)]])
                        frame = cv2.warpAffine(frame, M, (WIDTH, HEIGHT))
                        state.shake_frames -= 1

                    if state.flash_alpha > 0.01:
                        frame = cv2.addWeighted(frame, 1.0 - state.flash_alpha, np.full_like(frame, 255), state.flash_alpha, 0)
                        state.flash_alpha *= 0.72

                    if state.rgb_r != 1.0 or state.rgb_g != 1.0 or state.rgb_b != 1.0:
                        scales = np.array([state.rgb_b, state.rgb_g, state.rgb_r], dtype=np.float32)
                        frame = np.clip(frame.astype(np.float32) * scales, 0, 255).astype(np.uint8)

                    if state.video_mode == 'camera':
                        state.frozen_frame = frame.copy()

                    if state.screen_share and state.screen_alpha > 0.01:
                        screen_frame = screen_shared_buf.copy()
                        if np.any(screen_frame):
                            alpha = float(np.clip(state.screen_alpha, 0.0, 1.0))
                            frame = cv2.addWeighted(frame, 1.0 - alpha, screen_frame, alpha, 0)

                if state.meme_top or state.meme_bottom:
                    frame = draw_meme_text(frame, state.meme_top, state.meme_bottom)

                if state.ticker_enabled:
                    frame = draw_news_ticker(frame, state.ticker_text, state.ticker_speed)

                preview = cv2.resize(frame, (480, 270))
                cv2.imshow("LASERIIZGLAZ // PREVIEW (Q to quit)", preview)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

                out_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                cam.send(out_rgb)
                cam.sleep_until_next_frame()
        finally:
            cv2.destroyAllWindows()
app = FastAPI()


@app.get("/", response_class=HTMLResponse)
def index():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()


@app.get("/api/state")
def get_state():
    return {
        "video_mode": state.video_mode,
        "bg_mode": state.bg_mode,
        "lasers": state.lasers,
        "censor": state.censor,
        "mlg_glasses": state.mlg_glasses,
        "long_nose": state.long_nose,
        "nose_length": state.nose_length,
        "nose_wobble": state.nose_wobble,
        "nose_gravity": state.nose_gravity,
        "potato_mode": state.potato_mode,
        "scream_zoom": state.scream_zoom,
        "scream_threshold": state.scream_threshold,
        "rgb_r": state.rgb_r,
        "rgb_g": state.rgb_g,
        "rgb_b": state.rgb_b,
        "pitch_semitones": state.pitch_semitones,
        "distortion_db": state.distortion_db,
        "radio_effect": state.radio_effect,
        "auto_ducking": state.auto_ducking,
        "monitor_soundpad": state.monitor_soundpad,
        "monitor_voice": state.monitor_voice,
        "sounds": list(state.sound_bank.keys()),
        "finger_poly_mode": state.finger_poly_mode,
        "screen_share": state.screen_share,
        "screen_alpha": state.screen_alpha,
        "meme_top": state.meme_top,
        "meme_bottom": state.meme_bottom,
        "ticker_enabled": state.ticker_enabled,
        "ticker_text": state.ticker_text,
        "ticker_speed": state.ticker_speed,
        "skin_recolor": state.skin_recolor,
        "skin_hue": state.skin_hue,
        "skin_sat": state.skin_sat
    }


@app.get("/api/rms")
def get_rms():
    return {"rms": state.mic_rms}


@app.post("/api/update")
async def update_state(payload: dict):
    for k, v in payload.items():
        if hasattr(state, k):
            setattr(state, k, v)
    if state.screen_share or state.bg_mode == "screen":
        screen_active_flag.set()
    else:
        screen_active_flag.clear()
    return {"ok": True}


@app.post("/api/action/{name}")
def run_action(name: str):
    if name == "explosion":
        state.explosion_idx = 0
    elif name == "shake":
        state.shake_frames = 15
        state.flash_alpha = 0.7
    elif name == "stop_sounds":
        with state.lock:
            state.active_sounds.clear()
    elif name == "stamp_clone":
        state.stamp_clone_req = True
    elif name == "clear_clones":
        state.clear_clones_req = True
    return {"ok": True}


@app.post("/api/play/{sound_name}")
def play_sound(sound_name: str):
    if sound_name in state.sound_bank:
        with state.lock:
            state.active_sounds.append([state.sound_bank[sound_name], 0, 0])
    return {"ok": True}


@app.post("/api/upload")
async def upload_file(kind: str = Form(...), file: UploadFile = File(...)):
    raw = await file.read()
    if kind in ("bg", "stub"):
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if img is not None:
            cropped = resize_center_crop(img, WIDTH, HEIGHT)
            cv2.imwrite("assets/bg.jpg" if kind == "bg" else "assets/stub.jpg", cropped)
            if kind == "bg":
                state.bg_image = cropped
                state.bg_mode = "image"
            else:
                state.stub_image = cropped
        return {"ok": True, "msg": "IMAGE SAVED"}
    elif kind == "glasses":
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
        if img is not None:
            if img.shape[2] == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
            cv2.imwrite("assets/glasses.png", img)
            state.glasses_image = img
            state.mlg_glasses = True
            return {"ok": True, "msg": "MLG GLASSES SAVED"}
        return {"ok": False, "msg": "INVALID IMAGE"}
    elif kind == "sound":
        tmp_path = os.path.join("assets", file.filename)
        with open(tmp_path, "wb") as f:
            f.write(raw)
        data, sr = sf.read(tmp_path, dtype='float32', always_2d=True)
        mono = data.mean(axis=1)
        if sr != SAMPLE_RATE:
            mono = np.interp(
                np.linspace(0, 1, int(len(mono) * SAMPLE_RATE / sr)),
                np.linspace(0, 1, len(mono)),
                mono
            ).astype(np.float32)
        name = os.path.splitext(file.filename)[0].upper()[:18]
        state.sound_bank[name] = mono
        return {"ok": True, "msg": f"SOUND [{name}] ADDED"}
    elif kind == "explosion":
        exp_path = os.path.join("assets", "explosion.mp4")
        with open(exp_path, "wb") as f:
            f.write(raw)
        cap = cv2.VideoCapture(exp_path)
        frames = []
        while True:
            ret, f = cap.read()
            if not ret:
                break
            frames.append(resize_center_crop(f, WIDTH, HEIGHT))
        cap.release()
        if frames:
            state.explosion_frames = frames
        return {"ok": True, "msg": f"FOOTAGE ({len(frames)}F)"}
    return {"ok": False, "msg": "ERROR"}


def get_local_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
    except Exception:
        ip = "127.0.0.1"
    finally:
        s.close()
    return ip


def run_server():
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="warning")


if __name__ == "__main__":
    ensure_models()
    load_assets()

    shm = shared_memory.SharedMemory(create=True, size=FRAME_BYTES)
    shared_buf = np.ndarray((HEIGHT, WIDTH, 3), dtype=np.uint8, buffer=shm.buf)
    shared_buf[:] = 0

    screen_shm = shared_memory.SharedMemory(create=True, size=FRAME_BYTES)
    screen_shared_buf = np.ndarray((HEIGHT, WIDTH, 3), dtype=np.uint8, buffer=screen_shm.buf)
    screen_shared_buf[:] = 0

    stop_flag = mp_proc.Event()

    cap_proc = mp_proc.Process(target=camera_capture_process, args=(shm.name, stop_flag), daemon=True)
    cap_proc.start()

    scr_proc = mp_proc.Process(
        target=screen_capture_process,
        args=(screen_shm.name, stop_flag, screen_active_flag),
        daemon=True
    )
    scr_proc.start()

    threading.Thread(target=audio_worker, daemon=True).start()
    threading.Thread(target=run_server, daemon=True).start()
    print(f"PC: http://127.0.0.1:8000 | PHONE: http://{get_local_ip()}:8000")

    try:
        video_worker(shared_buf, screen_shared_buf)
    except KeyboardInterrupt:
        pass
    finally:
        stop_flag.set()
        cap_proc.join(timeout=2.0)
        scr_proc.join(timeout=2.0)
        shm.close()
        shm.unlink()
        screen_shm.close()
        screen_shm.unlink()
        print("\n[INFO] Stopped.")
