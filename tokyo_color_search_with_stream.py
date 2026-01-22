#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from flask import Flask, Response
import hakoniwa_pdu.apps.drone.hakosim as hakosim
import time
import sys
import math
import pprint
import threading

import cv2
import numpy as np

####################################################
# ここから 迷子探索側の定数・ユーティリティ
####################################################

SEARCH_ALT = 5.0
GLOBAL_ALT = 10.0
HOVER_ALT = 1.5

OFFSET_X = 0.0
OFFSET_Y = -2.58

CENTER_OFFSET_X = 0.0
CENTER_OFFSET_Y = 0.0

BAGGAGE2_POS = {
    "x": 32.0752 + OFFSET_X,
    "y": 1.2885  + OFFSET_Y,
    "z": HOVER_ALT,
}

def debug_pos(client):
    pose = client.simGetVehiclePose()
    print(f"POS  : {pose.position.x_val} {pose.position.y_val} {pose.position.z_val}")
    roll, pitch, yaw = hakosim.hakosim_types.Quaternionr.quaternion_to_euler(pose.orientation)
    print(f"ANGLE: {math.degrees(roll)} {math.degrees(pitch)} {math.degrees(yaw)}")

def frange(start, stop, step):
    x = start
    if step > 0:
        while x <= stop + 1e-6:
            yield x
            x += step
    else:
        while x >= stop - 1e-6:
            yield x
            x += step

####################################################
# ここから 画像共有（simGetImage 集約）まわり
####################################################

# ✅ simGetImage はこのスレッドだけが呼ぶ
latest_png = None
latest_frame_id = 0
frame_lock = threading.Lock()
new_frame_event = threading.Event()

# 取得周期（小さすぎると負荷↑、大きすぎると滑らかさ↓）
CAPTURE_DT = 0.12  # 0.05〜0.12 あたりで調整OK

def update_latest_frame(png_bytes: bytes):
    global latest_png, latest_frame_id
    with frame_lock:
        latest_png = png_bytes
        latest_frame_id += 1
        new_frame_event.set()

def get_latest_frame(wait_new: bool = False, last_id: int = 0, timeout: float = 1.0):
    """
    最新フレームを返す。
    - wait_new=True の場合、last_id より新しいフレームが来るまで待つ（timeout付き）
    戻り値: (png_bytes or None, frame_id)
    """
    if wait_new:
        # 新しいフレームが来るのを待つ
        # ※ event は「新フレームが来たら set」され続けるので、待ち→クリア→再確認の形にする
        end = time.time() + timeout
        while time.time() < end:
            with frame_lock:
                cur_id = latest_frame_id
                cur_png = latest_png
            if cur_png is not None and cur_id > last_id:
                return cur_png, cur_id

            # 待つ（短く）
            new_frame_event.wait(timeout=0.05)
            new_frame_event.clear()

        # timeout
        with frame_lock:
            return latest_png, latest_frame_id

    # waitなし：今ある最新を返す
    with frame_lock:
        return latest_png, latest_frame_id

####################################################
# ここから 色検出まわり（OpenCV）※青キューブ用
####################################################

LOWER_BLUE = np.array([100, 150, 80])
UPPER_BLUE = np.array([130, 255, 255])

MIN_BLOB_AREA = 500
MAX_BLOB_AREA = 60000

CENTER_TOLERANCE_RATIO = 0.40

def png_bytes_to_bgr(png_bytes):
    if not png_bytes:
        return None
    arr = np.frombuffer(png_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img

def detect_colored_blob(png_bytes):
    img = png_bytes_to_bgr(png_bytes)
    if img is None:
        print("\t[DBG-DETECT] img is None")
        return None

    h_img, w_img = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, LOWER_BLUE, UPPER_BLUE)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        # print("\t[DBG-DETECT] no contour")
        return None

    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)

    if area < MIN_BLOB_AREA or area > MAX_BLOB_AREA:
        # print(f"\t[DBG-DETECT] reject by area: {area}")
        return None

    x, y, w, h = cv2.boundingRect(largest)
    cx = x + w // 2
    cy = y + h // 2

    center_x = w_img / 2.0
    center_y = h_img / 2.0
    dx = abs(cx - center_x)
    dy = abs(cy - center_y)

    tol_x = w_img * CENTER_TOLERANCE_RATIO
    tol_y = h_img * CENTER_TOLERANCE_RATIO

    if dx > tol_x or dy > tol_y:
        return None

    return {
        "cx": cx,
        "cy": cy,
        "area": area,
        "bbox": (x, y, w, h),
        "img_size": (w_img, h_img),
    }

####################################################
# 探索（カメラ下向きで「止まらずに」前進、ステップ幅拡大）
####################################################

def search_baggage_by_color(client, client_lock):
    y_line = BAGGAGE2_POS["y"]

    x_center = BAGGAGE2_POS["x"]
    span = 40.0
    x_min = x_center - span / 2.0
    x_max = x_center + span / 2.0

    step = 3.0
    SCAN_WAIT = 0.18

    print("[INFO] ===== COLOR SEARCH (GLOBAL) START =====")
    print(f"[INFO] LINE: from x={x_min} to x={x_max} at y={y_line}, z={GLOBAL_ALT}")

    # ✅ lock は移動だけ
    with client_lock:
        client.moveToPosition(x_min, y_line, GLOBAL_ALT, 3.0)
    time.sleep(2.0)

    # カメラを真下に（ここは simGetImage じゃないのでOK）
    for _ in range(5):
        client.simSetCameraOrientation("0", -90)
        time.sleep(0.05)

    frame_index = 0
    last_id = 0

    for x in frange(x_min, x_max, step):
        print(f"[INFO] moveToPosition (color search): x={x:.2f}, y={y_line:.2f}, z={GLOBAL_ALT:.2f}")

        with client_lock:
            client.moveToPosition(x, y_line, GLOBAL_ALT, 3.0)
        time.sleep(SCAN_WAIT)

        # ✅ simGetImage は呼ばない。最新フレームを待つ（新しい1枚）
        png_img, last_id = get_latest_frame(wait_new=True, last_id=last_id, timeout=1.2)

        if not png_img:
            print("[WARN] latest frame is empty")
            continue

        # デバッグ用 PNG 保存（任意）
        frame_name = f"debug_frame_{frame_index:03d}.png"
        try:
            with open(frame_name, "wb") as f:
                f.write(png_img)
            # print("[DEBUG] Saved", frame_name)
        except Exception as e:
            print("[WARN] Failed to save debug frame:", e)
        frame_index += 1

        blob = detect_colored_blob(png_img)
        if blob is None:
            continue

        print("\t[INFO] Colored blob detected (centered)!")
        print(f"\t      area={blob['area']}, center=({blob['cx']}, {blob['cy']}), img_size={blob['img_size']}")
        print("[INFO] >>> Color target FOUND! <<<")
        print(f"[INFO] FOUND near (x={x:.2f}, y={y_line:.2f}, z={GLOBAL_ALT:.2f})")
        return (x, y_line, GLOBAL_ALT)

    print("[INFO] ===== COLOR SEARCH (GLOBAL) END =====")
    print("[RESULT] Color target not found on this line.")
    return None

####################################################
# 発見後：高高度センタリング → 垂直降下 → 低高度センタリング
####################################################

def hover_over_position(client, client_lock, target_x, target_y,
                        hover_alt=HOVER_ALT, hover_time=None):

    HORIZ_SPEED = 2.5
    VERT_SPEED  = 1.0
    LOOP_DT     = 0.20

    MAX_XY_STEP = 0.45
    DEADZONE_PX_HIGH = 10
    DEADZONE_PX_LOW  = 4
    CENTER_ITERS_HIGH = 10
    CENTER_ITERS_PER_LEVEL = 6

    AREA_NEAR_STOP = 20000

    GAIN_HIGH = 0.015
    GAIN_LOW  = 0.010

    def set_down_camera():
        for _ in range(3):
            client.simSetCameraOrientation("0", -90)
            time.sleep(0.02)

    def center_once(cur_x, cur_y, cur_z, deadzone_px, last_id):
        # カメラ向きはOK（simGetImageはしない）
        set_down_camera()

        # ✅ 新しいフレームを待つ
        png_img, new_id = get_latest_frame(wait_new=True, last_id=last_id, timeout=1.2)

        blob = detect_colored_blob(png_img) if png_img else None
        if blob is None:
            return None, cur_x, cur_y, new_id

        w, h = blob["img_size"]
        ex = blob["cx"] - (w / 2.0)
        ey = blob["cy"] - (h / 2.0)

        if abs(ex) <= deadzone_px and abs(ey) <= deadzone_px:
            return blob, cur_x, cur_y, new_id

        t = min(max((cur_z - hover_alt) / (GLOBAL_ALT - hover_alt + 1e-6), 0.0), 1.0)
        gain = GAIN_LOW + (GAIN_HIGH - GAIN_LOW) * t

        move_x = np.clip(-ey * gain, -MAX_XY_STEP, MAX_XY_STEP)
        move_y = np.clip(-ex * gain, -MAX_XY_STEP, MAX_XY_STEP)

        new_x = cur_x + move_x
        new_y = cur_y + move_y

        with client_lock:
            client.moveToPosition(new_x, new_y, cur_z, HORIZ_SPEED)

        time.sleep(LOOP_DT)
        return blob, new_x, new_y, new_id

    print(f"[INFO] Hover sequence start: target=({target_x:.3f},{target_y:.3f})")

    with client_lock:
        client.moveToPosition(target_x, target_y, GLOBAL_ALT, HORIZ_SPEED)
    set_down_camera()
    time.sleep(1.0)

    last_id = 0

    for i in range(CENTER_ITERS_HIGH):
        blob, target_x, target_y, last_id = center_once(target_x, target_y, GLOBAL_ALT, DEADZONE_PX_HIGH, last_id)
        if blob is None:
            print(f"\t[HIGH] no blob (iter={i+1})")
            break
        print(f"\t[HIGH] iter={i+1} area={blob['area']:.0f} -> ({target_x:.2f},{target_y:.2f})")

    dz = (GLOBAL_ALT - hover_alt) / 3.0
    z1 = GLOBAL_ALT - dz
    z2 = GLOBAL_ALT - 2.0 * dz

    FINAL_MARGIN = 0.8
    pre_final_z = max(hover_alt + FINAL_MARGIN, hover_alt + 0.3)

    descend_levels = [z1, z2, pre_final_z, hover_alt]

    stop_z = None

    for level_idx, next_z in enumerate(descend_levels, start=1):
        print(f"[INFO] Descend({level_idx}/4) to z={next_z:.2f}")

        with client_lock:
            client.moveToPosition(target_x, target_y, next_z, VERT_SPEED)
        set_down_camera()

        time.sleep(0.7 if next_z <= pre_final_z + 1e-6 else 0.55)

        for k in range(CENTER_ITERS_PER_LEVEL):
            blob, target_x, target_y, last_id = center_once(target_x, target_y, next_z, DEADZONE_PX_LOW, last_id)
            if blob is None:
                print(f"\t[DESC] no blob at z={next_z:.2f} (k={k+1})")
                break

            print(f"\t[DESC] z={next_z:.2f} k={k+1} area={blob['area']:.0f} -> ({target_x:.2f},{target_y:.2f})")

            if blob["area"] >= AREA_NEAR_STOP:
                stop_z = next_z
                print(f"[INFO] Area {blob['area']:.0f} >= {AREA_NEAR_STOP}, stop descent at z={stop_z:.2f}")
                break

        if stop_z is not None:
            break

    target_x += CENTER_OFFSET_X
    target_y += CENTER_OFFSET_Y

    final_z = stop_z if stop_z is not None else hover_alt
    print(f"[INFO] Final hover at ({target_x:.3f},{target_y:.3f},{final_z:.3f})")

    if hover_time is None:
        while True:
            with client_lock:
                client.moveToPosition(target_x, target_y, final_z, 0.5)
            set_down_camera()
            time.sleep(0.5)
    else:
        end_time = time.time() + hover_time
        while time.time() < end_time:
            with client_lock:
                client.moveToPosition(target_x, target_y, final_z, 0.5)
            set_down_camera()
            time.sleep(0.5)

####################################################
# ここから ストリーミング＋スレッドまわり
####################################################

app = Flask(__name__)

client = None
client_lock = threading.Lock()

def image_capture_thread_main():
    """✅ simGetImage を唯一呼ぶスレッド：最新フレームを共有変数へ流し込む"""
    global client

    first_saved = False

    while True:
        if client is None:
            time.sleep(0.2)
            continue

        try:
            # simGetImage はこのスレッドだけ
            png_img = client.simGetImage("0", hakosim.ImageType.Scene)
            if png_img:
                update_latest_frame(png_img)

                if not first_saved:
                    try:
                        with open("capture_first_frame.png", "wb") as f:
                            f.write(png_img)
                        print("[INFO] first captured frame saved as capture_first_frame.png")
                    except Exception as e:
                        print("[WARN] Failed to save capture first frame:", e)
                    first_saved = True

        except Exception as e:
            print("[ERROR] capture simGetImage failed:", e)
            time.sleep(0.2)

        time.sleep(CAPTURE_DT)

def generate_stream():
    """配信側は共有された最新フレームだけを流す（simGetImageしない）"""
    last_id = 0
    frame_count = 0

    while True:
        png_img, last_id = get_latest_frame(wait_new=True, last_id=last_id, timeout=2.0)

        if png_img:
            if frame_count == 0:
                try:
                    with open("stream_first_frame.png", "wb") as f:
                        f.write(png_img)
                    print("[INFO] first streamed frame saved as stream_first_frame.png")
                except Exception as e:
                    print("[WARN] Failed to save stream first frame:", e)

            frame_count += 1

            yield (
                b"--frame\r\n"
                b"Content-Type: image/png\r\n\r\n" + png_img + b"\r\n"
            )
        else:
            # フレームが無いときは少し待つ
            time.sleep(0.1)

@app.route("/")
def index():
    return """
    <html>
      <head>
        <title>Hakoniwa Drone Camera</title>
      </head>
      <body>
        <h1>Hakoniwa Drone Camera</h1>
        <img src="/video" />
      </body>
    </html>
    """

@app.route("/video")
def video_feed():
    return Response(
        generate_stream(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )

def start_drone(config_path, drone_name):
    global client

    client = hakosim.MultirotorClient(config_path, drone_name)
    client.confirmConnection()
    client.enableApiControl(True)
    client.armDisarm(True)
    client.simSetCameraOrientation("0", 0)

    print(f"[INFO] Drone connected! name={drone_name}, config={config_path}")

####################################################
# 迷子探索メインスレッド
####################################################

def search_thread_main():
    global client

    try:
        lidarData = client.getLidarData()
        if len(lidarData.point_cloud) < 3:
            print("\t[WARN] No points received from Lidar data (initial check)")
        else:
            print(f"[DEBUG] Initial Lidar: time_stamp = {lidarData.time_stamp}, "
                  f"number_of_points = {len(lidarData.point_cloud)//3}")
            print("\t\tlidar position:", pprint.pformat(lidarData.pose.position))
            print("\t\tlidar orientation:", pprint.pformat(lidarData.pose.orientation))
    except Exception as e:
        print("[WARN] Lidar not found or error:", e)

    print("[INFO] Takeoff in search thread...")
    with client_lock:
        client.takeoff(SEARCH_ALT)
    time.sleep(2.0)

    with client_lock:
        client.moveToPosition(0, 0, GLOBAL_ALT, 3.0)
    time.sleep(3.0)

    found = False

    try:
        candidate_pos = search_baggage_by_color(client, client_lock)

        if candidate_pos is not None:
            cx, cy, cz = candidate_pos
            found = True
            hover_over_position(client, client_lock, cx, cy,
                                hover_alt=HOVER_ALT, hover_time=None)
        else:
            print("[RESULT] Color target not found in global search.")

    finally:
        if not found:
            print("[INFO] Landing (object not found)...")
            with client_lock:
                client.land()
            debug_pos(client)
            client.armDisarm(False)
            print("[INFO] Search thread finished (not found).")
        else:
            print("[INFO] Search thread finished (found).")

####################################################
# エントリポイント
####################################################

if __name__ == "__main__":
    if len(sys.argv) >= 2:
        cfg_path = sys.argv[1]
    else:
        cfg_path = "../config/pdudef/webavatar.json"

    drone_name = "Drone"

    # 1) Drone 接続
    start_drone(cfg_path, drone_name)

    # 2) ✅ 画像取得スレッド（simGetImageはここだけ）
    cap = threading.Thread(target=image_capture_thread_main, daemon=True)
    cap.start()
    print("[INFO] image_capture_thread_main started.")

    # 3) 迷子探索スレッド
    t = threading.Thread(target=search_thread_main, daemon=True)
    t.start()
    print("[INFO] search_thread_main started.")

    # 4) Flask 配信
    print("Streaming server started at http://localhost:5001/")
    app.run(host="0.0.0.0", port=5001, debug=False, threaded=True)
    