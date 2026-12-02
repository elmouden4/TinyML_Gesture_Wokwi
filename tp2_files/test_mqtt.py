import json
import time
import math
import csv
import threading
from pathlib import Path
from datetime import datetime
from collections import deque

import matplotlib.pyplot as plt
import matplotlib.animation as animation
from paho.mqtt import client as mqtt

BROKER = "127.0.0.1"
PORT = 1883
APOGEE = "25034860"
TOPIC = f"tinyml/tp2/{APOGEE}/acc"

# ---- Plot settings ----
WINDOW_SEC = 10          # show last N seconds
MAX_POINTS = 2000        # safety cap (in case of very high rate)

t0 = time.time()
ts = deque(maxlen=MAX_POINTS)
xs = deque(maxlen=MAX_POINTS)
ys = deque(maxlen=MAX_POINTS)
zs = deque(maxlen=MAX_POINTS)

latest_err = None
latest_raw = None
lock = threading.Lock()
Path("results").mkdir(exist_ok=True)
log_path = Path("results") / ("phone_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".csv")
log_file = log_path.open("x", newline="", encoding="utf-8")
writer = csv.writer(log_file)
writer.writerow(["t", "x", "y", "z"])
print("Raw sensor log:", log_path)

def on_connect(client, userdata, flags, reason_code, properties):
    if reason_code.is_failure:
        print("Connection failed:", reason_code)
        return
    client.subscribe(TOPIC)
    print("Subscription requested:", TOPIC)


def on_message(client, userdata, msg):
    global latest_err, latest_raw
    payload = msg.payload.decode("utf-8", errors="replace")
    latest_raw = payload
    try:
        j = json.loads(payload)
        columns = [j[key] for key in ("t", "x", "y", "z")]
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in columns):
            columns = [[v] for v in columns]
        if not all(isinstance(v, list) for v in columns) or len({len(v) for v in columns}) != 1:
            raise ValueError("Expected t/x/y/z scalars or equally sized arrays")
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                   for column in columns for v in column):
            raise ValueError("Invalid measurement")
        with lock:
            for t, x, y, z in zip(*columns):
                if ts and t <= ts[-1]:
                    continue  # duplicate/out-of-order; restart script after a new phone session
                ts.append(t); xs.append(x); ys.append(y); zs.append(z)
                writer.writerow([t, x, y, z])
            log_file.flush()
        latest_err = None
    except Exception as e:
        latest_err = str(e)

# ---- MQTT client (run in background thread) ----
client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
client.on_connect = on_connect
client.on_message = on_message
client.connect(BROKER, PORT, 60)
client.loop_start()

# ---- Matplotlib live plot ----
plt.ion()
fig, ax = plt.subplots()
ax.set_title(f"[{APOGEE}] MQTT Live Accelerometer: {TOPIC}")
ax.set_xlabel("Temps capteur (s)")
ax.set_ylabel("Acceleration (m/s²)")

(line_x,) = ax.plot([], [], label="x")
(line_y,) = ax.plot([], [], label="y")
(line_z,) = ax.plot([], [], label="z")
ax.legend(loc="upper right")

status = ax.text(
    0.01, 0.99, "", transform=ax.transAxes, va="top", ha="left"
)

def update(_frame):
    if len(ts) < 2:
        status.set_text("Waiting for MQTT messages...")
        return line_x, line_y, line_z, status

    t_now = ts[-1]
    t_min = max(0.0, t_now - WINDOW_SEC)

    # keep only points in the time window for plotting
    # (deques keep more history, we slice for display)
    with lock:
        t_list = list(ts)
        x_list = list(xs)
        y_list = list(ys)
        z_list = list(zs)

    # find first index within window
    i0 = 0
    for i in range(len(t_list)):
        if t_list[i] >= t_min:
            i0 = i
            break

    t_plot = t_list[i0:]
    x_plot = x_list[i0:]
    y_plot = y_list[i0:]
    z_plot = z_list[i0:]

    line_x.set_data(t_plot, x_plot)
    line_y.set_data(t_plot, y_plot)
    line_z.set_data(t_plot, z_plot)

    ax.set_xlim(t_min, t_min + WINDOW_SEC)

    # autoscale Y based on visible data
    y_all = x_plot + y_plot + z_plot
    if y_all:
        y_min = min(y_all)
        y_max = max(y_all)
        pad = 0.1 * (y_max - y_min) if y_max != y_min else 1.0
        ax.set_ylim(y_min - pad, y_max + pad)

    if latest_err:
        status.set_text(f"Last JSON error: {latest_err}\nRaw: {latest_raw}")
    else:
        status.set_text(f"Samples: {len(ts)} | Last t={t_now:.2f}s")

    return line_x, line_y, line_z, status

ani = animation.FuncAnimation(fig, update, interval=50, blit=False, cache_frame_data=False)

print("Live graph running. Close the plot window to stop.")
plt.show(block=True)

client.loop_stop()
client.disconnect()

log_file.close()
