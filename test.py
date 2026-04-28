"""
test_video_inference.py  --  YOLO + DQN Agent pada video dunia nyata
=====================================================================
FIX: agent.h5 hanya berisi weights (save_weights), bukan full model.
     Arsitektur DQNNetwork dibangun ulang dari network.py, lalu
     load_weights() dipanggil -- inilah cara yang benar.

CARA PAKAI:
    python test_video_inference.py --video video.mp4 --yolo best.pt --agent agent.h5
    python test_video_inference.py --video video.mp4 --yolo best.pt --agent agent.h5 --output hasil.mp4

DEPENDENSI:
    pip install ultralytics opencv-python tensorflow numpy
"""

import argparse, cv2, numpy as np, sys, os, time
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# ── Konfigurasi (sesuai carla_env.py) ─────────────────────────────────────────
NUM_ACTIONS = 7

ACTION_NAMES = {
    0: "Left (gentle)", 1: "Right (gentle)", 2: "Straight",
    3: "Faster Straight", 4: "Brake", 5: "LeftFast (dodge)", 6: "RightFast (dodge)",
}
ACTION_ICONS  = {0:"<", 1:">", 2:"^", 3:"^^", 4:"[]", 5:"<<", 6:">>"}
ACTION_COLORS = {
    0:(255,180,0), 1:(0,180,255), 2:(0,220,0),
    3:(0,255,150), 4:(0,0,255),   5:(255,0,200), 6:(0,120,255),
}

SEVERITY_MAP   = {0: 0.3, 1: 0.6, 2: 0.9}
SEVERITY_LABEL = {0: "LOW", 1: "MEDIUM", 2: "HIGH"}
SEVERITY_COLOR = {"LOW":(0,255,100), "MEDIUM":(0,165,255), "HIGH":(0,0,255)}

# Dummy vehicle state [speed, steer, accel, position, collision]
# speed=0.5 ~ 30 km/h; sisanya netral -- dipakai karena tidak ada sensor CARLA
DUMMY_VEHICLE_STATE = np.array([0.5, 0.0, 0.1, 0.0, 0.0], dtype=np.float32)


# ── Rebuild DQNNetwork ────────────────────────────────────────────────────────
def build_dqn_network(num_actions):
    """
    Bangun ulang DQNNetwork persis seperti network.py (Functional API).
    Nama layer HARUS identik agar load_weights() cocok dengan file .h5.
    """
    import tensorflow as tf
    from tensorflow.keras import layers, Model

    img_in   = tf.keras.Input(shape=(84,84,3), name='image_input')
    state_in = tf.keras.Input(shape=(10,),     name='state_input')

    # CNN branch
    x = tf.cast(img_in, tf.float32) / 255.0
    x = layers.Conv2D(32, 8, strides=4, activation='relu', name='conv1')(x)
    x = layers.Conv2D(64, 4, strides=2, activation='relu', name='conv2')(x)
    x = layers.Conv2D(64, 3, strides=1, activation='relu', name='conv3')(x)
    x = layers.Flatten(name='flatten_cnn')(x)

    # MLP branch
    s = tf.cast(state_in, tf.float32)
    s = layers.Dense(128, activation='relu', name='fc_state1')(s)
    s = layers.Dense(64,  activation='relu', name='fc_state2')(s)

    # Fusion
    f = layers.Concatenate(name='concat')([x, s])
    f = layers.Dense(512, activation='relu', name='fc_fusion1')(f)
    f = layers.Dense(256, activation='relu', name='fc_fusion2')(f)
    f = layers.Dropout(0.3, name='dropout')(f)
    q = layers.Dense(num_actions, name='q_values')(f)

    return Model(inputs=[img_in, state_in], outputs=q, name='DQNNetwork')


# ── Loaders ───────────────────────────────────────────────────────────────────
def load_yolo(path):
    from ultralytics import YOLO
    import torch
    m = YOLO(path)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    m.to(dev)
    print(f"[OK] YOLO  {dev.upper()} -- {path}")
    return m, dev


def load_agent(path):
    import tensorflow as tf
    tf.get_logger().setLevel('ERROR')

    model = build_dqn_network(NUM_ACTIONS)

    # Warm-up wajib sebelum load_weights
    _ = model([np.zeros((1,84,84,3), np.float32),
               np.zeros((1,10),      np.float32)], training=False)

    model.load_weights(path)
    print(f"[OK] Agent weights -- {path}  ({model.count_params():,} params)")
    return model


# ── Deteksi YOLO ──────────────────────────────────────────────────────────────
def detect_potholes(yolo, frame, device, smoothed_sev):
    import torch
    with torch.no_grad():
        res = yolo(frame, imgsz=320, conf=0.30, verbose=False, device=device)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    dets = []
    pdata = np.zeros(5, dtype=np.float32)

    if len(res) > 0 and len(res[0].boxes) > 0:
        boxes = res[0].boxes
        ih, iw = frame.shape[:2]

        for i in range(len(boxes)):
            x1,y1,x2,y2 = boxes.xyxy[i].cpu().numpy()
            cls  = int(boxes.cls[i].cpu().numpy())
            conf = float(boxes.conf[i].cpu().numpy())
            dets.append({'x1':int(x1),'y1':int(y1),'x2':int(x2),'y2':int(y2),
                         'cls':cls,'conf':conf,
                         'severity_label':SEVERITY_LABEL.get(cls,"MEDIUM")})

        bi = int(np.argmax(boxes.conf.cpu().numpy()))
        x1,y1,x2,y2 = boxes.xyxy[bi].cpu().numpy()
        cls = int(boxes.cls[bi].cpu().numpy())
        raw = SEVERITY_MAP.get(cls, 0.5)

        smoothed_sev = raw if smoothed_sev == 0.0 else 0.7*smoothed_sev + 0.3*raw
        pdata = np.array([(x1+x2)/2/iw, (y1+y2)/2/ih,
                          (x2-x1)/iw,   (y2-y1)/ih, smoothed_sev], dtype=np.float32)
    else:
        smoothed_sev = 0.0

    return pdata, dets, smoothed_sev


# ── State builder ─────────────────────────────────────────────────────────────
def build_state(frame, pdata):
    img = cv2.cvtColor(cv2.resize(frame,(84,84)), cv2.COLOR_BGR2RGB)
    st  = np.concatenate([pdata, DUMMY_VEHICLE_STATE])
    return img, st


# ── Prediksi aksi ─────────────────────────────────────────────────────────────
def predict_action(model, img, state):
    q = model([img.astype(np.float32)[None],
               state.astype(np.float32)[None]], training=False).numpy()[0]
    return int(np.argmax(q)), q


# ── Visualisasi ───────────────────────────────────────────────────────────────
def draw_overlay(frame, dets, action, q_values, pdata, fidx, fps):
    out = frame.copy()
    h, w = out.shape[:2]

    # Bounding boxes
    for d in dets:
        col = SEVERITY_COLOR.get(d['severity_label'], (200,200,200))
        cv2.rectangle(out, (d['x1'],d['y1']), (d['x2'],d['y2']), col, 2)
        lbl = f"{d['severity_label']} {d['conf']:.2f}"
        (tw,th),_ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(out, (d['x1'], d['y1']-th-6), (d['x1']+tw+4, d['y1']), col, -1)
        cv2.putText(out, lbl, (d['x1']+2, d['y1']-4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,0,0), 1, cv2.LINE_AA)

    # Panel kiri atas
    ov = out.copy()
    cv2.rectangle(ov, (8,8), (308,168), (15,15,15), -1)
    cv2.addWeighted(ov, 0.7, out, 0.3, 0, out)

    ac = ACTION_COLORS.get(action,(255,255,255))
    lines = [
        (f"Frame : {fidx}",                              (200,200,200)),
        (f"FPS   : {fps:.1f}",                           (180,180,180)),
        ("", None),
        (f"[{ACTION_ICONS[action]}] {ACTION_NAMES[action]}", ac),
        (f"Lubang: {len(dets)} detected",                (200,200,200)),
    ]
    if pdata[4] > 0:
        sv = pdata[4]
        sl, sc = ("LOW",(0,255,100)) if sv<0.45 else (("MEDIUM",(0,165,255)) if sv<0.75 else ("HIGH",(0,0,255)))
        lines.append((f"Sev   : {sl} ({sv:.2f})", sc))

    y0 = 28
    for txt, col in lines:
        if not txt: y0+=5; continue
        cv2.putText(out, txt, (16,y0), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
        y0 += 21

    # Q-values bar (kanan bawah)
    n, bmax = NUM_ACTIONS, 110
    px, py = w-235, h-n*22-30
    ov2 = out.copy()
    cv2.rectangle(ov2, (px-6,py-18), (w-4,h-4), (15,15,15), -1)
    cv2.addWeighted(ov2, 0.7, out, 0.3, 0, out)
    cv2.putText(out,"Q-Values",(px,py-4),cv2.FONT_HERSHEY_SIMPLEX,0.45,(180,180,180),1)

    qn = q_values - q_values.min()
    qr = max(qn.max(), 1e-6)
    for i, q in enumerate(q_values):
        iy   = py + i*22 + 16
        blen = max(int(qn[i]/qr*bmax), 2)
        col  = ACTION_COLORS.get(i,(160,160,160))
        bold = 2 if i==action else 1
        cv2.rectangle(out,(px,iy-11),(px+blen,iy+3),col,-1)
        cv2.putText(out,f"{i} {ACTION_ICONS[i]} {q:.2f}",(px+blen+4,iy),
                    cv2.FONT_HERSHEY_SIMPLEX,0.36,col,bold,cv2.LINE_AA)

    # Garis posisi lateral lubang
    if pdata[4] > 0:
        cx = int(pdata[0]*w)
        cv2.line(out,(cx,0),(cx,h),(0,255,255),1,cv2.LINE_AA)
        cv2.putText(out,"pothole",(cx+4,20),cv2.FONT_HERSHEY_SIMPLEX,0.4,(0,255,255),1)

    return out


# ── Main loop ─────────────────────────────────────────────────────────────────
def run(video_path, yolo_path, agent_path, output_path=None, show=True):
    yolo, device = load_yolo(yolo_path)
    agent        = load_agent(agent_path)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        sys.exit(f"[ERROR] Tidak bisa buka: {video_path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    src_w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"\n[Video] {src_w}x{src_h} @ {src_fps:.1f}fps | {total} frames")

    writer = None
    if output_path:
        writer = cv2.VideoWriter(output_path,
                                 cv2.VideoWriter_fourcc(*'mp4v'),
                                 src_fps, (src_w, src_h))
        print(f"[Output] {output_path}")

    sev, fidx, t0 = 0.0, 0, time.time()
    print("\n>> Mulai... (tekan Q / ESC untuk berhenti)\n")

    while True:
        ret, frame = cap.read()
        if not ret: break
        fidx += 1

        pdata, dets, sev = detect_potholes(yolo, frame, device, sev)
        img84, state     = build_state(frame, pdata)
        action, qvals    = predict_action(agent, img84, state)

        t1 = time.time(); fps = 1.0/max(t1-t0,1e-6); t0=t1
        vis = draw_overlay(frame, dets, action, qvals, pdata, fidx, fps)

        if writer: writer.write(vis)
        if show:
            cv2.imshow("YOLO + DQN | Q to quit", vis)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord('q'), ord('Q'), 27):
                print("\n[Stop] User berhenti."); break

        if fidx % 60 == 0:
            print(f"  [{fidx:>5}/{total}] action={action}({ACTION_NAMES[action]}) "
                  f"lubang={len(dets)} sev={pdata[4]:.2f} fps={fps:.1f}")

    cap.release()
    if writer: writer.release()
    cv2.destroyAllWindows()
    print(f"\n[Done] {fidx} frame selesai diproses.")


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Test YOLO+DQN pada video (tanpa CARLA)")
    p.add_argument("--video",   required=True,       help="Path video input")
    p.add_argument("--yolo",    required=True,       help="Path best.pt")
    p.add_argument("--agent",   required=True,       help="Path agent.h5 (weights only)")
    p.add_argument("--output",  default=None,        help="(opsional) Path video output .mp4")
    p.add_argument("--no-show", action="store_true", help="Jangan tampilkan jendela OpenCV")
    a = p.parse_args()

    run(a.video, a.yolo, a.agent, a.output, not a.no_show)