"""
Лабораторна робота №2
Перцептрон Розенблата, мережі Хопфілда та Хемінга (Flask + NumPy + Pillow)
"""

import io
import numpy as np
from PIL import Image
from flask import Flask, render_template, request, jsonify

GRID = 10         # сітка 10x10
SIDE = 100        # розмір 100x100 px
CELL_AREA = (SIDE // GRID) ** 2  # 100 пікселів у клітині
N = GRID * GRID   # N = 100

app = Flask(__name__)

# Стан системи
perc = {
    "samples": [],  # список зразків
    "w": None,
    "b": 0.5,
    "r": 0.1,
    "upd_b": True
}

net = {
    "refs": {},   # 3 еталони
    "built": None
}

def load_image(file_storage):
    """Завантаження зображення та приведення до 100x100 L (градації сірого)."""
    img = Image.open(io.BytesIO(file_storage.read()))
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img)
    return img.convert("L").resize((SIDE, SIDE), Image.LANCZOS)

def get_abs_vector(img):
    """Абсолютний вектор: кількість чорних пікселів (яскравість < 128) у кожному секторі 10x10."""
    ink = (np.asarray(img) < 128).astype(int)
    cells = ink.reshape(GRID, SIDE // GRID, GRID, SIDE // GRID).sum(axis=(1, 3))
    return cells.reshape(-1).astype(float)

def get_norm_vector(abs_vec):
    """Нормований вектор: частка чорного [0..1]."""
    return abs_vec / CELL_AREA

def binarize_bipolar(norm_vec, thr=0.3):
    """Бінаризація у значенні -1 та +1 за порогом thr."""
    return np.where(norm_vec > thr, 1.0, -1.0)

# ==================== ПЕРЦЕПТРОН ====================

def perc_predict(x):
    """y = f(sum(w_i * x_i) - b). f(S) = +1 якщо S > 0, інакше -1."""
    s_raw = float(np.dot(perc["w"], x))
    net_sum = s_raw - perc["b"]
    y = 1 if net_sum > 0 else -1
    return s_raw, net_sum, y

@app.route("/")
def index():
    return render_template("index.html", grid=GRID, n=N)

@app.post("/api/perc/add")
def perc_add():
    label = request.form.get("label", "A")
    file = request.files["file"]
    a = get_abs_vector(load_image(file))
    nv = get_norm_vector(a)
    d = 1 if label == "A" else -1
    
    perc["samples"].append({
        "name": file.filename,
        "label": label,
        "d": d,
        "abs": a.tolist(),
        "norm": nv.tolist()
    })
    return jsonify(status="ok", index=len(perc["samples"]) - 1, abs=a.tolist(), norm=nv.tolist())

@app.post("/api/perc/clear")
def perc_clear():
    perc["samples"] = []
    perc["w"] = None
    return jsonify(status="ok")

@app.post("/api/perc/init")
def perc_init():
    data = request.get_json() or {}
    perc["r"] = float(data.get("r", 0.1))
    perc["upd_b"] = bool(data.get("upd_b", True))
    
    # Випадкові ваги 0 < w_i < 1 та 0 < b < 1 за методичкою
    rng = np.random.default_rng()
    perc["w"] = rng.uniform(0.1, 0.9, N)
    perc["b"] = float(rng.uniform(0.1, 0.9))
    
    return jsonify(w=perc["w"].tolist(), b=perc["b"], r=perc["r"])

@app.post("/api/perc/classify")
def perc_classify():
    if perc["w"] is None:
        return jsonify(error="Спочатку ініціалізуйте початкові ваги w та b!"), 400
    idx = int(request.get_json()["index"])
    x = np.array(perc["samples"][idx]["norm"])
    s_raw, net_sum, y = perc_predict(x)
    return jsonify(s_raw=s_raw, net_sum=net_sum, b=perc["b"], y=y, cls="A" if y == 1 else "B")

@app.post("/api/perc/teach")
def perc_teach():
    """Корекція ваг за формулою: w_i(t+1) = w_i(t) + r * [d(t) - y(t)] * x_i(t)."""
    if perc["w"] is None:
        return jsonify(error="Спочатку задайте початкові ваги!"), 400
    
    data = request.get_json()
    idx = int(data["index"])
    correct = bool(data["correct"])
    
    smp = perc["samples"][idx]
    x = np.array(smp["norm"])
    s_raw, net_sum, y = perc_predict(x)
    
    d = y if correct else -y
    changed = (d != y)
    
    if changed:
        delta = perc["r"] * (d - y) * x
        perc["w"] = perc["w"] + delta
        if perc["upd_b"]:
            # Поріг регулюється з протилежним знаком до суми
            perc["b"] = perc["b"] - perc["r"] * (d - y)
    else:
        delta = np.zeros(N)
        
    return jsonify(
        changed=changed, y=y, d=d,
        w=perc["w"].tolist(), b=perc["b"],
        delta=delta.tolist()
    )

@app.post("/api/perc/train")
def perc_train():
    """Автоматичне навчання по епохах."""
    if perc["w"] is None:
        return jsonify(error="Спочатку задайте початкові ваги!"), 400
    if len(perc["samples"]) < 2:
        return jsonify(error="Додайте хоча б по одному зразку обох класів!"), 400
        
    max_ep = int(request.get_json().get("max_epochs", 100))
    errors_log = []
    converged = False
    
    for ep in range(1, max_ep + 1):
        err_count = 0
        for smp in perc["samples"]:
            x = np.array(smp["norm"])
            d = smp["d"]
            _, _, y = perc_predict(x)
            if y != d:
                err_count += 1
                delta = perc["r"] * (d - y) * x
                perc["w"] += delta
                if perc["upd_b"]:
                    perc["b"] -= perc["r"] * (d - y)
        errors_log.append(err_count)
        if err_count == 0:
            converged = True
            break
            
    return jsonify(errors=errors_log, converged=converged, w=perc["w"].tolist(), b=perc["b"])

# ==================== ХОПФІЛД ТА ХЕМІНГ ====================

@app.post("/api/net/ref")
def net_ref():
    k = int(request.form["k"])
    file = request.files["file"]
    name = request.form.get("name") or f"Клас {k + 1}"
    
    a = get_abs_vector(load_image(file))
    perc_norm = get_norm_vector(a)
    
    net["refs"][k] = {
        "name": name,
        "abs": a.tolist(),
        "norm": perc_norm.tolist()
    }
    net["built"] = None
    return jsonify(abs=a.tolist(), norm=perc_norm.tolist())

@app.post("/api/net/build")
def net_build():
    thr = float(request.get_json().get("thr", 0.3))
    ks = sorted(net["refs"].keys())
    if len(ks) < 2:
        return jsonify(error="Завантажте еталони для 2 або 3 класів!"), 400
        
    names = [net["refs"][k]["name"] for k in ks]
    norms = [np.array(net["refs"][k]["norm"]) for k in ks]
    
    # Хопфілд: бінаризація (-1 / +1)
    X_hop = np.array([binarize_bipolar(v, thr) for v in norms])
    m = len(ks)
    
    # Розрахунок матриці W для Хопфілда за методичкою:
    # w_ij = sum_{k=1..m} x_i^k * x_j^k (для i != j), w_ii = 0
    W_hop = X_hop.T @ X_hop
    np.fill_diagonal(W_hop, 0.0)
    
    # Хемінг: w_ik = x_i^k / 2, b_k = n / 2
    # Вхідні вектори Хемінга за методичкою в діапазоні {-1, 1}
    X_ham = X_hop.copy()
    W1_ham = (X_ham / 2.0).T  # розмір (n, m)
    b1_ham = N / 2.0
    eps = 0.4 / m  # 0 < eps < 1/m
    
    net["built"] = {
        "names": names,
        "thr": thr,
        "X_hop": X_hop,
        "X_ham": X_ham,
        "W_hop": W_hop,
        "W1_ham": W1_ham,
        "b1_ham": b1_ham,
        "eps": eps,
        "m": m
    }
    
    return jsonify(
        names=names,
        abs=[net["refs"][k]["abs"] for k in ks],
        norm=[v.tolist() for v in norms],
        hop=X_hop.tolist(),
        ham=X_ham.tolist(),
        W=W_hop.tolist(),
        W1=W1_ham.tolist(),
        b1=b1_ham,
        eps=eps,
        capacity=0.15 * N,
        m=m
    )

def run_hopfield(W, x0, refs, names, max_iter=30):
    """Синхронне функціонування мережі Хопфілда."""
    y = x0.copy()
    trace = [y.tolist()]
    stable = False
    
    for _ in range(max_iter):
        S = W @ y
        # f(S) = +1 якщо S > 0, -1 якщо S < 0, залишається y якщо S == 0
        y_next = np.where(S > 0, 1.0, np.where(S < 0, -1.0, y))
        trace.append(y_next.tolist())
        
        if np.array_equal(y_next, y):
            stable = True
            break
        y = y_next
        
    # Відстань Хеммінга до еталонів (кількість неспівпадаючих бітів)
    dists = [int(np.sum(y != r)) for r in refs]
    best_idx = int(np.argmin(dists))
    exact = (dists[best_idx] == 0)
    
    return {
        "trace": trace,
        "iterations": len(trace) - 1,
        "stable": stable,
        "dists": dists,
        "best_name": names[best_idx],
        "exact": exact
    }

def run_hamming(W1, b1, eps, x, names, max_iter=100):
    """Функціонування мережі Хемінга (1-й шар та MAXNET 2-го шару)."""
    # 1-й шар: y_k^(1) = sum(w_ik * x_i) + b_k
    y1 = W1.T @ x + b1
    
    # 2-й шар (MAXNET)
    y = y1.copy()
    trace = [y.tolist()]
    m = len(y)
    stable = False
    
    for _ in range(max_iter):
        # S_j^(2)(t+1) = y_j^(2)(t) - eps * sum_{k != j} y_k^(2)(t)
        sum_other = np.sum(y) - y
        S = y - eps * sum_other
        y_next = np.maximum(S, 0.0) # Порогова активація (0 для S <= 0)
        
        trace.append(y_next.tolist())
        
        if np.allclose(y_next, y):
            stable = True
            break
        y = y_next
        
        # Перевірка чи залишився 1 активний нейрон
        if np.count_nonzero(y > 0) <= 1:
            stable = True
            break
            
    best_idx = int(np.argmax(y))
    return {
        "layer1": y1.tolist(),
        "trace": trace,
        "iterations": len(trace) - 1,
        "stable": stable,
        "best_name": names[best_idx]
    }

@app.post("/api/net/recognize")
def net_recognize():
    nb = net["built"]
    if nb is None:
        return jsonify(error="Спочатку побудуйте мережі!"), 400
        
    file = request.files["file"]
    a = get_abs_vector(load_image(file))
    nv = get_norm_vector(a)
    
    x_vec = binarize_bipolar(nv, nb["thr"])
    
    hop_res = run_hopfield(nb["W_hop"], x_vec, list(nb["X_hop"]), nb["names"])
    ham_res = run_hamming(nb["W1_ham"], nb["b1_ham"], nb["eps"], x_vec, nb["names"])
    
    return jsonify(
        abs=a.tolist(),
        norm=nv.tolist(),
        x_vec=x_vec.tolist(),
        hopfield=hop_res,
        hamming=ham_res,
        names=nb["names"]
    )

if __name__ == "__main__":
    app.run(debug=True)
    