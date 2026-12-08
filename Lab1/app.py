import os
import json
import time
import numpy as np
from PIL import Image
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)
UPLOAD = os.path.join('static', 'uploads')
SAVED = os.path.join('static', 'saved_vectors')
os.makedirs(UPLOAD, exist_ok=True)
os.makedirs(SAVED, exist_ok=True)


ETALONS = {}   
TRAINING = {}  



def ok(**kw):
    return jsonify(status='success', **kw)


def err(msg):
    return jsonify(status='error', message=msg)


def safe(name):
    return ''.join(c if c.isalnum() else '_' for c in name.strip())


def web(path):
   
    return '/' + path.replace('\\', '/') + f'?t={time.time_ns()}'


def params():
    f = request.form if request.method == 'POST' else request.args

    def g(key, default):
        try:
            return max(1, min(int(f.get(key, default)), 64))
        except ValueError:
            return default
    return g('rows', 5), g('cols', 5), ('white' if f.get('ink') == 'white' else 'black')


def store(file, name):
    path = os.path.join(UPLOAD, name + '.png')
    try:
        Image.open(file.stream).save(path)
    except Exception:
        return None
    return path



def features(path, rows, cols, ink='black'):
    img = Image.open(path)
    if img.mode in ('RGBA', 'LA', 'P'):          
        img = img.convert('RGBA')
        bg = Image.new('RGBA', img.size, 'white')
        bg.alpha_composite(img)
        img = bg
    arr = np.array(img.convert('L'))
    ink_mask = (arr < 128) if ink == 'black' else (arr >= 128)

    h, w = ink_mask.shape
    
    re = np.linspace(0, h, rows + 1).round().astype(int)
    ce = np.linspace(0, w, cols + 1).round().astype(int)

    raw = np.array([ink_mask[re[r]:re[r + 1], ce[c]:ce[c + 1]].sum()
                    for r in range(rows) for c in range(cols)], dtype=float)
    total = raw.sum()
    norm = raw / total if total > 0 else raw.copy()   # сума координат = 1
    return raw, norm


def vec_info(path, rows, cols, ink):
    raw, norm = features(path, rows, cols, ink)
    return {'raw': raw.astype(int).tolist(), 'norm': np.round(norm, 4).tolist()}


def distances(v1, v2):
    d = np.asarray(v1) - np.asarray(v2)
    return {'euclidean': float(np.sqrt(np.sum(d ** 2))),
            'chebyshev': float(np.max(np.abs(d))),
            'manhattan': float(np.sum(np.abs(d)))}


def cluster_stats(rows, cols, ink):
    out = {}
    for name, paths in TRAINING.items():
        a = np.array([features(p, rows, cols, ink)[1] for p in paths])
        out[name] = {'samples': len(paths),
                     'center': np.round(a.mean(axis=0), 4).tolist(),
                     'min': np.round(a.min(axis=0), 4).tolist(),
                     'max': np.round(a.max(axis=0), 4).tolist()}
    return out



@app.route('/')
def index():
    return render_template('index.html')


@app.route('/extract', methods=['POST'])
def extract():
    file = request.files.get('file')
    rows, cols, ink = params()
    if not file:
        return err('Завантажте файл')
    stem = safe(os.path.splitext(file.filename)[0]) or 'image'
    path = store(file, 'task1_' + stem)
    if not path:
        return err('Не вдалося відкрити зображення')
    raw, norm = features(path, rows, cols, ink)
    with open(os.path.join(SAVED, stem + '.json'), 'w', encoding='utf-8') as fh:
        json.dump({'rows': rows, 'cols': cols, 'raw': raw.astype(int).tolist(),
                   'norm': norm.tolist()}, fh, ensure_ascii=False)
    return ok(image_path=web(path), rows=rows, cols=cols,
              saved=f'static/saved_vectors/{stem}.json', **vec_info(path, rows, cols, ink))


# Завдання 2
@app.route('/upload_etalon', methods=['POST'])
def upload_etalon():
    name = (request.form.get('class_name') or '').strip()
    file = request.files.get('file')
    if not (name and file):
        return err('Помилка введення даних')
    path = store(file, 'etalon_' + safe(name))
    if not path:
        return err('Не вдалося відкрити зображення')
    ETALONS[name] = path
    return ok()


@app.route('/etalons')
def etalons():
    rows, cols, ink = params()
    return jsonify([{'class': n, 'image_path': web(p), 'rows': rows, 'cols': cols,
                     **vec_info(p, rows, cols, ink)} for n, p in ETALONS.items()])


@app.route('/classify_unknown', methods=['POST'])
def classify_unknown():
    file = request.files.get('file')
    norm_type = request.form.get('norm_type', 'euclidean')
    rows, cols, ink = params()
    if norm_type not in ('euclidean', 'chebyshev', 'manhattan'):
        norm_type = 'euclidean'
    if not file:
        return err('Завантажте файл')
    if not ETALONS:
        return err('Спочатку додайте хоча б один еталон!')
    path = store(file, 'unknown')
    if not path:
        return err('Не вдалося відкрити зображення')

    _, norm = features(path, rows, cols, ink)
    res = {n: {k: round(v, 5) for k, v in distances(norm, features(p, rows, cols, ink)[1]).items()}
           for n, p in ETALONS.items()}
    best = min(res, key=lambda n: res[n][norm_type])
    return ok(image_path=web(path), rows=rows, cols=cols, distances=res,
              classified_class=best, norm_type=norm_type, **vec_info(path, rows, cols, ink))


# Завдання 3
@app.route('/add_training_sample', methods=['POST'])
def add_training_sample():
    name = (request.form.get('class_name') or '').strip()
    file = request.files.get('file')
    rows, cols, ink = params()
    if not (name and file):
        return err('Помилка введення даних')
    samples = TRAINING.setdefault(name, [])
    path = store(file, f'train_{safe(name)}_{len(samples)}')
    if not path:
        return err('Не вдалося відкрити зображення')
    samples.append(path)
    return ok(class_name=name, sample_count=len(samples), image_path=web(path),
              rows=rows, cols=cols, clusters=cluster_stats(rows, cols, ink),
              **vec_info(path, rows, cols, ink))


@app.route('/classify_trained', methods=['POST'])
def classify_trained():
    file = request.files.get('file')
    method = request.form.get('method', 'center')
    rows, cols, ink = params()
    if not file:
        return err('Завантажте файл')
    if not TRAINING:
        return err('Навчальна вибірка порожня!')
    path = store(file, 'unknown_train')
    if not path:
        return err('Не вдалося відкрити зображення')

    _, norm = features(path, rows, cols, ink)
    v = np.array(norm)
    details = {}
    best = None

    if method == 'center':
        best_d = float('inf')
        for name, paths in TRAINING.items():
            center = np.mean([features(p, rows, cols, ink)[1] for p in paths], axis=0)
            d = float(np.sqrt(np.sum((v - center) ** 2)))
            details[name] = f'Відстань до центру кластера: {d:.4f}'
            if d < best_d:
                best_d, best = d, name
    else:
        matched = []
        for name, paths in TRAINING.items():
            a = np.array([features(p, rows, cols, ink)[1] for p in paths])
            inside = bool(np.all((v >= a.min(axis=0)) & (v <= a.max(axis=0))))
            details[name] = 'Потрапляє в область кластера' if inside else 'Поза областю кластера'
            if inside:
                matched.append(name)
        if len(matched) == 1:
            best = matched[0]
        elif matched:
            best = 'Неоднозначно: ' + ', '.join(matched)
        else:
            best = 'Не визначено (поза межами всіх класів)'

    return ok(image_path=web(path), rows=rows, cols=cols, classified_class=best,
              details=details, **vec_info(path, rows, cols, ink))


if __name__ == '__main__':
    app.run(debug=True) 