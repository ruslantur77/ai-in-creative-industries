# ЛР 15-16, вариант 26: заказчик 5, вопрос 2 (резкость до/после стилизации).
import json
import os
import time
import torch
import numpy as np
import hashlib
import lab1516_lib as L
import lab14_lib as S
from PIL import Image

C = 5
cl = L.CLIENTS[C]
os.makedirs("out_v26", exist_ok=True)

# 1. Чтение промптов
print("Чтение промптов ассистента...", flush=True)
A_objs = L.parse_answer(open("assistant_answer_c5.txt", encoding="utf-8").read())
PROMPTS_A = [L.json_to_prompt(o) for o in A_objs]  # Серия А: от ассистента
PROMPTS_B = [f"{t}, {cl['brief']}" for t in cl["themes"]]  # Серия В: тема + бриф

json.dump({"A": PROMPTS_A, "B": PROMPTS_B}, open("out_v26/prompts.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

# 2. Генерация
print("\nГенерация 12 изображений (SD Turbo)...", flush=True)
pipe = L.load_pipe(int(os.environ.get("LAB_THREADS", "4")))
for s in "AB":
    for i, (p, seed) in enumerate(zip(PROMPTS_A if s == "A" else PROMPTS_B, L.SEEDS)):
        f = f"out_v26/{s}{i + 1}_raw.png"
        if not os.path.exists(f):
            t0 = time.time()
            L.generate(pipe, p, seed).save(f)
            print(f"  {f} готов ({round(time.time() - t0, 1)} с)", flush=True)

# 3. Стилизация и постобработка (вопрос 2)
print("\nСтилизация и постобработка...", flush=True)
print("Серия А: резкость -> стилизация", flush=True)
print("Серия В: стилизация -> резкость", flush=True)

st = S.load(cl["style"], S.BASE["size"])

for s in "AB":
    for i in range(6):
        f_raw = f"out_v26/{s}{i + 1}_raw.png"
        f_final = f"out_v26/{s}{i + 1}_final.png"
        if os.path.exists(f_final):
            continue
        
        img_raw = Image.open(f_raw).convert("RGB")
        tensor_raw = L.to_tensor(img_raw)
        
        t0 = time.time()
        if s == "A":
            # Сначала резкость, потом стилизация
            tensor_sharp = L.unsharp(tensor_raw)
            y, _ = S.stylize(tensor_sharp, st, S.BASE)
        else:
            # Сначала стилизация, потом резкость
            y, _ = S.stylize(tensor_raw, st, S.BASE)
            y = L.unsharp(y)
            
        L.to_pil(y).save(f_final)
        print(f"  {f_final} готов ({round(time.time() - t0, 1)} с)", flush=True)

# 4. Автоматическая оценка
print("\nАвтоматическая оценка...", flush=True)
res = {}
for s in "AB":
    raw = [Image.open(f"out_v26/{s}{i + 1}_raw.png").convert("RGB") for i in range(6)]
    fin = [Image.open(f"out_v26/{s}{i + 1}_final.png").convert("RGB") for i in range(6)]
    
    m = [S.metrics(L.to_tensor(f), L.to_tensor(r), st) for f, r in zip(fin, raw)]
    
    res[s] = dict(
        clip_brief_raw=L.clip_sim(raw, cl["brief"]),
        clip_brief_final=L.clip_sim(fin, cl["brief"]),
        clip_theme_final=[L.clip_sim([f], t)[0] for f, t in zip(fin, cl["themes"])],
        diversity_raw=L.series_diversity(raw),
        diversity_final=L.series_diversity(fin),
        content_dist=[x["content_dist"] for x in m],
        style_dist=[x["style_dist"] for x in m],
        edge_final=[round(L.edge(L.to_tensor(f)), 4) for f in fin]
    )
    L.sheet(raw + fin, [f"{s}{i + 1} raw" for i in range(6)] + [f"{s}{i + 1} final" for i in range(6)], f"out_v26/sheet_{s}.png")
    print(f"Серия {s} оценена.", flush=True)

# Слепой лист
finals = [Image.open(f"out_v26/{s}{i + 1}_final.png").convert("RGB") for s in "AB" for i in range(6)]
blind_key = {k: ("AB"[v // 6] + str(v % 6 + 1)) for k, v in L.blind_sheet(finals, "out_v26/blind_sheet.png").items()}
res["blind_key"] = blind_key

# 5. Повтор по паспорту (A1)
print("\nПовтор по паспорту (A1)...", flush=True)
r = L.generate(pipe, PROMPTS_A[0], L.SEEDS[0])
t_sharp = L.unsharp(L.to_tensor(r))
y_rep, _ = S.stylize(t_sharp, st, S.BASE)
rep_sha = L.sha(y_rep)
saved_sha = hashlib.sha256(np.asarray(Image.open("out_v26/A1_final.png").convert("RGB")).tobytes()).hexdigest()
res["repeat_A1"] = dict(sha_repeat=rep_sha[:16], sha_saved=saved_sha[:16], equal=rep_sha == saved_sha)
print(f"SHA повтор: {rep_sha[:16]}, сохраненный: {saved_sha[:16]} -> {'СОВПАЛО' if rep_sha == saved_sha else 'НЕ СОВПАЛО'}")

# 6. Паспорт
L.passport("out_v26/passport.json",
           client=C,
           question="порядок звеньев: резкость до стилизации (A) против после (B)",
           model=L.MODEL_ID, revision=L.REVISION, seeds=list(L.SEEDS), size_gen=512,
           stylize=dict(S.BASE, style_layers=list(S.BASE["style_layers"])), style_image=cl["style"],
           unsharp=dict(amount=1.0, sigma=1.0), clip=L.CLIP_ID + "@" + L.CLIP_REV,
           prompts={"A": PROMPTS_A, "B": PROMPTS_B}, results=res)

json.dump(res, open("out_v26/results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("\nГОТОВО. Всё сохранено в out_v26/", flush=True)