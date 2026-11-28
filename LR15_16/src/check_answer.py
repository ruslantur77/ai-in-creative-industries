import lab1516_lib as L
text = open("assistant_answer_c5.txt", encoding="utf-8").read()
objs = L.parse_answer(text)
if objs:
    errs = L.check_prompts(objs)
    for i, e in enumerate(errs, 1):
        print(f"Объект {i}: {'OK' if not e else e}")
else:
    print("Не удалось разобрать JSON")