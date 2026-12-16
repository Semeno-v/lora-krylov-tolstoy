"""Два адаптера для одной Qwen. Все этапы запускаются командой python solution.py.

За основу взяты задания prepare_data.py, train_lora.py и generate.py из семинара
https://github.com/nebeh/rl_guu/tree/rl_26/seminar/LoRA/task
"""

import argparse
import hashlib
import json
import math
import random
import re
import time
from html import unescape
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from xml.etree import ElementTree as ET

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
AUTHORS = {"krylov": "Крылов", "tolstoy": "Толстой"}
SEED = 42
TRAIN_PROMPT = "Напиши короткий рассказ."
PROMPT = "Напиши рассказ о том, как два соседа перепутали зонты."
TEMPERATURE = 0.8
MAX_NEW = 160
MAX_LEN = 512
EPOCHS = 3
ACCUMULATION = 4
LR = 2e-4


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
                    + "\n", encoding="utf-8")


def read_rows(path):
    return [json.loads(line)["text"] for line in path.read_text(encoding="utf-8").splitlines()]


def encode(text, tokenizer):
    user = [{"role": "user", "content": TRAIN_PROMPT}]
    prefix = tokenizer.apply_chat_template(user, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(user + [{"role": "assistant", "content": text}])
    # Считаем ошибку по ответу, включая маркер конца реплики.
    if full[:len(prefix)] != prefix or len(full) > MAX_LEN:
        raise ValueError("Нарушена граница ответа или превышена длина контекста")
    labels = [-100] * len(prefix) + full[len(prefix):]
    return full, labels, len(full) - len(prefix)


# Пары подбирались по числу токенов. Список зафиксирован до обучения.
KRYLOV = "https://ocr.krossw.ru/html/krylov/krylov-basni_kniga{}-ls_{}.htm"
TOLSTOY = ("https://raw.githubusercontent.com/tolstoydigital/TEI/"
           "91b92a6b6fe77abbf2302e5654c02dc27ecfdb54/texts/azbuka/")
PAIRS = [
    (5, 17, "v21_118_119_Dojnaja_korova.xml"),
    (6, 1, "v21_152_152_Lisitsa_i_kozel.xml"),
    (2, 18, "v21_112_112_Galka_i_golubi.xml"),
    (6, 9, "v21_157_157_Volk_v_pyli.xml"),
    (5, 3, "v21_154_154_Zhuravl_i_aist.xml"),
    (6, 18, "v21_123_123_Uchenyj_syn.xml"),
    (5, 20, "v21_105_105_Muravej_i_golubka.xml"),
    (6, 17, "v21_112_112_Osel_i_loshad.xml"),
    (4, 5, "v21_230_230_Kot_i_myshi.xml"),
    (5, 2, "v21_207_207_Olen.xml"),
    (5, 9, "v21_243_243_Ptitsy_v_seti.xml"),
    (4, 4, "v21_269_270_Dva_tovarischa.xml"),
    (6, 5, "v21_182_182_Vodjanoj_i_zhemchuzhina.xml"),
    (5, 12, "v21_171_171_Telenok_na_ldu.xml"),
    (8, 8, "v21_274_274_Volk_i_jagnenok.xml"),
    (1, 3, "v21_173_173_Sokol_i_petuh.xml"),
    (6, 23, "v21_213_213_Loshad_i_hozjaeva.xml"),
    (2, 15, "v21_211_211_Komar_i_lev.xml"),
    (2, 11, "v21_208_209_Slepoj_i_moloko.xml"),
    (4, 8, "v21_225_225_Topor_i_pila.xml"),
    (1, 17, "v21_304_304_Muzhik_i_vodjanoj.xml"),
    (7, 7, "v21_155_155_Sova_i_zajats.xml"),
    (9, 10, "v21_271_272_Dub_i_oreshnik.xml"),
    (2, 7, "v21_277_277_Lisij_hvost.xml"),
]


def parse_verse(raw):
    html = raw.decode("cp1251")
    body = html.split('<p align="justify">', 1)[1].split('<p><center>', 1)[0]
    lines = [unescape(s).strip() for s in body.split("<br>")]
    # Последнее вхождение заголовка отделяет басню от оглавления.
    pos = max(i for i, line in enumerate(lines) if re.match(r"^[IVXl]+\.?\s+[А-ЯЁ]", line))
    title = lines[pos].split(maxsplit=1)[1].capitalize()
    verse = "\n".join("" if re.fullmatch(r"-{3,}", line) else line for line in lines[pos+1:])
    text = re.sub(r"\n{3,}", "\n\n", verse).strip()
    if re.search(r"[<>0-9A-Za-z#*&]", text) or text.count("«") != text.count("»"):
        raise ValueError(f"Проверьте разметку басни {title}")
    return title, text


def parse_prose(raw):
    tree = ET.fromstring(raw)
    for node in tree.iter():
        node.tag = node.tag.split("}")[-1]
    title = tree.findtext(".//title[@type='main']").strip()
    paragraphs = []
    for p in tree.findall(".//body/div/p"):
        # Сохраняем слова со ссылками на словарь, пропускаем примечания издания.
        parts = [p.text or ""]
        for child in p:
            if child.tag != "note" and not child.get("target", "").startswith("#note"):
                parts.extend(child.itertext())
            parts.append(child.tail or "")
        line = " ".join("".join(parts).split())
        if line:
            paragraphs.append(re.sub(r" +([.,!?:;»])", r"\1", line))
    if paragraphs[0] != "(Басня)":
        raise ValueError(f"В издании нет жанровой пометы у текста {title}")
    return title, "\n".join(paragraphs[1:])


def download(url, cache):
    path = cache / url.rsplit("/", 1)[-1]
    if not path.exists():
        for attempt in range(3):
            try:
                with urlopen(url, timeout=60) as response:
                    raw = response.read()
                path.write_bytes(raw)
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
    return path.read_bytes()


def prepare(root, tokenizer):
    data = root / "data"
    cache = data / "raw"
    cache.mkdir(parents=True, exist_ok=True)
    order = list(PAIRS)
    random.Random(SEED).shuffle(order)
    seen = set()
    manifest = []
    for author in AUTHORS:
        rows = {"train": [], "test": []}
        for index, (book, number, name) in enumerate(order):
            if author == "krylov":
                url = KRYLOV.format(book, number)
                title, text = parse_verse(download(url, cache))
            else:
                url = TOLSTOY + name
                title, text = parse_prose(download(url, cache))
            if len(text) < 200 or text in seen or "\ufffd" in text:
                raise ValueError(f"Проверьте текст {title}")
            seen.add(text)
            part = "train" if index < 16 else "test"
            ids, _, size = encode(text, tokenizer)
            manifest.append(dict(author=author, split=part, title=title, url=url,
                                 chars=len(text), tokens=size, length=len(ids),
                                 sha256=hashlib.sha256(text.encode()).hexdigest()))
            rows[part].append(json.dumps({"text": text}, ensure_ascii=False))
        for part, lines in rows.items():
            path = data / f"{author}_{part}.jsonl"
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            print(author, part, len(lines), flush=True)
    path = root / "corpus.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Исходные тексты или токенизатор отличаются от сохранённой выборки")
    save_json(path, manifest)


def load_split(root, author, split, tokenizer):
    info = json.loads((root / "corpus.json").read_text(encoding="utf-8"))
    expected = [item["sha256"] for item in info
                if item["author"] == author and item["split"] == split]
    texts = read_rows(root / "data" / f"{author}_{split}.jsonl")
    if not texts or [hashlib.sha256(t.encode()).hexdigest() for t in texts] != expected:
        raise ValueError(f"Изменилась выборка {author}, {split}. Повторите prepare.")
    return [encode(text, tokenizer) for text in texts]


def batch_loss(model, row):
    ids, labels, _ = row
    x = torch.tensor([ids], device=model.device)
    y = torch.tensor([labels], device=model.device)
    return model(input_ids=x, attention_mask=torch.ones_like(x), labels=y, use_cache=False).loss


def digest(base):
    # После unload сравниваем содержимое всех параметров, а не только их размеры.
    h = hashlib.sha256()
    for name, tensor in base.named_parameters():
        h.update(name.encode())
        h.update(tensor.detach().cpu().contiguous().numpy())
    return h.hexdigest()


def build_lora():
    return LoraConfig(
        task_type=TaskType.CAUSAL_LM, revision=REVISION, r=16, lora_alpha=32,
        lora_dropout=0.05, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )


def detach(model):
    base = model.unload()
    if any("lora_" in name for name, _ in base.named_parameters()):
        raise RuntimeError("В базовой модели остались матрицы LoRA")
    # В PEFT 0.18 после выгрузки может остаться описание прошлого адаптера.
    if hasattr(base, "peft_config"):
        del base.peft_config
    return base


def train(base, rows, out):
    set_seed(SEED)
    rng = random.Random(SEED)
    model = get_peft_model(base, build_lora())
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    assert params and all("lora_" in k for k, p in model.named_parameters() if p.requires_grad)
    n_params = sum(p.numel() for p in params)
    print(out.name, n_params, "обучаемых параметров", flush=True)
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    steps = math.ceil(len(rows) / ACCUMULATION) * EPOCHS
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda i: 1 - i / steps)
    log = []
    for epoch in range(1, EPOCHS + 1):
        order = rng.sample(rows, len(rows))
        for start in range(0, len(rows), ACCUMULATION):
            group = order[start:start + ACCUMULATION]
            n = sum(row[2] for row in group)
            optimizer.zero_grad(set_to_none=True)
            group_loss = 0.0
            # Один пример в памяти. Каждый токен ответа имеет одинаковый вес.
            for row in group:
                loss = batch_loss(model, row) * (row[2] / n)
                loss.backward()
                group_loss += loss.item()
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            log.append(dict(step=len(log) + 1, epoch=epoch, tokens=n, loss=group_loss,
                            lr=optimizer.param_groups[0]["lr"], grad_norm=norm.item()))
            optimizer.step()
            scheduler.step()
            print(f"{out.name} {len(log)}/{steps}  loss {group_loss:.4f}", flush=True)

    # В каталоге адаптера остаются только конфигурация PEFT и матрицы LoRA.
    with TemporaryDirectory() as temp:
        model.save_pretrained(temp, save_embedding_layers=False)
        out.mkdir(parents=True, exist_ok=True)
        for file in ("adapter_model.safetensors", "adapter_config.json"):
            (out / file).write_bytes((Path(temp) / file).read_bytes())
    return detach(model), {"trainable": n_params, "steps": log}


@torch.inference_mode()
def evaluate(model, rows):
    model.eval()
    losses = [batch_loss(model, row).item() for row in rows]
    counts = [row[2] for row in rows]
    mean = sum(x * n for x, n in zip(losses, counts)) / sum(counts)
    return dict(loss=mean, tokens=sum(counts), per_text=losses)


@torch.inference_mode()
def generate(model, tokenizer):
    model.eval()
    set_seed(SEED)
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": PROMPT}],
        add_generation_prompt=True, return_tensors="pt",
    ).to(model.device)
    output = model.generate(
        input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=MAX_NEW,
        do_sample=True, temperature=TEMPERATURE, top_p=0.8, top_k=20,
        repetition_penalty=1.1, pad_token_id=tokenizer.pad_token_id,
    )
    tokens = output[0, ids.shape[1]:].tolist()
    text = tokenizer.decode(tokens, skip_special_tokens=True).strip()
    # Для печати используем обычный дефис. Номера исходных токенов хранятся отдельно.
    text = text.replace("\u2014", "-").replace("\u2013", "-")
    return text, tokens


def compare(base, tokenizer, tests, root, base_hash):
    lines = [f"Промпт: {PROMPT}", ""]
    results = {}
    for key in ["base", *AUTHORS]:
        title = "Базовая модель" if key == "base" else "LoRA: " + AUTHORS[key]
        model = base if key == "base" else PeftModel.from_pretrained(base, root / "output" / key)
        metrics = {author: evaluate(model, rows) for author, rows in tests.items()}
        text, tokens = generate(model, tokenizer)
        results[key] = {"test": metrics, "new_tokens": tokens}
        lines.extend(["### " + title, text, ""])
        print(title, {k: v["loss"] for k, v in metrics.items()}, flush=True)
        if key != "base":
            base = detach(model)
        if digest(base) != base_hash:
            raise RuntimeError("При смене адаптера изменились веса базы")
    # Без тестовых текстов пишем только повторные ответы в отдельный каталог.
    dest = root if tests else root / "replay"
    dest.mkdir(exist_ok=True)
    (dest / "generations.md").write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    save_json(dest / "evaluation.json", dict(model=MODEL, revision=REVISION,
              base_sha256=base_hash, prompt=PROMPT, seed=SEED, temperature=TEMPERATURE,
              max_new_tokens=MAX_NEW, top_p=0.8, top_k=20, repetition_penalty=1.1, results=results))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", choices=["prepare", "train", "generate", "all"],
                        default="all")
    parser.add_argument("--model-dir", type=Path, help="Локальный снимок Qwen вместо Hugging Face")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    root = args.out
    root.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    source = args.model_dir or MODEL
    tokenizer = AutoTokenizer.from_pretrained(source, revision=REVISION)
    if args.stage in ("prepare", "all"):
        prepare(root, tokenizer)
    if args.stage == "prepare":
        return

    base = AutoModelForCausalLM.from_pretrained(
        source, revision=REVISION, dtype=torch.float32, use_safetensors=True,
    )
    base.name_or_path = MODEL
    base.config._name_or_path = MODEL
    if torch.cuda.is_available():
        base = base.cuda()
    fingerprint = digest(base)
    print("SHA-256 базы", fingerprint, flush=True)
    if args.stage in ("train", "all"):
        for author in AUTHORS:
            rows = load_split(root, author, "train", tokenizer)
            base, log = train(base, rows, root / "output" / author)
            log["before"], log["after"] = fingerprint, digest(base)
            if log["after"] != fingerprint:
                raise RuntimeError("При обучении изменились веса базы")
            save_json(root / f"train_{author}.json", log)
    if args.stage in ("generate", "all"):
        tests = {}
        for author in AUTHORS:
            path = root / "data" / f"{author}_test.jsonl"
            if path.exists():
                tests[author] = load_split(root, author, "test", tokenizer)
        if len(tests) == 1:
            raise ValueError("Для сравнения нужны оба тестовых корпуса")
        if not tests:
            print("Без тестовых данных. Повторные ответы будут в папке replay.")
        compare(base, tokenizer, tests, root, fingerprint)


if __name__ == "__main__":
    main()
