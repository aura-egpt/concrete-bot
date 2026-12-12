import asyncio
import base64
import io
import os
import re

import aiohttp
from aiohttp import web
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from aiogram import Bot, Dispatcher, F, html
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.filters import Command, CommandStart
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.types import (
    BufferedInputFile,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    KeyboardButton,
    Message,
    ReplyKeyboardMarkup,
)

TOKEN = os.getenv("BOT_TOKEN")
GEMINI_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = "gemini-3.5-flash-lite"
GOST_DIR = "gost"

if not TOKEN:
    raise ValueError("Не задана переменная окружения BOT_TOKEN")

dp = Dispatcher()


class CState(StatesGroup):
    u, s, d = State(), State(), State()


class TLog(StatesGroup):
    choosing_name, active = State(), State()


mkb = ReplyKeyboardMarkup(
    keyboard=[
        [KeyboardButton(text="📊 Подсчет градуировки")],
        [KeyboardButton(text="🌡 Температурный журнал")],
        [KeyboardButton(text="✅ Приёмка бетона")],
        [KeyboardButton(text="⏳ Модуль крупности"), KeyboardButton(text="🧊 Серии кубов")],
        [KeyboardButton(text="📖 Справочник")],
    ],
    resize_keyboard=True,
)


def search_gost_context(question: str, max_chars: int = 30000) -> str:
    """Ищет наиболее релевантные фрагменты по всем .txt файлам в папке gost/."""
    search_dir = GOST_DIR if os.path.isdir(GOST_DIR) else "."
    files = [
        f for f in sorted(os.listdir(search_dir))
        if f.endswith(".txt") and f != "requirements.txt"
    ]
    if not files:
        return ""

    # Извлекаем номера стандартов (например, 22690, 70.13330) и слова длиннее 3 букв
    numbers = re.findall(r"\d{3,}(?:\.\d+)?", question)
    words = [w for w in re.findall(r"[а-яА-ЯёЁa-zA-Z0-9]+", question.lower()) if len(w) > 3]

    # Если в вопросе указан номер ГОСТ/СП — в приоритете файлы с этим номером в названии
    prioritized = [f for f in files if any(num in f for num in numbers)]
    target_files = prioritized if prioritized else files

    scored_chunks = []
    for filename in target_files:
        filepath = os.path.join(search_dir, filename)
        try:
            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
        except Exception:
            continue

        # Разбиваем текст на блоки по ~1500 символов с небольшим перекрытием
        step = 1300
        chunk_size = 1500
        for i in range(0, len(text), step):
            chunk = text[i : i + chunk_size]
            chunk_lower = chunk.lower()
            score = sum(chunk_lower.count(w) for w in words)
            if score > 0:
                scored_chunks.append((score, filename, chunk))

    # Сортируем по релевантности и набираем до max_chars
    scored_chunks.sort(key=lambda x: x[0], reverse=True)
    result = []
    total_len = 0
    for _, fname, chunk in scored_chunks:
        block = f"--- Источник: {fname} ---\n{chunk}\n"
        if total_len + len(block) > max_chars:
            break
        result.append(block)
        total_len += len(block)

    return "\n".join(result)


async def call_gemini(prompt: str, image_bytes: bytes | None = None) -> str:
    if not GEMINI_KEY:
        return "⚠️ Не задана переменная окружения GEMINI_API_KEY."

    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{GEMINI_MODEL}:generateContent?key={GEMINI_KEY}"
    )

    parts = [{"text": prompt}]
    if image_bytes:
        parts.append(
            {
                "inline_data": {
                    "mime_type": "image/jpeg",
                    "data": base64.b64encode(image_bytes).decode("utf-8"),
                }
            }
        )

    payload = {"contents": [{"parts": parts}]}

    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(url, json=payload, timeout=45) as resp:
                data = await resp.json()
                if resp.status != 200:
                    err_msg = data.get("error", {}).get("message", str(data))
                    return f"⚠️ Ошибка API ({resp.status}): {err_msg}"

                candidates = data.get("candidates", [])
                if not candidates:
                    return "⚠️ Модель не вернула ответ."

                res_parts = candidates[0].get("content", {}).get("parts", [])
                if not res_parts:
                    return "⚠️ Пустой ответ от модели."

                return res_parts[0].get("text", "⚠️ Текст ответа отсутствует.")
    except Exception as e:
        return f"⚠️ Ошибка сети при обращении к ИИ: {e}"


# --- СТАРТ ---
@dp.message(CommandStart())
async def cmd_start(m: Message, state: FSMContext):
    await state.set_state(None)
    await m.answer(
        f"Привет, {html.bold(m.from_user.full_name)}!\n"
        "Я — ваш инженерный помощник по бетону.\n\n"
        "💡 Задайте вопрос по ГОСТу через <code>!</code>\n"
        "Например: <code>!ГОСТ 22690 сколько кубиков нужно для градуировочной зависимости?</code>",
        reply_markup=mkb,
    )


# --- ИНЖЕНЕРНЫЙ ЭКСПЕРТ ПО ГОСТ ---
@dp.message(F.text.startswith("!"))
async def expert_mode(m: Message):
    question = m.text[1:].strip()
    if not question:
        await m.answer("Напишите вопрос сразу после знака `!`.")
        return

    msg = await m.answer("🧠 Ищу по базе ГОСТов и формирую ответ...")
    gost_text = search_gost_context(question)

    if not gost_text:
        await msg.edit_text(
            "⚠️ По этим ключевым словам ничего не найдено в базе ГОСТов. "
            "Попробуйте указать номер ГОСТа или другие термины."
        )
        return

    prompt = (
        "Ты — опытный инженер-технолог бетонного производства и строительной лаборатории. "
        "Опирайся на приведенные ниже выдержки из нормативных документов. "
        "Не копируй текст целиком — дай четкий, структурированный и практический инженерный ответ "
        "с указанием, из какого документа взята информация. "
        "Если точного ответа в выдержках нет, прямо укажи это.\n\n"
        f"ВЫДЕРЖКИ ИЗ НОРМАТИВОВ:\n{gost_text}\n\n"
        f"ВОПРОС ПОЛЬЗОВАТЕЛЯ:\n{question}"
    )

    answer = await call_gemini(prompt)
    safe_answer = html.quote(answer)[:3900]
    await msg.edit_text(f"💡 <b>Ответ инженера:</b>\n\n{safe_answer}")


# --- ТЕМПЕРАТУРНЫЙ ЖУРНАЛ ---
async def update_tlog_and_draw(
    matches, state: FSMContext, m: Message, msg_to_edit: Message | None = None
):
    data = await state.get_data()
    current_struct = data.get("tlog_current")
    histories = data.get("tlog_histories", {})
    history = histories.get(current_struct, [])

    current_m = {}
    warnings = []
    for s, t in matches:
        val = float(t.replace(",", "."))
        current_m[s] = val
        if val > 85:
            warnings.append(f"🔥 Датчик {s}: {val}°C")
        elif val < 5:
            warnings.append(f"❄️ Датчик {s}: {val}°C")

    history.append(current_m)
    histories[current_struct] = history
    await state.update_data(tlog_histories=histories)

    y1, y2, y3 = [], [], []
    for meas in history:
        v1 = [v for k, v in meas.items() if str(k).endswith(".1")]
        v2 = [v for k, v in meas.items() if str(k).endswith(".2")]
        v3 = [v for k, v in meas.items() if str(k).endswith(".3")]
        y1.append(np.mean(v1) if v1 else np.nan)
        y2.append(np.mean(v2) if v2 else np.nan)
        y3.append(np.mean(v3) if v3 else np.nan)

    x = np.arange(1, len(history) + 1)
    plt.figure(figsize=(10, 6))
    plt.plot(x, y1, label="Верх", color="green", marker="v", linewidth=2)
    plt.plot(x, y2, label="Середина", color="red", marker="o", linewidth=2)
    plt.plot(x, y3, label="Низ", color="blue", marker="^", linewidth=2)
    plt.axhline(y=85, color="darkred", linestyle="--")
    plt.axhline(y=5, color="darkblue", linestyle="--")
    plt.grid(True, linestyle=":")
    plt.xticks(x)
    plt.legend()
    plt.tight_layout()

    bf = io.BytesIO()
    plt.savefig(bf, format="png")
    bf.seek(0)
    plt.close()

    txt = f"📊 <b>{html.quote(str(current_struct))}</b> (Замер №{len(history)})\n" + (
        "\n".join(warnings) if warnings else ""
    )
    if msg_to_edit:
        await msg_to_edit.delete()
    await m.answer_photo(
        photo=BufferedInputFile(bf.read(), filename="t.png"), caption=txt
    )


@dp.message(F.text == "🌡 Температурный журнал")
async def start_tlog(m: Message, state: FSMContext):
    await state.set_state(TLog.choosing_name)
    await m.answer(
        "Введите название конструкции:",
        reply_markup=ReplyKeyboardMarkup(
            keyboard=[[KeyboardButton(text="Отмена")]], resize_keyboard=True
        ),
    )


@dp.message(TLog.choosing_name, F.text)
async def process_tlog_name(m: Message, state: FSMContext):
    if m.text == "Отмена":
        await state.set_state(None)
        return await m.answer("Главное меню", reply_markup=mkb)

    data = await state.get_data()
    h = data.get("tlog_histories", {})
    if m.text not in h:
        h[m.text] = []
    await state.update_data(tlog_histories=h, tlog_current=m.text)
    await state.set_state(TLog.active)

    kb = ReplyKeyboardMarkup(
        keyboard=[
            [KeyboardButton(text="🔙 К выбору"), KeyboardButton(text="❌ Закрыть")],
            [KeyboardButton(text="Главное меню")],
        ],
        resize_keyboard=True,
    )
    await m.answer(
        f"✅ Выбрана конструкция: <b>{html.quote(m.text)}</b>\n"
        "Отправляйте замеры текстом (например: <code>1.1 34,7</code>) или фото.",
        reply_markup=kb,
    )


@dp.message(TLog.active, F.text)
async def proc_text(m: Message, state: FSMContext):
    if m.text == "Главное меню":
        await state.set_state(None)
        return await m.answer("Главное меню", reply_markup=mkb)
    if m.text == "🔙 К выбору":
        return await start_tlog(m, state)
    if m.text == "❌ Закрыть":
        data = await state.get_data()
        h = data.get("tlog_histories", {})
        current = data.get("tlog_current")
        if current in h:
            del h[current]
        await state.update_data(tlog_histories=h)
        await state.set_state(None)
        return await m.answer("Журнал закрыт.", reply_markup=mkb)

    matches = re.findall(r"(\d+\.\d+)[\s:\-_,\.]+(\d+[\.,]\d+|\d+)", m.text)
    if not matches:
        return await m.answer("⚠️ Формат: <code>1.1 34,7</code>")
    await update_tlog_and_draw(matches, state, m)


@dp.message(TLog.active, F.photo)
async def proc_photo(m: Message, bot: Bot, state: FSMContext):
    msg = await m.answer("🤖 Распознаю показания с фото...")
    bts = io.BytesIO()
    file_info = await bot.get_file(m.photo[-1].file_id)
    await bot.download_file(file_info.file_path, bts)

    txt = await call_gemini(
        "Выпиши номера датчиков и температуру строго в формате: Датчик Значение (например: 1.1 34.5)",
        image_bytes=bts.getvalue(),
    )
    matches = re.findall(r"(\d+\.\d+)[\s:\-_,\.]+(\d+[\.,]\d+|\d+)", txt)
    if not matches:
        await msg.edit_text(f"❌ Не удалось распознать данные.\nОтвет ИИ: {html.quote(txt)}")
        return
    await update_tlog_and_draw(matches, state, m, msg_to_edit=msg)


# --- ПРИЁМКА БЕТОНА (ГОДЕН / НЕ ГОДЕН) ---
from decimal import Decimal, ROUND_HALF_UP
from aiogram.types import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup

class CheckState(StatesGroup):
    ordinary = State()
    sub = State()
    otb = State()

SLUMP_NORMS = {
    "П1": (1.0, 4.0),
    "П2": (5.0, 9.0),
    "П3": (10.0, 15.0),
    "П4": (16.0, 20.0),
    "П5": (21.0, 100.0),
}
MAX_TEMP = 26.0
MIN_TEMP = 5.0
MIN_OTB_DENSITY = 3500.0

def math_round(val: float) -> int:
    return int(Decimal(str(val)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))

def check_slump(mark: str, ok: float):
    mark = mark.upper().replace("P", "П")
    if mark not in SLUMP_NORMS:
        return None, f"❌ Неизвестная марка `{mark}`. Используй П1–П5."
    lo, hi = SLUMP_NORMS[mark]
    if mark == "П5":
        passed = ok >= lo
        norm_str = "≥ 21 см"
    else:
        passed = lo <= ok <= hi
        norm_str = f"{int(lo)}–{int(hi)} см"
    icon = "✅" if passed else "❌"
    return passed, f"{icon} Осадка конуса ({mark}): {ok:g} см (норма {norm_str})"

def check_temp(t: float):
    passed = MIN_TEMP <= t <= MAX_TEMP
    icon = "✅" if passed else "❌"
    return passed, f"{icon} Температура: +{t:g} °C (норма +{int(MIN_TEMP)}…+{int(MAX_TEMP)} °C)"

@dp.message(Command("check"))
@dp.message(F.text == "✅ Приёмка бетона")
async def check_start(m: Message, state: FSMContext):
    await state.clear()
    kb = InlineKeyboardMarkup(inline_keyboard=[
        [InlineKeyboardButton(text="Обычный бетон (П1–П5)", callback_data="chk_ord")],
        [InlineKeyboardButton(text="Самоуплотняющийся (СУБ)", callback_data="chk_sub")],
        [InlineKeyboardButton(text="Особо тяжёлый (ОТБ)", callback_data="chk_otb")],
    ])
    await m.answer("Выбери тип бетонной смеси:", reply_markup=kb)

@dp.callback_query(F.data.startswith("chk_"))
async def check_choose_type(cb: CallbackQuery, state: FSMContext):
    t = cb.data
    if t == "chk_ord":
        await state.set_state(CheckState.ordinary)
        await cb.message.answer(
            "Введи одной строкой: `Марка ОК(см) Температура(°C)`\n"
            "Пример: `П4 18 24.5`",
            parse_mode="Markdown"
        )
    elif t == "chk_sub":
        await state.set_state(CheckState.sub)
        await cb.message.answer(
            "Введи одной строкой: `D1(см) D2(см) Температура(°C)`\n"
            "Пример: `69 70 25`",
            parse_mode="Markdown"
        )
    elif t == "chk_otb":
        await state.set_state(CheckState.otb)
        await cb.message.answer(
            "Введи одной строкой: `Марка ОК(см) Температура(°C) Плотность(кг/м³)`\n"
            "Пример: `П3 13 24 3620`",
            parse_mode="Markdown"
        )
    await cb.answer()

@dp.message(CheckState.ordinary)
async def check_ordinary_calc(m: Message, state: FSMContext):
    parts = m.text.replace(",", ".").split()
    if len(parts) != 3:
        return await m.answer("Нужно 3 значения: `Марка ОК Температура`\nПример: `П4 18 24.5`", parse_mode="Markdown")
    try:
        mark, ok, temp = parts[0], float(parts[1]), float(parts[2])
    except ValueError:
        return await m.answer("Ошибка в числах. Пример: `П4 18 24.5`", parse_mode="Markdown")

    ok_pass, ok_msg = check_slump(mark, ok)
    if ok_pass is None:
        return await m.answer(ok_msg, parse_mode="Markdown")
    t_pass, t_msg = check_temp(temp)

    verdict = "✅ **ГОДЕН**" if (ok_pass and t_pass) else "❌ **НЕ ГОДЕН**"
    await m.answer(f"**Обычный бетон**\n{ok_msg}\n{t_msg}\n\nИтог: {verdict}", parse_mode="Markdown", reply_markup=mkb)
    await state.clear()

@dp.message(CheckState.sub)
async def check_sub_calc(m: Message, state: FSMContext):
    parts = m.text.replace(",", ".").split()
    if len(parts) != 3:
        return await m.answer("Нужно 3 числа: `D1 D2 Температура`\nПример: `69 70 25`", parse_mode="Markdown")
    try:
        d1, d2, temp = float(parts[0]), float(parts[1]), float(parts[2])
    except ValueError:
        return await m.answer("Ошибка в числах. Пример: `69 70 25`", parse_mode="Markdown")

    avg = (d1 + d2) / 2
    avg_round = math_round(avg)
    rk_pass = 70 <= avg_round <= 77
    rk_icon = "✅" if rk_pass else "❌"
    rk_msg = f"{rk_icon} Расплыв конуса: ({d1:g} + {d2:g}) / 2 = {avg:g} → **{avg_round} см** (норма 70–77 см)"
    t_pass, t_msg = check_temp(temp)

    verdict = "✅ **ГОДЕН**" if (rk_pass and t_pass) else "❌ **НЕ ГОДЕН**"
    await m.answer(f"**СУБ**\n{rk_msg}\n{t_msg}\n\nИтог: {verdict}", parse_mode="Markdown", reply_markup=mkb)
    await state.clear()

@dp.message(CheckState.otb)
async def check_otb_calc(m: Message, state: FSMContext):
    parts = m.text.replace(",", ".").split()
    if len(parts) != 4:
        return await m.answer("Нужно 4 значения: `Марка ОК Температура Плотность`\nПример: `П3 13 24 3620`", parse_mode="Markdown")
    try:
        mark, ok, temp, dens = parts[0], float(parts[1]), float(parts[2]), float(parts[3])
    except ValueError:
        return await m.answer("Ошибка в числах. Пример: `П3 13 24 3620`", parse_mode="Markdown")

    ok_pass, ok_msg = check_slump(mark, ok)
    if ok_pass is None:
        return await m.answer(ok_msg, parse_mode="Markdown")
    t_pass, t_msg = check_temp(temp)
    d_pass = dens >= MIN_OTB_DENSITY
    d_icon = "✅" if d_pass else "❌"
    d_msg = f"{d_icon} Плотность: {dens:g} кг/м³ (норма ≥ {int(MIN_OTB_DENSITY)} кг/м³)"

    verdict = "✅ **ГОДЕН**" if (ok_pass and t_pass and d_pass) else "❌ **НЕ ГОДЕН**"
    await m.answer(f"**Особо тяжёлый бетон (ОТБ)**\n{ok_msg}\n{t_msg}\n{d_msg}\n\nИтог: {verdict}", parse_mode="Markdown", reply_markup=mkb)
    await state.clear()

# --- МОДУЛЬ КРУПНОСТИ ПЕСКА (ГОСТ 8735-88) ---
class SandState(StatesGroup):
    waiting_sieves = State()

def get_sand_group(mk: float) -> str:
    if mk > 3.5:
        return "Очень крупный (> 3.5)"
    elif mk > 3.0:
        return "Повышенной крупности (3.0–3.5)"
    elif mk > 2.5:
        return "Крупный (2.5–3.0)"
    elif mk > 2.0:
        return "Средний (2.0–2.5)"
    elif mk > 1.5:
        return "Мелкий (1.5–2.0)"
    elif mk > 1.0:
        return "Очень мелкий (1.0–1.5)"
    elif mk > 0.7:
        return "Тонкий (0.7–1.0)"
    else:
        return "Очень тонкий (≤ 0.7)"

@dp.message(Command("sand"))
@dp.message(F.text == "⏳ Модуль крупности")
async def sand_start(m: Message, state: FSMContext):
    await state.clear()
    await state.set_state(SandState.waiting_sieves)
    await m.answer(
        "Введи остатки на ситах в граммах через пробел:\n"
        "`2.5  1.25  0.63  0.315  0.16` *(для навески 1000 г)*\n\n"
        "Или добавь 6-м числом остаток на дне, если навеска отличается от 1000 г.\n"
        "Пример: `80 140 280 310 150`",
        parse_mode="Markdown"
    )

@dp.message(SandState.waiting_sieves)
async def sand_calc(m: Message, state: FSMContext):
    parts = m.text.replace(",", ".").split()
    if len(parts) not in (5, 6):
        return await m.answer(
            "Нужно 5 чисел (сита `2.5 1.25 0.63 0.315 0.16`) или 6 чисел (с остатком на дне).",
            parse_mode="Markdown"
        )
    try:
        vals = [float(x) for x in parts]
    except ValueError:
        return await m.answer("Ошибка в числах. Пример: `80 140 280 310 150`", parse_mode="Markdown")

    sieves_g = vals[:5]
    if len(vals) == 6:
        total_g = sum(vals)
        pan_g = vals[5]
    else:
        total_g = 1000.0
        pan_g = max(0.0, 1000.0 - sum(sieves_g))

    if total_g <= 0:
        return await m.answer("Сумма масс должна быть больше 0.")

    sieve_names = ["2.5", "1.25", "0.63", "0.315", "0.16"]
    a_part = [(g / total_g) * 100.0 for g in sieves_g]
    a_full = []
    acc = 0.0
    for p in a_part:
        acc += p
        a_full.append(acc)

    mk = sum(a_full) / 100.0
    group = get_sand_group(mk)

    lines = [
        "**Модуль крупности песка (ГОСТ 8735-88)**",
        f"Навеска: `{total_g:g} г` (дно: `{pan_g:g} г`)\n",
        "`Сито  | Частн.% | Полн.%`"
    ]
    for name, p, fl in zip(sieve_names, a_part, a_full):
        lines.append(f"`{name:<5} | {p:>6.1f}% | {fl:>5.1f}%`")
    lines.append(f"\n**Mк = {mk:.2f}**")
    lines.append(f"Группа: **{group}**")

    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=130)
    x_pos = list(range(len(sieve_names)))
    ax.plot(x_pos, a_full, marker="o", linewidth=2.2, color="#1f77b4", label="Полные остатки (%)")
    for x, y in zip(x_pos, a_full):
        ax.annotate(f"{y:.1f}%", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(sieve_names)
    ax.set_xlabel("Размер отверстий сит, мм")
    ax.set_ylabel("Полные остатки, %")
    ax.set_ylim(0, 108)
    ax.set_title(f"Кривая просеивания песка (Mк = {mk:.2f})")
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(loc="lower right")
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)

    photo = BufferedInputFile(buf.getvalue(), filename="sand_curve.png")
    await m.answer_photo(photo=photo, caption="\n".join(lines), parse_mode="Markdown", reply_markup=mkb)
    await state.clear()


# --- РАСЧЁТ КОЛИЧЕСТВА ПРОБ (СЕРИЙ КУБОВ) ---
class CubesState(StatesGroup):
    waiting_volume = State()

# (Название формы, БС на 1 срок, КО образцов в 1 серии на 1 срок)
CUBE_FORMS = {
    "cube_100": ("100×100 мм", 12, 4),
    "cube_150": ("150×150 мм", 9, 3),
}

@dp.message(Command("cubes"))
@dp.message(F.text == "🧊 Серии кубов")
async def cubes_start(m: Message, state: FSMContext):
    await state.clear()
    kb = InlineKeyboardMarkup(inline_keyboard=[
        [InlineKeyboardButton(text="Формы 100×100 (БС: 12+12, КО: 4/сер.)", callback_data="cube_100")],
        [InlineKeyboardButton(text="Формы 150×150 (БС: 9+9, КО: 3/сер.)", callback_data="cube_150")],
    ])
    await m.answer("Выбери размер форм:", reply_markup=kb)

@dp.callback_query(F.data.startswith("cube_"))
async def cubes_choose(cb: CallbackQuery, state: FSMContext):
    form_label, bs_per_age, ko_per_series = CUBE_FORMS[cb.data]
    await state.update_data(
        form_label=form_label,
        bs_per_age=bs_per_age,
        ko_per_series=ko_per_series
    )
    await state.set_state(CubesState.waiting_volume)
    await cb.message.answer(
        f"Выбрано: **формы {form_label}**\n"
        "Введи объём бетонирования в м³ (например, `18`):",
        parse_mode="Markdown"
    )
    await cb.answer()

@dp.message(CubesState.waiting_volume)
async def cubes_calc(m: Message, state: FSMContext):
    try:
        vol = float(m.text.replace(",", ".").strip())
        if vol <= 0:
            raise ValueError
    except ValueError:
        return await m.answer("Введи положительное число (объём в м³), например `18`.")

    data = await state.get_data()
    form_label = data["form_label"]
    bs_per_age = data["bs_per_age"]
    ko_per_series = data["ko_per_series"]

    if vol <= 12:
        ko_series = 3
        vol_range = "до 12 м³"
    elif vol <= 24:
        ko_series = 4
        vol_range = "от 12 до 24 м³"
    else:
        ko_series = 6
        vol_range = "свыше 24 м³"

    bs_total = bs_per_age * 2
    ko_per_age = ko_series * ko_per_series
    ko_total = ko_per_age * 2
    grand_total = bs_total + ko_total

    text = (
        f"**Расчёт образцов на заливку**\n"
        f"Объём: **{vol:g} м³** ({vol_range})\n"
        f"Формы: **{form_label}**\n\n"
        f"• **БС (КНТ):** {bs_per_age} (7 сут) + {bs_per_age} (28 сут) = **{bs_total} шт.**\n"
        f"• **КО ({ko_series} сер. × {ko_per_series}):** {ko_per_age} (7 сут) + {ko_per_age} (28 сут) = **{ko_total} шт.**\n\n"
        f"📦 **Итого подготовить:** **{grand_total} образцов**"
    )
    await m.answer(text, parse_mode="Markdown", reply_markup=mkb)
    await state.clear()

# --- КАРМАННЫЙ СПРАВОЧНИК (ОФЛАЙН-БАЗА) ---
class RefState(StatesGroup):
    waiting_wc = State()

REF_TEXTS = {
    "ref_alpha": (
        "📐 **Масштабные коэффициенты α**\n\n"
        "**Кубы (ГОСТ 10180-2012):**\n"
        "`70×70×70 мм   → 0.85`\n"
        "`100×100×100 мм → 0.95`\n"
        "`150×150×150 мм → 1.00 (база)`\n"
        "`200×200×200 мм → 1.05`\n"
        "`300×300×300 мм → 1.10`\n\n"
        "**Керны при h/d = 1 (ГОСТ 28570):**\n"
        "`d 44–50 мм → 0.85`\n"
        "`d 70–75 мм → 0.90`\n"
        "`d 100 мм   → 0.95`\n"
        "`d 150 мм   → 1.00`\n\n"
        "**Поправка кернов на h/d (k₂):**\n"
        "`h/d = 0.75 → 0.90` | `1.00 → 1.00`\n"
        "`h/d = 1.25 → 1.06` | `1.50 → 1.11`\n"
        "`h/d = 1.75 → 1.16` | `2.00 → 1.20`"
    ),
    "ref_bm": (
        "🔄 **Классы B ↔ Марки M** *(при V = 13.5%)*\n\n"
        "`Класс | Марка | Средн. МПа`\n"
        "`B7.5  | M100  | 9.8`\n"
        "`B10   | M150  | 13.1`\n"
        "`B12.5 | M150  | 16.4`\n"
        "`B15   | M200  | 19.6`\n"
        "`B20   | M250  | 26.2`\n"
        "`B22.5 | M300  | 29.5`\n"
        "`B25   | M350  | 32.7`\n"
        "`B30   | M400  | 39.3`\n"
        "`B35   | M450  | 45.8`\n"
        "`B40   | M550  | 52.4`\n"
        "`B45   | M600  | 58.9`\n"
        "`B50   | M700  | 65.5`\n"
        "`B55   | M750  | 72.0`\n"
        "`B60   | M800  | 78.6`"
    ),
}

def get_ref_kb():
    return InlineKeyboardMarkup(inline_keyboard=[
        [InlineKeyboardButton(text="📐 Коэффициенты α (кубы / керны)", callback_data="ref_alpha")],
        [InlineKeyboardButton(text="🔄 Классы B ↔ Марки M", callback_data="ref_bm")],
        [InlineKeyboardButton(text="💧 Вода для рем. смесей (В/Т)", callback_data="ref_wc")],
    ])

@dp.message(Command("ref"))
@dp.message(F.text == "📖 Справочник")
async def ref_start(m: Message, state: FSMContext):
    await state.clear()
    await m.answer("📖 **Карманный справочник**\nВыбери раздел:", parse_mode="Markdown", reply_markup=get_ref_kb())

@dp.callback_query(F.data.startswith("ref_"))
async def ref_show(cb: CallbackQuery, state: FSMContext):
    if cb.data == "ref_wc":
        await state.set_state(RefState.waiting_wc)
        await cb.message.answer(
            "💧 **Расчёт воды для ремонтных смесей**\n"
            "Введи через пробел: `Масса_смеси(кг) В/Т_или_%`\n\n"
            "Примеры:\n"
            "• `5 0.14` *(5 кг смеси, В/Т = 0.14)*\n"
            "• `12.5 15%` *(12.5 кг смеси, 15% воды)*",
            parse_mode="Markdown"
        )
        await cb.answer()
        return

    await state.clear()
    text = REF_TEXTS.get(cb.data, "Раздел не найден")
    try:
        await cb.message.edit_text(text, parse_mode="Markdown", reply_markup=get_ref_kb())
    except Exception:
        pass
    await cb.answer()

@dp.message(RefState.waiting_wc)
async def ref_wc_calc(m: Message, state: FSMContext):
    parts = m.text.replace(",", ".").replace("%", "").split()
    if len(parts) != 2:
        return await m.answer("Нужно 2 числа: `Масса(кг) В/Т_или_%`\nПример: `5 0.14` или `5 14`", parse_mode="Markdown")
    try:
        mass_kg = float(parts[0])
        val = float(parts[1])
        if mass_kg <= 0 or val <= 0:
            raise ValueError
    except ValueError:
        return await m.answer("Ошибка в числах. Пример: `5 0.14` или `5 14`", parse_mode="Markdown")

    if val > 1:
        wc = val / 100.0
        pct = val
    else:
        wc = val
        pct = val * 100.0

    water_l = mass_kg * wc
    water_ml = water_l * 1000.0
    total_kg = mass_kg + water_l
    per_25 = 25.0 * wc

    text = (
        f"💧 **Замес ремонтной смеси**\n"
        f"Сухая смесь: **{mass_kg:g} кг**\n"
        f"Соотношение: **В/Т = {wc:.3f}** ({pct:g}%)\n\n"
        f"• Воды нужно: **{water_l:.2f} л** (**{water_ml:.0f} мл**)\n"
        f"• Масса готовой смеси: **{total_kg:.2f} кг**\n"
        f"• *(Для справки: на мешок 25 кг → {per_25:.2f} л)*"
    )
    await m.answer(text, parse_mode="Markdown", reply_markup=mkb)
    await state.clear()

# --- КАЛЬКУЛЯТОР ---
@dp.message(Command("calc"))
@dp.message(F.text == "📊 Подсчет градуировки")
async def c_cl(m: Message, state: FSMContext):
    await state.set_state(CState.u)
    await m.answer(
        "Выберите единицы измерения:",
        reply_markup=InlineKeyboardMarkup(
            inline_keyboard=[
                [InlineKeyboardButton(text="МПа", callback_data="u_mpa")],
                [InlineKeyboardButton(text="кН", callback_data="u_kn")],
            ]
        ),
    )


# --- МИНИ-СЕРВЕР ДЛЯ RENDER ---
async def health_check(request):
    return web.Response(text="Bot is running")


async def start_web_server():
    app = web.Application()
    app.router.add_get("/", health_check)
    runner = web.AppRunner(app)
    await runner.setup()
    port = int(os.getenv("PORT", 10000))
    site = web.TCPSite(runner, "0.0.0.0", port)
    await site.start()


async def main():
    await start_web_server()
    bot = Bot(token=TOKEN, default=DefaultBotProperties(parse_mode=ParseMode.HTML))
    await bot.delete_webhook(drop_pending_updates=True)
    print("🚀 Бот запущен!")
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())

